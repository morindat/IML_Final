"""Train and evaluate next-pitch models.

Example
-------
    python -m musicgen.train --runs gru_s64 gru_s32 gru_s128 lstm_s64 mlp_s64

Each run writes

    outputs/models/<run>.pt              best checkpoint (by validation loss)
    outputs/metrics/train_<run>.csv      per-epoch history
    outputs/metrics/test_<run>.json      held-out test metrics
    outputs/metrics/windows_<run>.json   window / piece counts
    outputs/metrics/preds_<run>.npz      per-window predictions for error analysis
    outputs/metrics/per_piece_<run>.csv  per-piece top-1 accuracy
"""

from __future__ import annotations

import argparse
import json
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import baselines, config, data, metrics, models, specs


# ---------------------------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------------------------


def set_seed(seed: int, num_threads: int = 4) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(num_threads)
    # CPU convolutions are deterministic; the GRU/LSTM kernels are as well.
    torch.use_deterministic_algorithms(True, warn_only=True)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def load_windows(cfg: dict, table: pd.DataFrame, tokens: dict, split: str):
    n = cfg[f"n_{'val' if split == 'validation' else split}_pieces"]
    pieces = data.select_pieces(table, split, n, seed=cfg["seed"])
    X, y, groups = data.build_split_windows(
        tokens, pieces, seq_len=cfg["seq_len"], stride=cfg["stride"]
    )
    return X, y, groups, pieces


def window_report(cfg: dict, table, tokens) -> dict:
    report = {"run": cfg["name"], "seq_len": cfg["seq_len"], "stride": cfg["stride"]}
    for split in config.SPLITS:
        pieces = data.select_pieces(
            table,
            split,
            cfg["n_val_pieces"] if split == "validation" else cfg[f"n_{split}_pieces"],
            seed=cfg["seed"],
        )
        n_notes = int(sum(len(tokens[k]) for k in pieces["key"]))
        X, _, _ = data.build_split_windows(
            tokens, pieces, seq_len=cfg["seq_len"], stride=cfg["stride"]
        )
        report[split] = {
            "pieces": int(len(pieces)),
            "notes": n_notes,
            "windows": int(len(X)),
        }
    return report


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_log_probs(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 512,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-window log-probabilities (N, 128) and targets (N,)."""
    device = device or _device()
    model.eval()
    logps = []
    for start in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[start : start + batch_size].astype(np.int64)).to(device)
        logits = model(xb)
        logps.append(F.log_softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(logps, axis=0), y.astype(np.int64)


@torch.no_grad()
def evaluate_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = F.cross_entropy(model(xb), yb, reduction="sum")
        total += float(loss.item())
        n += len(yb)
    return total / max(n, 1)


def per_piece_accuracy(groups: np.ndarray, ranks: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"key": groups, "rank": ranks})
    out = (
        df.groupby("key")
        .agg(n_windows=("rank", "size"), top1_acc=("rank", lambda r: (r <= 1).mean()))
        .reset_index()
    )
    return out.sort_values("top1_acc", ascending=False)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_run(cfg: dict, table: pd.DataFrame, tokens: dict, verbose: bool = True) -> dict:
    name = cfg["name"]
    set_seed(cfg["seed"], cfg.get("num_threads", 4))
    device = _device()
    torch.set_num_threads(cfg.get("num_threads", 4))

    X_train, y_train, _, _ = load_windows(cfg, table, tokens, "train")
    X_val, y_val, _, _ = load_windows(cfg, table, tokens, "validation")
    if verbose:
        print(
            f"[{name}] train windows={len(X_train):,} val windows={len(X_val):,} "
            f"seq_len={cfg['seq_len']}",
            flush=True,
        )

    train_ds = TensorDataset(
        torch.from_numpy(X_train.astype(np.int64)),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(X_val.astype(np.int64)),
        torch.from_numpy(y_val.astype(np.int64)),
    )
    g = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=g, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False)

    model = models.build_model(cfg).to(device)
    n_params = models.count_parameters(model)
    if verbose:
        print(f"[{name}] parameters={n_params:,}", flush=True)

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=1, min_lr=1e-5
    )

    best_val = float("inf")
    best_state = None
    best_epoch = -1
    history = []
    stale = 0
    start_time = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimiser.step()
            total += float(loss.item()) * len(yb)
            n += len(yb)
        train_loss = total / max(n, 1)
        val_loss = evaluate_loss(model, val_loader, device)
        scheduler.step(val_loss)

        logps, yy = predict_log_probs(model, X_val, y_val, device=device)
        val_metrics, _, _ = metrics.summarise_log_probs(logps, yy)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_ppl": val_metrics["perplexity"],
            "val_top1": val_metrics["top1_acc"],
            "val_top5": val_metrics["top5_acc"],
            "lr": optimiser.param_groups[0]["lr"],
            "seconds": round(time.time() - start_time, 1),
        }
        history.append(row)
        if verbose:
            print(
                f"[{name}] epoch {epoch:02d} train={train_loss:.4f} "
                f"val={val_loss:.4f} ppl={val_metrics['perplexity']:.2f} "
                f"top1={val_metrics['top1_acc']:.3f} ({row['seconds']}s)",
                flush=True,
            )

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                if verbose:
                    print(f"[{name}] early stop at epoch {epoch}", flush=True)
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save(
        {
            "config": cfg,
            "state_dict": best_state,
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "n_parameters": n_params,
        },
        config.MODEL_DIR / f"{name}.pt",
    )
    pd.DataFrame(history).to_csv(config.METRIC_DIR / f"train_{name}.csv", index=False)

    X_test, y_test, test_groups, test_pieces = load_windows(cfg, table, tokens, "test")
    logps, yy = predict_log_probs(model, X_test, y_test, device=device)
    test_metrics, ranks, true_lp = metrics.summarise_log_probs(logps, yy)

    # Frequency baselines on exactly the same test windows, fitted on train only.
    train_keys = data.select_pieces(
        table, "train", cfg["n_train_pieces"], seed=cfg["seed"]
    )["key"]
    train_pieces = [tokens[k] for k in train_keys]
    uni = baselines.fit_unigram(train_pieces)
    bi = baselines.fit_bigram(train_pieces)
    base = baselines.evaluate_baselines(uni, bi, X_test, y_test)

    result = {
        "run": name,
        "model_type": cfg["model_type"],
        "seq_len": cfg["seq_len"],
        "n_parameters": n_params,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "train_seconds": round(time.time() - start_time, 1),
        "test": test_metrics,
        "baselines_test": base,
        "pieces": {
            "train": cfg["n_train_pieces"],
            "validation": cfg["n_val_pieces"],
            "test": cfg["n_test_pieces"],
        },
        "windows": {
            "train": int(len(X_train)),
            "validation": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "test_notes": int(sum(len(tokens[k]) for k in test_pieces["key"])),
    }
    (config.METRIC_DIR / f"test_{name}.json").write_text(json.dumps(result, indent=2))

    np.savez_compressed(
        config.METRIC_DIR / f"preds_{name}.npz",
        y_true=yy,
        ranks=ranks,
        true_log_prob=true_lp,
        groups=test_groups,
        last_token=X_test[:, -1],
        pred_top1=logps.argmax(axis=1).astype(np.int16),
    )
    per_piece = per_piece_accuracy(test_groups, ranks)
    per_piece["title"] = per_piece["key"].map(
        dict(zip(test_pieces["key"], test_pieces["title"]))
    )
    per_piece["composer"] = per_piece["key"].map(
        dict(zip(test_pieces["key"], test_pieces["composer"]))
    )
    per_piece.to_csv(config.METRIC_DIR / f"per_piece_{name}.csv", index=False)
    (config.METRIC_DIR / f"windows_{name}.json").write_text(
        json.dumps(window_report(cfg, table, tokens), indent=2)
    )

    if verbose:
        print(
            f"[{name}] TEST ce={test_metrics['cross_entropy']:.4f} "
            f"ppl={test_metrics['perplexity']:.2f} "
            f"top1={test_metrics['top1_acc']:.3f} top5={test_metrics['top5_acc']:.3f}",
            flush=True,
        )
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", default=[specs.MAIN_RUN])
    parser.add_argument("--epochs", type=int, default=None, help="override max epochs")
    parser.add_argument("--n-train-pieces", type=int, default=None)
    parser.add_argument("--n-val-pieces", type=int, default=None)
    parser.add_argument("--n-test-pieces", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)

    table = data.prepare_corpus()
    tokens = data.load_piece_tokens(table)

    all_results = []
    for run_name in args.runs:
        if run_name not in specs.RUNS:
            raise SystemExit(f"unknown run {run_name}; choose from {list(specs.RUNS)}")
        cfg = dict(specs.RUNS[run_name])
        cfg["name"] = run_name
        cfg["num_threads"] = args.threads
        if args.epochs is not None:
            cfg["epochs"] = args.epochs
        if args.n_train_pieces is not None:
            cfg["n_train_pieces"] = args.n_train_pieces
        if args.n_val_pieces is not None:
            cfg["n_val_pieces"] = args.n_val_pieces
        if args.n_test_pieces is not None:
            cfg["n_test_pieces"] = args.n_test_pieces
        if args.stride is not None:
            cfg["stride"] = args.stride
        result = train_run(cfg, table, tokens)
        all_results.append(result)

    summary = pd.DataFrame(
        [
            {
                "run": r["run"],
                "model_type": r["model_type"],
                "seq_len": r["seq_len"],
                "parameters": r["n_parameters"],
                "test_ce": r["test"]["cross_entropy"],
                "test_ppl": r["test"]["perplexity"],
                "top1": r["test"]["top1_acc"],
                "top5": r["test"]["top5_acc"],
                "top10": r["test"]["top10_acc"],
                "bigram_ce": r["baselines_test"]["bigram"]["cross_entropy"],
                "bigram_top1": r["baselines_test"]["bigram"]["top1_acc"],
            }
            for r in all_results
        ]
    )
    path = config.METRIC_DIR / "summary.csv"
    if path.exists():
        old = pd.read_csv(path)
        summary = (
            pd.concat([old[~old["run"].isin(summary["run"])], summary])
            .drop_duplicates("run", keep="last")
            .sort_values("run")
        )
    summary.to_csv(path, index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
