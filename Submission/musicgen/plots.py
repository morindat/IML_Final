"""Figures for the report and README.

Run after training and sampling:

    python -m musicgen.plots --all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, data, specs

plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.constrained_layout.use": True,
    }
)

MODEL_COLORS = {
    "gru_s32": "#4C72B0",
    "gru_s64": "#1B7837",
    "gru_s128": "#762A83",
    "lstm_s64": "#D95F02",
    "mlp_s64": "#7570B3",
}
RUN_ORDER = ["gru_s32", "gru_s64", "gru_s128", "lstm_s64", "mlp_s64"]
RUN_LABEL = {
    "gru_s32": "GRU T=32",
    "gru_s64": "GRU T=64",
    "gru_s128": "GRU T=128",
    "lstm_s64": "LSTM T=64",
    "mlp_s64": "MLP T=64",
}


def _save(fig, name: str) -> Path:
    path = config.FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")
    return path


def _load_results() -> list[dict]:
    out = []
    for run in RUN_ORDER:
        p = config.METRIC_DIR / f"test_{run}.json"
        if p.exists():
            out.append(json.loads(p.read_text()))
    return out


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


def plot_dataset() -> Path:
    table = pd.read_csv(config.PIECE_TABLE_CSV)
    with np.load(config.TOKENS_NPZ) as npz:
        counts = {s: np.zeros(128) for s in config.SPLITS}
        for _, row in table.iterrows():
            counts[row["split"]] += np.bincount(
                npz[row["key"]], minlength=128
            )
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.5))
    split_labels = ["train", "validation", "test"]
    data_box = [table.loc[table.split == s, "n_notes"].values for s in split_labels]
    axes[0].boxplot(data_box, tick_labels=["train", "val", "test"], widths=0.55, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#9ECAE1", edgecolor="#333333"), medianprops=dict(color="#D95F02"))
    axes[0].set_yscale("log")
    axes[0].set_ylabel("notes per piece")
    axes[0].set_title("(a) Piece length")
    axes[0].grid(axis="y", alpha=0.25)

    for s, color in zip(split_labels, ["#4C72B0", "#DD8452", "#55A868"]):
        p = counts[s] / counts[s].sum()
        axes[1].plot(np.arange(128), p, color=color, lw=1.0, label=s)
    axes[1].set_xlim(21, 108)
    axes[1].set_xlabel("MIDI pitch")
    axes[1].set_ylabel("probability")
    axes[1].set_title("(b) Pitch distribution")
    axes[1].legend(frameon=False)

    tops = table.composer.value_counts().head(8)[::-1]
    axes[2].barh(tops.index, tops.values, color="#4C72B0", alpha=0.85)
    axes[2].set_xlabel("pieces")
    axes[2].set_title("(c) Top composers")
    axes[2].tick_params(axis="y", labelsize=6.5)
    return _save(fig, "fig_dataset.png")


# ---------------------------------------------------------------------------
# Training and model comparison
# ---------------------------------------------------------------------------


def plot_training() -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.7))
    for run in RUN_ORDER:
        p = config.METRIC_DIR / f"train_{run}.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p)
        axes[0].plot(h.epoch, h.val_loss, marker="o", ms=2.5, lw=1.2,
                     color=MODEL_COLORS.get(run, None), label=RUN_LABEL[run])
        axes[1].plot(h.epoch, h.val_top1, marker="o", ms=2.5, lw=1.2,
                     color=MODEL_COLORS.get(run, None), label=RUN_LABEL[run])
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("validation cross-entropy (nats)")
    axes[0].set_title("(a) Validation loss")
    axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("validation top-1 accuracy")
    axes[1].set_title("(b) Validation top-1")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, ncol=1, loc="lower right", fontsize=6.5)
    return _save(fig, "fig_training_curves.png")


def plot_models() -> Path:
    results = _load_results()
    if not results:
        raise FileNotFoundError("no test_*.json results; train models first")
    base = results[0]["baselines_test"]
    runs = [r["run"] for r in results]
    short = {
        "gru_s32": "GRU-32",
        "gru_s64": "GRU-64",
        "gru_s128": "GRU-128",
        "mlp_s64": "MLP-64",
    }
    names = ["Unigram", "Bigram"] + [short.get(r, r) for r in runs]
    ce = [base["unigram"]["cross_entropy"], base["bigram"]["cross_entropy"]] + [
        r["test"]["cross_entropy"] for r in results
    ]
    top1 = [base["unigram"]["top1_acc"], base["bigram"]["top1_acc"]] + [
        r["test"]["top1_acc"] for r in results
    ]
    top5 = [base["unigram"]["top5_acc"], base["bigram"]["top5_acc"]] + [
        r["test"]["top5_acc"] for r in results
    ]
    colors = ["#BDBDBD", "#8C8C8C"] + [MODEL_COLORS.get(r, "#888") for r in runs]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.9))
    axes[0].bar(x, ce, color=colors, width=0.62)
    for xi, v in zip(x, ce):
        axes[0].text(xi, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=0, fontsize=7)
    axes[0].set_ylim(0, max(ce) * 1.20)
    axes[0].set_ylabel("test cross-entropy (nats)")
    axes[0].set_title("(a) Next-note loss (lower is better)")
    axes[0].grid(axis="y", alpha=0.25)

    w = 0.36
    axes[1].bar(x - w / 2, top1, width=w, color="#4C72B0", label="top-1")
    axes[1].bar(x + w / 2, top5, width=w, color="#9ECAE1", label="top-5")
    for xi, v in zip(x, top1):
        axes[1].text(xi - w / 2, v + 0.008, f"{v:.2f}", ha="center", fontsize=6)
    for xi, v in zip(x, top5):
        axes[1].text(xi + w / 2, v + 0.008, f"{v:.2f}", ha="center", fontsize=6)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names, rotation=0, fontsize=7)
    axes[1].set_ylim(0, 0.58)
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("(b) Top-k next-note accuracy")
    axes[1].legend(frameon=False, loc="upper right", ncol=2)
    axes[1].grid(axis="y", alpha=0.25)
    return _save(fig, "fig_model_comparison.png")


def plot_seq_length() -> Path:
    results = [r for r in _load_results() if r["run"].startswith("gru_s")]
    if len(results) < 2:
        raise FileNotFoundError("need at least two gru_s* results")
    results = sorted(results, key=lambda r: r["seq_len"])
    seqs = [r["seq_len"] for r in results]
    ce = [r["test"]["cross_entropy"] for r in results]
    top1 = [r["test"]["top1_acc"] for r in results]
    top5 = [r["test"]["top5_acc"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
    axes[0].plot(seqs, ce, marker="o", color="#1B7837", lw=1.6)
    for s, v in zip(seqs, ce):
        axes[0].annotate(f"{v:.2f}", (s, v), textcoords="offset points",
                         xytext=(0, 7), ha="center", fontsize=7)
    axes[0].set_xlabel("input sequence length T")
    axes[0].set_ylabel("test cross-entropy (nats)")
    axes[0].set_title("(a) Loss vs context length")
    axes[0].grid(alpha=0.25)

    axes[1].plot(seqs, top1, marker="o", color="#4C72B0", lw=1.6, label="top-1")
    axes[1].plot(seqs, top5, marker="s", color="#9ECAE1", lw=1.6, label="top-5")
    for s, v in zip(seqs, top1):
        axes[1].annotate(f"{v:.2f}", (s, v), textcoords="offset points",
                         xytext=(0, -11), ha="center", fontsize=7)
    axes[1].set_xlabel("input sequence length T")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("(b) Accuracy vs context length")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)
    return _save(fig, "fig_seq_length.png")


# ---------------------------------------------------------------------------
# Sampling study
# ---------------------------------------------------------------------------


def plot_sampling() -> Path:
    p = config.METRIC_DIR / "sampling_metrics.csv"
    if not p.exists():
        raise FileNotFoundError("run musicgen.sampling first")
    df = pd.read_csv(p)
    df["strategy_label"] = np.where(
        df.temperature <= 0, "greedy", df.temperature.map(lambda t: f"T={t:.1f}")
    )
    order = ["greedy"] + [f"T={t:.1f}" for t in sorted(df.loc[df.temperature > 0, "temperature"].unique())]
    order = [o for o in order if o in set(df.strategy_label)]
    xpos = {lab: i for i, lab in enumerate(order)}

    panels = [
        ("unique_ratio", "unique pitch ratio", "(a) Pitch variety"),
        ("pitch_entropy_bits", "pitch entropy (bits)", "(b) Entropy"),
        ("repeat_rate", "consecutive-repeat rate", "(c) Literal repetition"),
        ("repeated_4gram_ratio", "repeated 4-gram ratio", "(d) 4-gram repetition"),
        ("js_vs_train", "JS divergence vs train", "(e) Distribution drift"),
        ("continuation_nll", "model NLL of output (nats)", "(f) Model surprisal"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.4))
    rng = np.random.default_rng(0)
    for ax, (col, ylabel, title) in zip(axes.ravel(), panels):
        means = df.groupby("strategy_label")[col].mean().reindex(order)
        ax.plot(
            [xpos[o] for o in order], means.values, color="#333333", lw=1.2, marker="o", ms=3
        )
        for lab in order:
            vals = df.loc[df.strategy_label == lab, col].values
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(
                xpos[lab] + jitter, vals, s=12, alpha=0.55,
                color="#D95F02" if lab == "greedy" else "#4C72B0", zorder=3,
            )
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    return _save(fig, "fig_sampling.png")


def plot_pianoroll() -> Path:
    meta_path = config.METRIC_DIR / "sampling_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError("run musicgen.sampling first")
    meta = json.loads(meta_path.read_text())
    seq_len = meta["seq_len"]
    candidates = sorted(config.MIDI_DIR.glob("seed0_*_greedy.npy"))
    if not candidates:
        raise FileNotFoundError("no generated seed0 greedy tokens")
    greedy = np.load(candidates[0])
    temp_files = sorted(config.MIDI_DIR.glob("seed0_*_t1.2.npy"))
    temp = np.load(temp_files[0]) if temp_files else greedy

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 3.6), sharex=False)
    for ax, seq, title in zip(
        axes, [greedy, temp], ["(a) Greedy decoding", "(b) Temperature sampling T=1.2"]
    ):
        t = np.arange(len(seq)) * config.NOTE_DURATION
        seed_mask = np.arange(len(seq)) < seq_len
        ax.scatter(t[seed_mask], seq[seed_mask], s=9, marker="s",
                   color="#888888", label="seed (test piece)")
        ax.scatter(t[~seed_mask], seq[~seed_mask], s=9, marker="s",
                   color="#D95F02", label="generated")
        ax.axvline(seq_len * config.NOTE_DURATION, color="#333333", ls="--", lw=0.9)
        ax.set_ylabel("MIDI pitch")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, loc="upper right", ncol=2)
    axes[-1].set_xlabel("time (s, fixed 0.28 s per note)")
    return _save(fig, "fig_pianoroll.png")


def plot_pitch_distribution() -> Path:
    train_dist = np.load(config.METRIC_DIR / "train_pitch_dist.npy")
    fig, ax = plt.subplots(figsize=(6.2, 2.5))
    ax.plot(np.arange(128), train_dist, color="#333333", lw=1.2, label="training corpus")
    colors = {"greedy": "#D95F02", "t1.2": "#4C72B0"}
    for label, color in colors.items():
        files = sorted(config.MIDI_DIR.glob(f"seed*_{label}.npy"))
        if not files:
            continue
        counts = np.zeros(128)
        for f in files:
            seq = np.load(f)
            counts += np.bincount(seq[-160:], minlength=128)
        ax.plot(np.arange(128), counts / counts.sum(), color=color, lw=1.0, label=label)
    ax.set_xlim(21, 108)
    ax.set_xlabel("MIDI pitch")
    ax.set_ylabel("probability")
    ax.set_title("Generated pitch distribution vs training corpus")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    return _save(fig, "fig_pitch_distribution.png")


# ---------------------------------------------------------------------------
# Error analysis
# ---------------------------------------------------------------------------


def plot_errors() -> Path:
    run = "gru_s64"
    p = config.METRIC_DIR / f"preds_{run}.npz"
    if not p.exists():
        run = "gru_s128" if (config.METRIC_DIR / "preds_gru_s128.npz").exists() else run
        p = config.METRIC_DIR / f"preds_{run}.npz"
    if not p.exists():
        raise FileNotFoundError("no predictions saved")
    z = np.load(p, allow_pickle=True)
    y = z["y_true"].astype(int)
    pred = z["pred_top1"].astype(int)
    correct = pred == y
    err = np.abs(pred - y)

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.6))
    bins = np.arange(0, 14) - 0.5
    axes[0].hist(np.clip(err, 0, 12), bins=bins, color="#4C72B0", alpha=0.85)
    axes[0].set_xlabel("|predicted - true| (semitones)")
    axes[0].set_ylabel("windows")
    axes[0].set_title("(a) Error magnitude")
    axes[0].text(
        0.55, 0.8,
        f"exact {correct.mean():.1%}\nwithin 2 st {(err <= 2).mean():.1%}",
        transform=axes[0].transAxes, fontsize=7.5,
        bbox=dict(boxstyle="round", fc="white", ec="#cccccc"),
    )
    axes[0].grid(axis="y", alpha=0.25)

    registers = [(0, 47, "low\n<C3"), (48, 71, "mid\nC3-B4"),
                 (72, 95, "high\nC5-B6"), (96, 127, "very high\n>C7")]
    accs, ns = [], []
    for lo, hi, _ in registers:
        m = (y >= lo) & (y <= hi)
        accs.append(correct[m].mean() if m.any() else np.nan)
        ns.append(int(m.sum()))
    axes[1].bar(range(4), accs, color="#55A868", width=0.6)
    for i, (a, n) in enumerate(zip(accs, ns)):
        axes[1].text(i, a + 0.02, f"{a:.2f}\nn={n}", ha="center", fontsize=6.5)
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels([r[2] for r in registers])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("top-1 accuracy")
    axes[1].set_title("(b) Accuracy by register")
    axes[1].grid(axis="y", alpha=0.25)

    wrong = ~correct
    pairs = pd.Series(list(zip(y[wrong], pred[wrong]))).value_counts().head(10)[::-1]
    labels = []
    try:
        import pretty_midi

        labels = [
            f"{pretty_midi.note_number_to_name(int(a))}->{pretty_midi.note_number_to_name(int(b))}"
            for a, b in pairs.index
        ]
    except Exception:
        labels = [f"{a}->{b}" for a, b in pairs.index]
    axes[2].barh(range(len(pairs)), pairs.values, color="#D95F02", alpha=0.9)
    axes[2].set_yticks(range(len(pairs)))
    axes[2].set_yticklabels(labels, fontsize=6.5)
    axes[2].set_xlabel("count")
    axes[2].set_title("(c) Most frequent confusions")
    axes[2].grid(axis="x", alpha=0.25)
    return _save(fig, "fig_error_analysis.png")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def plot_all() -> None:
    for fn in [
        plot_dataset,
        plot_training,
        plot_models,
        plot_seq_length,
        plot_sampling,
        plot_pianoroll,
        plot_pitch_distribution,
        plot_errors,
    ]:
        try:
            fn()
        except Exception as exc:
            print(f"[skip] {fn.__name__}: {exc}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=[
            "dataset", "training", "models", "seq_length", "sampling",
            "pianoroll", "pitch_dist", "errors",
        ],
    )
    args = parser.parse_args(argv)
    mapping = {
        "dataset": plot_dataset,
        "training": plot_training,
        "models": plot_models,
        "seq_length": plot_seq_length,
        "sampling": plot_sampling,
        "pianoroll": plot_pianoroll,
        "pitch_dist": plot_pitch_distribution,
        "errors": plot_errors,
    }
    for key in args.only or ["dataset", "training", "models", "seq_length",
                             "sampling", "pianoroll", "pitch_dist", "errors"]:
        try:
            mapping[key]()
        except Exception as exc:
            print(f"[skip] {key}: {exc}")


if __name__ == "__main__":
    main()
