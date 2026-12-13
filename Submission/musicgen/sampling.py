"""Autoregressive pitch generation, MIDI rendering and sampling diagnostics.

The model is primed with the first ``seq_len`` notes of a held-out test piece
and then samples one note at a time.  At every step the input is the last
``seq_len`` notes (a sliding window), the output is a 128-way distribution over
the next pitch, and the sampled pitch is appended before the next step.

Rendering uses a fixed note duration and velocity (allowed by the assignment);
timing and velocity modelling are left as extensions.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config, data, metrics, models
from .train import set_seed


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def load_run(run_name: str) -> tuple[torch.nn.Module, dict]:
    path = config.MODEL_DIR / f"{run_name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"missing checkpoint {path}; run musicgen.train first")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    cfg["name"] = run_name
    model = models.build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


@torch.no_grad()
def generate_tokens(
    model: torch.nn.Module,
    seed: np.ndarray,
    n_new: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
    seq_len: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate ``n_new`` notes after ``seed``.

    Returns ``(full_sequence, continuation, seconds)``.  ``temperature=0``
    means greedy decoding; otherwise multinomial sampling from
    ``softmax(logits / temperature)``.
    """
    seed = np.asarray(seed, dtype=np.int64)
    seq_len = seq_len or int(getattr(model, "seq_len", 0)) or len(seed)
    # If the seed is shorter than the context, left-pad with its first note.
    if len(seed) < seq_len:
        seed = np.pad(seed, (seq_len - len(seed), 0), mode="edge")
    context = list(seed[-seq_len:])
    generated: list[int] = []
    start = time.time()
    for _ in range(n_new):
        x = torch.tensor(context[-seq_len:], dtype=torch.long).unsqueeze(0)
        logits = model(x)[0].float()
        if temperature <= 0:
            nxt = int(torch.argmax(logits).item())
        else:
            scaled = logits / float(temperature)
            if top_k is not None and top_k < config.VOCAB_SIZE:
                v, idx = torch.topk(scaled, top_k)
                probs = torch.softmax(v, dim=-1)
                choice = torch.multinomial(probs, 1, generator=generator)
                nxt = int(idx[choice].item())
            else:
                probs = torch.softmax(scaled, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=generator).item())
        context.append(nxt)
        generated.append(nxt)
    elapsed = time.time() - start
    return np.asarray(seed, dtype=np.int16), np.asarray(generated, dtype=np.int16), elapsed


@torch.no_grad()
def sequence_nll(
    model: torch.nn.Module, sequence: np.ndarray, n_seed: int, seq_len: int
) -> float:
    """Mean negative log-likelihood of the generated notes under the model.

    This is a *self-consistency* proxy: greedy output typically has very low
    NLL but may be repetitive; high-temperature output explores more but is
    less likely under the model.
    """
    seq = np.asarray(sequence, dtype=np.int64)
    contexts, targets = [], []
    for pos in range(n_seed, len(seq)):
        ctx = seq[max(0, pos - seq_len) : pos]
        if len(ctx) < seq_len:
            ctx = np.pad(ctx, (seq_len - len(ctx), 0), mode="edge")
        contexts.append(ctx)
        targets.append(seq[pos])
    if not contexts:
        return float("nan")
    x = torch.tensor(np.stack(contexts), dtype=torch.long)
    log_probs = torch.log_softmax(model(x), dim=-1)
    picked = log_probs[torch.arange(len(targets)), torch.tensor(targets)]
    return float(-picked.mean().item())


# ---------------------------------------------------------------------------
# MIDI rendering
# ---------------------------------------------------------------------------


def save_midi(
    seed: np.ndarray,
    generated: np.ndarray,
    path: Path,
    note_duration: float = config.NOTE_DURATION,
    seed_velocity: int = 55,
    generated_velocity: int = 85,
) -> None:
    """Write ``seed`` + continuation as a single-track piano MIDI file."""
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(initial_tempo=107.0)
    piano = pretty_midi.Instrument(program=0, name="Piano")
    t = 0.0
    for pitch in seed:
        piano.notes.append(
            pretty_midi.Note(
                velocity=seed_velocity,
                pitch=int(pitch),
                start=t,
                end=t + note_duration * 0.95,
            )
        )
        t += note_duration
    for pitch in generated:
        piano.notes.append(
            pretty_midi.Note(
                velocity=generated_velocity,
                pitch=int(pitch),
                start=t,
                end=t + note_duration * 0.95,
            )
        )
        t += note_duration
    pm.instruments.append(piano)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))


def slugify(text: str, max_len: int = 28) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return slug[:max_len].rstrip("_") or "piece"


# ---------------------------------------------------------------------------
# Sampling study
# ---------------------------------------------------------------------------


def run_sampling_study(
    run_name: str = "gru_s64",
    n_seeds: int = 3,
    n_new: int = 160,
    temperatures: tuple[float, ...] = (0.0, 0.8, 1.0, 1.2),
    top_k: int | None = None,
    seed: int = config.SEED,
    out_dir: Path | None = None,
) -> pd.DataFrame:
    config.MIDI_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = out_dir or config.MIDI_DIR
    set_seed(seed)
    table = data.prepare_corpus()
    tokens = data.load_piece_tokens(table)
    model, cfg = load_run(run_name)

    test_pieces = data.select_pieces(table, "test", cfg["n_test_pieces"], seed=cfg["seed"])
    seeds = data.generation_seeds(
        tokens, test_pieces, seq_len=cfg["seq_len"], n_seeds=n_seeds, seed=seed
    )

    train_keys = data.select_pieces(table, "train", cfg["n_train_pieces"], seed=cfg["seed"])[
        "key"
    ]
    train_counts = np.zeros(config.VOCAB_SIZE, dtype=np.float64)
    for k in train_keys:
        train_counts += np.bincount(tokens[k], minlength=config.VOCAB_SIZE)
    train_dist = train_counts / train_counts.sum()

    rows = []
    meta = {"run": run_name, "seq_len": cfg["seq_len"], "n_new": n_new, "seeds": []}
    for s_i, s in enumerate(seeds):
        meta["seeds"].append(
            {
                "seed_index": s_i,
                "key": s["key"],
                "composer": s["composer"],
                "title": s["title"],
                "midi_filename": s["midi_filename"],
                "seed_pitches": [int(p) for p in s["notes"]],
            }
        )
        for temp in temperatures:
            label = "greedy" if temp <= 0 else f"t{temp:.1f}"
            slug = slugify(s["title"])
            path = out_dir / f"seed{s_i}_{slug}_{label}.mid"
            gen = torch.Generator().manual_seed(seed + 1000 * s_i + int(temp * 100))
            full_seed, generated, elapsed = generate_tokens(
                model,
                s["notes"],
                n_new,
                temperature=temp,
                top_k=top_k,
                generator=gen,
                seq_len=cfg["seq_len"],
            )
            full = np.concatenate([full_seed, generated])
            save_midi(full_seed, generated, path)
            np.save(path.with_suffix(".npy"), full)

            div = metrics.sequence_diversity(generated, train_dist)
            seed_pc = np.bincount(full_seed % 12, minlength=12).astype(np.float64)
            gen_pc = np.bincount(generated % 12, minlength=12).astype(np.float64)
            div["js_vs_seed_pitchclass"] = metrics.js_divergence(gen_pc, seed_pc)
            div["continuation_nll"] = sequence_nll(
                model, full, len(full_seed), cfg["seq_len"]
            )
            div["seconds_to_generate"] = round(elapsed, 2)
            rows.append(
                {
                    "seed_index": s_i,
                    "key": s["key"],
                    "composer": s["composer"],
                    "title": s["title"],
                    "strategy": "greedy" if temp <= 0 else "temperature",
                    "temperature": temp,
                    "midi_file": path.name,
                    **div,
                }
            )
            print(
                f"seed {s_i} {s['composer'][:18]:18s} {label:7s} -> {path.name} "
                f"(unique={div['n_unique_pitches']:3d} repeat={div['repeat_rate']:.2f})",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(config.METRIC_DIR / "sampling_metrics.csv", index=False)
    (config.METRIC_DIR / "sampling_meta.json").write_text(json.dumps(meta, indent=2))
    np.save(config.METRIC_DIR / "train_pitch_dist.npy", train_dist)
    write_midi_index(df, meta, out_dir)
    return df


def write_midi_index(df: pd.DataFrame, meta: dict, out_dir: Path) -> None:
    """Write a human-readable index for the generated MIDI folder."""
    lines = [
        "# Generated MIDI continuations",
        "",
        f"Model: `{meta['run']}` (context length {meta['seq_len']}), "
        f"{meta['n_new']} generated notes after each seed.",
        "",
        "Each file starts with the 64-note seed from a held-out test piece "
        "(quieter) and then the generated continuation (louder).",
        "",
        "| File | Seed piece | Decoding | Unique pitches | Repeat rate | Pitch entropy | Model NLL |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        strategy = "greedy" if r["temperature"] <= 0 else f"T={r['temperature']:.1f}"
        title = str(r["title"]).replace("|", "/")
        lines.append(
            f"| `{r['midi_file']}` | {r['composer']} — {title} | {strategy} | "
            f"{int(r['n_unique_pitches'])} | {r['repeat_rate']:.3f} | "
            f"{r['pitch_entropy_bits']:.2f} | {r['continuation_nll']:.2f} |"
        )
    lines += [
        "",
        "Two shorter demo files (`notebook_demo_*.mid`) are also written when",
        "`notebooks/walkthrough.ipynb` is executed.",
        "",
        "The generated files are derivative works of the MAESTRO dataset and are",
        "distributed under CC BY-NC-SA 4.0. See `../../NOTICE.md` for attribution.",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="gru_s64")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--notes", type=int, default=160)
    parser.add_argument(
        "--temperatures",
        nargs="+",
        type=float,
        default=[0.0, 0.8, 1.0, 1.2],
        help="0 means greedy decoding",
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args(argv)
    df = run_sampling_study(
        run_name=args.run,
        n_seeds=args.seeds,
        n_new=args.notes,
        temperatures=tuple(args.temperatures),
        top_k=args.top_k,
        seed=args.seed,
    )
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
