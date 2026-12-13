"""MAESTRO parsing, pitch tokenisation and piece-level window construction.

Design decisions that matter for leakage:

* Splits come from the official ``split`` column of ``maestro-v3.0.0.csv``.
  Windows are built *inside a single piece*, so no window ever crosses a piece
  or a split boundary.
* If a subset of pieces is used, it is drawn independently per split with a
  fixed seed; the validation and test pieces are disjoint from training.
* Only training notes are used to fit the frequency baselines (see
  :mod:`musicgen.baselines`).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# ---------------------------------------------------------------------------
# MIDI parsing
# ---------------------------------------------------------------------------


@dataclass
class PieceNotes:
    pitches: np.ndarray
    n_raw: int
    n_dropped: int
    duration: float


def parse_midi_pitches(path: Path) -> PieceNotes:
    """Return chronologically sorted pitch tokens for one MIDI file.

    All instruments except percussion are merged.  Notes are sorted by
    ``(onset, pitch, end)``: onset first, then ascending pitch for simultaneous
    notes, then duration.  This tie-breaking rule is deterministic and is the
    one used throughout the report.
    """
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(str(path))
    notes = []
    n_raw = 0
    for instrument in pm.instruments:
        if instrument.is_drum:
            continue
        for note in instrument.notes:
            n_raw += 1
            if not (0 <= note.pitch <= 127):
                continue
            if not np.isfinite(note.start) or not np.isfinite(note.end):
                continue
            if note.end <= note.start or note.velocity <= 0:
                continue
            notes.append((float(note.start), int(note.pitch), float(note.end)))

    notes.sort(key=lambda t: (t[0], t[1], t[2]))
    pitches = np.asarray([n[1] for n in notes], dtype=np.int16)
    duration = float(pm.get_end_time())
    return PieceNotes(
        pitches=pitches,
        n_raw=n_raw,
        n_dropped=n_raw - len(notes),
        duration=duration,
    )


# ---------------------------------------------------------------------------
# Corpus preparation / caching
# ---------------------------------------------------------------------------


def prepare_corpus(force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Parse every MAESTRO MIDI file once and cache the pitch sequences.

    The cache is a compressed ``.npz`` holding one int16 array per piece plus a
    CSV table with the official metadata and per-piece note statistics.
    """
    if config.TOKENS_NPZ.exists() and config.PIECE_TABLE_CSV.exists() and not force:
        return pd.read_csv(config.PIECE_TABLE_CSV)

    meta = pd.read_csv(config.META_CSV)
    arrays: dict[str, np.ndarray] = {}
    rows = []
    for i, row in meta.iterrows():
        rel = str(row["midi_filename"])
        path = config.RAW_DIR / rel
        key = f"p{i:04d}"
        if not path.exists():
            if verbose:
                print(f"[skip] missing {path}")
            continue
        try:
            piece = parse_midi_pitches(path)
        except Exception as exc:  # pragma: no cover - corrupt-file guard
            if verbose:
                print(f"[warn] failed to parse {rel}: {exc}")
            continue
        if len(piece.pitches) < 2:
            if verbose:
                print(f"[skip] too few notes: {rel}")
            continue
        arrays[key] = piece.pitches
        rows.append(
            {
                "key": key,
                "index": int(i),
                "midi_filename": rel,
                "split": row["split"],
                "composer": row["canonical_composer"],
                "title": row["canonical_title"],
                "year": int(row["year"]),
                "duration_sec": round(piece.duration, 3),
                "n_notes_raw": piece.n_raw,
                "n_notes": int(len(piece.pitches)),
                "n_dropped": piece.n_dropped,
                "pitch_min": int(piece.pitches.min()),
                "pitch_max": int(piece.pitches.max()),
                "pitch_mean": round(float(piece.pitches.mean()), 3),
            }
        )
        if verbose and (i + 1) % 100 == 0:
            print(f"parsed {i + 1}/{len(meta)} files", flush=True)

    table = pd.DataFrame(rows)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.TOKENS_NPZ, **arrays)
    table.to_csv(config.PIECE_TABLE_CSV, index=False)

    stats = {
        "source": "MAESTRO v3.0.0 (MIDI-only archive)",
        "metadata_rows": int(len(meta)),
        "pieces_parsed": int(len(table)),
        "notes_total_raw": int(table["n_notes_raw"].sum()),
        "notes_total_clean": int(table["n_notes"].sum()),
        "notes_dropped": int(table["n_dropped"].sum()),
        "hours": round(float(table["duration_sec"].sum()) / 3600.0, 2),
        "per_split": {
            split: {
                "pieces": int((table.split == split).sum()),
                "notes": int(table.loc[table.split == split, "n_notes"].sum()),
                "hours": round(
                    float(table.loc[table.split == split, "duration_sec"].sum()) / 3600,
                    2,
                ),
            }
            for split in config.SPLITS
        },
        "tie_breaking": "sort by (onset, pitch, end); percussion dropped",
        "vocabulary": "MIDI pitches 0-127",
    }
    config.DATA_STATS_JSON.write_text(json.dumps(stats, indent=2))
    if verbose:
        print(json.dumps(stats, indent=2))
    return table


def load_piece_tokens(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Load the cached pitch arrays into a dict keyed by piece key."""
    with np.load(config.TOKENS_NPZ) as npz:
        return {k: npz[k] for k in table["key"]}


# ---------------------------------------------------------------------------
# Split / subset selection
# ---------------------------------------------------------------------------


def select_pieces(
    table: pd.DataFrame,
    split: str,
    n_pieces: int | None = None,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Deterministically choose ``n_pieces`` pieces from one official split."""
    pool = table[table.split == split].sort_values("index").reset_index(drop=True)
    if n_pieces is None or n_pieces >= len(pool):
        return pool
    rng = random.Random(seed + {"train": 0, "validation": 1, "test": 2}[split])
    chosen = sorted(rng.sample(range(len(pool)), n_pieces))
    return pool.iloc[chosen].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Window construction
# ---------------------------------------------------------------------------


def windows_for_piece(
    tokens: np.ndarray, seq_len: int, stride: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a length-``seq_len`` window over one piece.

    Returns ``(X, y)`` where ``X[i]`` is a window of past pitches and ``y[i]``
    is the next pitch (the categorical target).  Windows with fewer than
    ``seq_len + 1`` notes are skipped.
    """
    n = len(tokens) - seq_len
    if n <= 0:
        return (
            np.empty((0, seq_len), dtype=np.int16),
            np.empty((0,), dtype=np.int16),
        )
    starts = np.arange(0, n, stride, dtype=np.int64)
    idx = starts[:, None] + np.arange(seq_len, dtype=np.int64)[None, :]
    X = tokens[idx].astype(np.int16)
    y = tokens[starts + seq_len].astype(np.int16)
    return X, y


def build_split_windows(
    tokens_by_key: dict[str, np.ndarray],
    pieces: pd.DataFrame,
    seq_len: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate windows from all selected pieces of a split.

    The third returned array stores the piece key of every window, which is
    useful for error analysis and for reporting how many pieces contributed.
    """
    xs, ys, groups = [], [], []
    for _, row in pieces.iterrows():
        key = row["key"]
        X, y = windows_for_piece(tokens_by_key[key], seq_len, stride)
        if len(X):
            xs.append(X)
            ys.append(y)
            groups.append(np.full(len(X), key, dtype=object))
    if not xs:
        raise ValueError("no windows built; check seq_len / piece selection")
    return (
        np.concatenate(xs).astype(np.int16),
        np.concatenate(ys).astype(np.int16),
        np.concatenate(groups),
    )


def generation_seeds(
    tokens_by_key: dict[str, np.ndarray],
    pieces: pd.DataFrame,
    seq_len: int,
    n_seeds: int,
    seed: int = config.SEED,
) -> list[dict]:
    """Pick held-out test pieces and return their first ``seq_len`` notes."""
    rng = random.Random(seed + 99)
    candidates = [
        row
        for _, row in pieces.iterrows()
        if len(tokens_by_key[row["key"]]) >= seq_len + 300
    ]
    chosen = rng.sample(candidates, min(n_seeds, len(candidates)))
    seeds = []
    for row in chosen:
        key = row["key"]
        seeds.append(
            {
                "key": key,
                "composer": row["composer"],
                "title": row["title"],
                "midi_filename": row["midi_filename"],
                "notes": tokens_by_key[key][:seq_len].astype(np.int16),
            }
        )
    return seeds


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Parse MAESTRO into cached pitch tokens")
    parser.add_argument("--force", action="store_true", help="re-parse even if cached")
    args = parser.parse_args()
    prepare_corpus(force=args.force)
