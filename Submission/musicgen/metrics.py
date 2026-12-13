"""Shared evaluation metrics."""

from __future__ import annotations

import numpy as np


def summarise_log_probs(log_probs: np.ndarray, y: np.ndarray, ks=(1, 5, 10)) -> dict:
    """Aggregate next-token metrics from per-example log-probabilities.

    Parameters
    ----------
    log_probs : (N, V) array
        Log-probability assigned to every vocabulary item.
    y : (N,) integer array
        Ground-truth next pitch.
    """
    n = len(y)
    rows = np.arange(n)
    true_lp = log_probs[rows, y]
    ce = float(-true_lp.mean())
    # Rank of the true token: 1 + number of tokens with strictly higher prob.
    true_lp_col = true_lp[:, None]
    ranks = 1 + (log_probs > true_lp_col).sum(axis=1)
    out = {
        "n_windows": int(n),
        "cross_entropy": ce,
        "perplexity": float(np.exp(ce)),
        "mean_true_log_prob": float(true_lp.mean()),
    }
    for k in ks:
        out[f"top{k}_acc"] = float((ranks <= k).mean())
    out["mean_rank"] = float(ranks.mean())
    out["median_rank"] = float(np.median(ranks))
    return out, ranks, true_lp


def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen-Shannon divergence (base 2) between two discrete distributions."""
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def sequence_diversity(pitches: np.ndarray, train_pitch_dist: np.ndarray) -> dict:
    """Quantitative descriptors of a generated pitch sequence.

    These are proxies, not substitutes for listening: ``repeat_rate`` and
    ``repeated_4gram_ratio`` capture literal repetition, ``pitch_entropy``
    captures local variety, and ``js_vs_train`` measures how far the generated
    pitch distribution has drifted from the training corpus.
    """
    pitches = np.asarray(pitches, dtype=np.int64)
    n = len(pitches)
    counts = np.bincount(pitches, minlength=128).astype(np.float64)
    probs = counts / max(counts.sum(), 1)
    nz = probs[probs > 0]
    entropy = float(-(nz * np.log2(nz)).sum())
    pc = np.bincount(pitches % 12, minlength=12).astype(np.float64)
    pc /= max(pc.sum(), 1)
    pcnz = pc[pc > 0]
    pc_entropy = float(-(pcnz * np.log2(pcnz)).sum())
    repeat_rate = float(np.mean(pitches[1:] == pitches[:-1])) if n > 1 else 0.0
    if n >= 4:
        grams = np.stack([pitches[i : i + 4] for i in range(n - 3)])
        uniq = len({tuple(g) for g in grams})
        repeated_4gram_ratio = float(1.0 - uniq / len(grams))
    else:
        repeated_4gram_ratio = 0.0
    intervals = np.diff(pitches)
    mean_abs_interval = float(np.abs(intervals).mean()) if len(intervals) else 0.0
    return {
        "n_notes": int(n),
        "n_unique_pitches": int((counts > 0).sum()),
        "unique_ratio": float((counts > 0).sum() / n) if n else 0.0,
        "pitch_entropy_bits": entropy,
        "pitch_class_entropy_bits": pc_entropy,
        "repeat_rate": repeat_rate,
        "repeated_4gram_ratio": repeated_4gram_ratio,
        "mean_abs_interval": mean_abs_interval,
        "js_vs_train": js_divergence(probs, train_pitch_dist),
    }
