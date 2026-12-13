"""Frequency-based baselines for next-note prediction.

Two baselines are fitted on the *training split only*:

* **Unigram**: P(next) estimated from the training pitch histogram.
* **Bigram**: P(next | previous note) from training adjacent-note pairs, with
  add-alpha smoothing and a unigram back-off for unseen contexts.

Both are deliberately simple and have no notion of the longer context, which
makes them the reference point for the sequential models.
"""

from __future__ import annotations

import numpy as np

from . import config


def fit_unigram(pieces: list[np.ndarray], alpha: float = 0.5) -> np.ndarray:
    """Return a smoothed 128-way pitch distribution from training pieces."""
    counts = np.zeros(config.VOCAB_SIZE, dtype=np.float64)
    for tokens in pieces:
        counts += np.bincount(tokens, minlength=config.VOCAB_SIZE)
    counts += alpha
    return counts / counts.sum()


def fit_bigram(pieces: list[np.ndarray], alpha: float = 0.5) -> np.ndarray:
    """Return a (128, 128) row-stochastic matrix P(next | previous)."""
    counts = np.zeros((config.VOCAB_SIZE, config.VOCAB_SIZE), dtype=np.float64)
    unigram_counts = np.zeros(config.VOCAB_SIZE, dtype=np.float64)
    for tokens in pieces:
        if len(tokens) < 2:
            continue
        prev = tokens[:-1].astype(np.int64)
        nxt = tokens[1:].astype(np.int64)
        np.add.at(counts, (prev, nxt), 1.0)
        unigram_counts += np.bincount(tokens, minlength=config.VOCAB_SIZE)
    # Add-alpha smoothing, with an empirical unigram prior for empty contexts.
    prior = (unigram_counts + alpha) / (unigram_counts.sum() + alpha * config.VOCAB_SIZE)
    smoothed = counts + alpha * prior[None, :]
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def evaluate_baselines(
    unigram: np.ndarray,
    bigram: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    ks=(1, 5, 10),
) -> dict:
    """Evaluate both baselines on aligned windows ``X`` / targets ``y``."""
    from .metrics import summarise_log_probs

    n = len(y)
    log_unigram = np.log(np.tile(unigram, (n, 1)))
    last = X[:, -1].astype(np.int64)
    log_bigram = np.log(bigram[last])

    uni_metrics, _, _ = summarise_log_probs(log_unigram, y, ks)
    bi_metrics, _, _ = summarise_log_probs(log_bigram, y, ks)
    return {
        "unigram": uni_metrics,
        "bigram": bi_metrics,
        "n_windows": int(n),
    }
