"""Experiment configurations.

All runs use the same official splits and the same *number* of pieces per
split.  ``stride`` controls how densely windows are sampled inside each piece;
it is identical across runs so that differences come from the model and the
context length, not from different amounts of data.
"""

from __future__ import annotations

BASE = {
    "n_train_pieces": 120,
    "n_val_pieces": 30,
    "n_test_pieces": 40,
    "stride": 24,
    "batch_size": 256,
    "epochs": 10,
    "patience": 3,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "embedding_dim": 128,
    "hidden_size": 256,
    "num_layers": 1,
    "dropout": 0.2,
    "seed": 42,
    "num_threads": 4,
}

RUNS: dict[str, dict] = {
    # Main model used for the sampling study.
    "gru_s64": {**BASE, "model_type": "gru", "seq_len": 64},
    # Controlled sequence-length comparison.
    "gru_s32": {**BASE, "model_type": "gru", "seq_len": 32},
    "gru_s128": {**BASE, "model_type": "gru", "seq_len": 128},
    # Non-sequential control at the main context length.
    "mlp_s64": {
        **BASE,
        "model_type": "mlp",
        "seq_len": 64,
        "embedding_dim": 64,
        "hidden_size": 512,
        "dropout": 0.3,
    },
}

MAIN_RUN = "gru_s64"
