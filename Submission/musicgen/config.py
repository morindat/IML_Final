"""Project-wide paths and constants.

Everything is resolved relative to the submission root so the code can be run
from any working directory.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "maestro-v3.0.0"
META_CSV = DATA_DIR / "maestro-v3.0.0.csv"
PROCESSED_DIR = DATA_DIR / "processed"
TOKENS_NPZ = PROCESSED_DIR / "piece_tokens.npz"
PIECE_TABLE_CSV = PROCESSED_DIR / "pieces.csv"
DATA_STATS_JSON = PROCESSED_DIR / "data_stats.json"

OUT_DIR = ROOT / "outputs"
MODEL_DIR = OUT_DIR / "models"
METRIC_DIR = OUT_DIR / "metrics"
MIDI_DIR = OUT_DIR / "generated_midi"
FIG_DIR = OUT_DIR / "figures"
LOG_DIR = OUT_DIR / "logs"

for _d in (PROCESSED_DIR, MODEL_DIR, METRIC_DIR, MIDI_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Pitch tokens are integers 0..127 (the complete MIDI pitch range).
VOCAB_SIZE = 128

SPLITS = ("train", "validation", "test")

# Reproducibility
SEED = 42

# Sampling defaults (seconds per generated note; fixed-duration rendering)
NOTE_DURATION = 0.28
VELOCITY = 80
