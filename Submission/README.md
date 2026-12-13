# Piano Continuation with a Sequential Model

**Introduction to Machine Learning — Final Project, Option 2 (Music Generation)**

**Papaa Morindat — 1020241748**

---

## What this submission contains

A small recurrent neural network (a GRU) that learns to predict the next piano
note from the previous notes. It is trained on the **MAESTRO v3.0.0** dataset
and used to generate new piano continuations from short seed passages.

For submission:

| Item | Location |
|---|---|
| Runnable code (Python package) | `musicgen/` |
| Runnable notebook walkthrough | `notebooks/walkthrough.ipynb` |
| Short report (PDF) | `report.pdf` |
| Report source | `report/report.md`, `report/report.tex` |
| Generated MIDI files (12 main + 2 demos) | `outputs/generated_midi/` |
| Figures | `outputs/figures/` |
| Metrics and tables | `outputs/metrics/` |
| Dataset attribution and licence | `NOTICE.md` |

The report is kept short (under five pages) and uses plain language.

---

## Results at a glance

Tested on 40 held-out MAESTRO test performances (7,117 prediction windows,
172,849 notes):

| Model | Cross-entropy | Perplexity | Top-1 | Top-5 |
|---|---:|---:|---:|---:|
| Unigram frequency baseline | 4.034 | 56.46 | 2.66 % | 13.18 % |
| Bigram frequency baseline | 3.762 | 43.04 | 8.26 % | 26.75 % |
| **GRU, 64-note context** | **3.344** | **28.33** | **11.56 %** | **42.39 %** |

The GRU lowers cross-entropy by **11.1 %** relative to the bigram baseline and
predicts the exact next pitch 40 % more often (11.6 % vs 8.3 %).

Greedy decoding collapses into a short repeated figure on every seed, while
temperature sampling produces far more varied continuations:

| Decoding | Unique pitches (of 160) | Repeat rate | Pitch entropy | Repeated 4-grams |
|---|---:|---:|---:|---:|
| Greedy | 2.3 | 0.23 | 0.99 bits | 0.96 |
| Temperature 1.0 | 42.3 | 0.03 | 4.86 bits | 0.00 |

The full tables, sequence-length comparison, MLP control and error
analysis are in the report.

---

## Quick start

Python 3.10+ is required. The pipeline runs on a CPU (the experiments in this
submission used 4 CPU threads and no GPU).

```bash
cd Submission
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # includes report-building tools

# 1. Download MAESTRO v3.0.0 (56 MB) and unpack it
python -m musicgen.download

# 2. Parse the MIDI files once (about 3–4 minutes on a laptop CPU)
python -m musicgen.data

# 3. Train the four configurations used in the report
python -m musicgen.train --runs gru_s32 gru_s64 gru_s128 mlp_s64

# 4. Generate continuations and make the figures
python -m musicgen.sampling --run gru_s64 --seeds 3 --notes 160
python -m musicgen.plots --all

# 5. (optional) rebuild the PDF report
python report/build_report.py

# or run the whole pipeline with:
# make all
```

A quick smoke test (small subset, two epochs, about one minute) is available:

```bash
python -m musicgen.run_all --quick
```

The notebook `notebooks/walkthrough.ipynb` is a guided tour that loads the
saved model and generates two short continuations. It needs the trained
checkpoint, so run the pipeline first.

---

## Data

Source: **MAESTRO v3.0.0**, MIDI-only archive (Magenta).

| Property | Value |
|---|---|
| Performances | 1,276 |
| Note events parsed | 7,040,164 |
| Total duration | 198.99 hours |
| Official splits | 962 train / 137 validation / 177 test |
| Pitch vocabulary | MIDI pitches 0–127 |

The full corpus is parsed and cached, but the experiments use a fixed random
subset of each official split so that all four models train on a CPU in
reasonable time:

| Split | Pieces used | Notes used | Windows used (T=64) |
|---|---:|---:|---:|
| Train | 120 | 697,115 | 28,786 |
| Validation | 30 | 160,311 | 6,614 |
| Test | 40 | 172,849 | 7,117 |

### Tokenisation

1. Percussion tracks are ignored; all other instruments are merged.
2. Notes are sorted by `(onset, pitch, end)`. Simultaneous notes are therefore
   ordered by ascending pitch, which is a consistent tie-breaking rule.
3. Each note becomes one pitch token in `0..127`. Duration and velocity are not
   part of the core model.
4. Windows are built **inside one piece only**: 64 consecutive pitches are the
   input and the next pitch is the target. A stride of 24 controls how many
   windows are taken. No window crosses a piece or split boundary.
5. Frequency baselines are fitted on training notes only. The test split is
   never used for training, early stopping or baseline estimation.

Reproduction is deterministic: seed 42 is fixed for Python, NumPy and PyTorch,
and the piece subsets are drawn with a fixed seed.

---

## Model

```
input pitches (batch, 64)
        │
   Embedding (128 dimensions)
        │
   GRU (256 hidden units)
        │  final hidden state (batch, 256)
   Linear layer
        │
   scores for 128 possible next pitches
        │
   softmax → probability of each next pitch
```

- **Loss:** cross-entropy between the predicted distribution and the true next
  pitch.
- **Optimiser:** AdamW, learning rate 2e-3, weight decay 1e-4, gradient clipping
  at 1.0.
- **Regularisation:** dropout 0.2; early stopping on validation loss with
  patience 3.
- **Parameters:** 345,728 for every GRU configuration; the MLP control has 2,171,520.
- **Training time:** roughly 6–25 minutes per configuration on 4 CPU threads
  (T=128 is the slowest); the full set takes about 45 minutes.

The four configurations are:

| Run | What changes |
|---|---|
| `gru_s32` | GRU, context length 32 |
| `gru_s64` | GRU, context length 64 (main model) |
| `gru_s128` | GRU, context length 128 |
| `mlp_s64` | Non-sequential MLP over the same 64-note window |

The MLP is a control: it sees the same input but has no recurrent memory, so it
shows whether the order of the notes matters.

---

## Generated MIDI files

`outputs/generated_midi/` contains **12 main MIDI files** (plus two short
notebook demo files): three held-out test
pieces (Beethoven, Debussy and Rachmaninoff seeds) × four decoding strategies (greedy,
temperature 0.8, 1.0 and 1.2). Every file contains the 64-note seed followed by
160 generated notes, rendered as piano with a fixed 0.28 s note length. The seed
notes are quieter than the generated notes so the join is easy to hear.

A detailed index with diversity metrics for every file is in
`outputs/generated_midi/README.md`.

Suggested listening order:

1. `seed0_*_t0.8.mid` — most coherent balance of variety and local structure.
2. `seed0_*_t1.0.mid` — more adventurous, occasionally disorganised.
3. `seed0_*_greedy.mid` — illustrates the repetition failure of greedy decoding.

The generated files are derivative works of MAESTRO and are distributed under
**CC BY-NC-SA 4.0**.

---

## Repository layout

```
Submission/
├── README.md                  this file
├── report.pdf                 short report (< 5 pages)
├── report/
│   ├── report.md              report source
│   └── report.tex             LaTeX version
├── NOTICE.md                  dataset citation and licence
├── requirements.txt
├── Makefile
├── musicgen/
│   ├── download.py            fetch and unpack MAESTRO
│   ├── data.py                MIDI parsing, tokenisation, windows
│   ├── baselines.py           unigram and bigram frequency baselines
│   ├── models.py              GRU, LSTM and MLP models
│   ├── train.py               training, early stopping, test evaluation
│   ├── sampling.py            autoregressive generation and MIDI writing
│   ├── metrics.py             cross-entropy, top-k, diversity measures
│   ├── plots.py               all figures
│   ├── report_tables.py       Markdown tables and report numbers
│   ├── specs.py               experiment configurations
│   └── run_all.py             end-to-end runner
├── notebooks/
│   └── walkthrough.ipynb      runnable tour
├── data/                      MAESTRO is downloaded here (not committed)
└── outputs/
    ├── models/                trained checkpoints (.pt)
    ├── metrics/               JSON/CSV results and tables
    ├── generated_midi/        generated MIDI files + .npy token sequences
    └── figures/               PNG figures used in the report
```

---

## Limitations

- Only pitch is modelled. Rhythm and velocity are fixed at rendering time.
- The model writes a single melodic line; simultaneous notes in the source are
  flattened into a sequence and are not reconstructed as chords.
- 120 training pieces is a small fraction of MAESTRO. Training loss falls well
  below validation loss, so more data would probably improve results.
- Greedy decoding is repetitive, and temperature sampling can lose long-range
  structure. Neither strategy plans ahead.
- Musical quality is judged from listening and simple diversity statistics, not
  from a formal listening study.

## Licence and citation

The dataset is **MAESTRO v3.0.0**:

> Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C.-Z. A.,
> Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2019). *Enabling Factorized
> Piano Music Modeling and Generation with the MAESTRO Dataset.* ICLR 2019.
> arXiv:1810.12247.

MAESTRO is licensed under **Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**.
The generated MIDI files and any derived material are distributed under the
same licence. See `NOTICE.md` for the full attribution and BibTeX entry.
