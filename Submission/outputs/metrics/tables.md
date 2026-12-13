### Next-note prediction on the held-out test split

| Model | T | Params | CE (nats) | PPL | Top-1 | Top-5 | Top-10 | CE gain vs bigram |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU (T=64) | 64 | 345,728 | 3.344 | 28.33 | 0.116 | 0.424 | 0.621 | 11.1% |
| GRU (T=32) | 32 | 345,728 | 3.366 | 28.95 | 0.117 | 0.409 | 0.612 | 10.9% |
| GRU (T=128) | 128 | 345,728 | 3.360 | 28.78 | 0.121 | 0.410 | 0.615 | 11.2% |
| MLP (T=64) | 64 | 2,171,520 | 3.658 | 38.79 | 0.092 | 0.316 | 0.494 | 2.8% |
| Unigram frequency | - | - | 4.034 | 56.46 | 0.027 | 0.132 | 0.265 | - |
| Bigram frequency | - | - | 3.762 | 43.04 | 0.083 | 0.268 | 0.431 | - |

### Sampling strategy (3 held-out seeds, 160 generated notes each)

| Strategy | Files | Unique pitch ratio | Pitch entropy (bits) | Repeat rate | Repeated 4-grams | JS vs train | Model NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy | 3 | 0.015 | 0.99 | 0.233 | 0.964 | 0.853 | 1.334 |
| T=0.8 | 3 | 0.198 | 4.24 | 0.050 | 0.002 | 0.388 | 2.698 |
| T=1.0 | 3 | 0.265 | 4.86 | 0.029 | 0.000 | 0.251 | 3.256 |
| T=1.2 | 3 | 0.296 | 5.07 | 0.036 | 0.000 | 0.179 | 3.597 |

### Windows used (stride 24, piece-level splits)

| Run | T | Train windows | Val windows | Test windows | Train notes |
|---|---:|---:|---:|---:|---:|
| gru_s64 | 64 | 28,786 | 6,614 | 7,117 | 697,115 |
| gru_s32 | 32 | 28,941 | 6,655 | 7,167 | 697,115 |
| gru_s128 | 128 | 28,461 | 6,535 | 7,007 | 697,115 |
| mlp_s64 | 64 | 28,786 | 6,614 | 7,117 | 697,115 |
