# Generated MIDI continuations

Model: `gru_s64` (context length 64), 160 generated notes after each seed.

Each file starts with the 64-note seed from a held-out test piece (quieter) and then the generated continuation (louder).

| File | Seed piece | Decoding | Unique pitches | Repeat rate | Pitch entropy | Model NLL |
|---|---|---|---:|---:|---:|---:|
| `seed0_sonata_op_31_no_3_in_e_flat_greedy.mid` | Ludwig van Beethoven — Sonata Op. 31, No. 3 in E-flat Major | greedy | 2 | 0.000 | 1.00 | 1.23 |
| `seed0_sonata_op_31_no_3_in_e_flat_t0.8.mid` | Ludwig van Beethoven — Sonata Op. 31, No. 3 in E-flat Major | T=0.8 | 32 | 0.031 | 4.06 | 2.59 |
| `seed0_sonata_op_31_no_3_in_e_flat_t1.0.mid` | Ludwig van Beethoven — Sonata Op. 31, No. 3 in E-flat Major | T=1.0 | 33 | 0.031 | 4.52 | 3.10 |
| `seed0_sonata_op_31_no_3_in_e_flat_t1.2.mid` | Ludwig van Beethoven — Sonata Op. 31, No. 3 in E-flat Major | T=1.2 | 55 | 0.057 | 5.38 | 3.73 |
| `seed1_etude_pour_les_accords_greedy.mid` | Claude Debussy — Etude "Pour les accords" | greedy | 3 | 0.365 | 1.04 | 1.67 |
| `seed1_etude_pour_les_accords_t0.8.mid` | Claude Debussy — Etude "Pour les accords" | T=0.8 | 28 | 0.057 | 4.04 | 2.67 |
| `seed1_etude_pour_les_accords_t1.0.mid` | Claude Debussy — Etude "Pour les accords" | T=1.0 | 49 | 0.013 | 5.16 | 3.36 |
| `seed1_etude_pour_les_accords_t1.2.mid` | Claude Debussy — Etude "Pour les accords" | T=1.2 | 48 | 0.025 | 5.15 | 3.64 |
| `seed2_prelude_in_g_sharp_minor_op_greedy.mid` | Sergei Rachmaninoff — Prelude in G-Sharp Minor,Op. 32 No. 12 | greedy | 2 | 0.333 | 0.92 | 1.10 |
| `seed2_prelude_in_g_sharp_minor_op_t0.8.mid` | Sergei Rachmaninoff — Prelude in G-Sharp Minor,Op. 32 No. 12 | T=0.8 | 35 | 0.063 | 4.62 | 2.83 |
| `seed2_prelude_in_g_sharp_minor_op_t1.0.mid` | Sergei Rachmaninoff — Prelude in G-Sharp Minor,Op. 32 No. 12 | T=1.0 | 45 | 0.044 | 4.91 | 3.31 |
| `seed2_prelude_in_g_sharp_minor_op_t1.2.mid` | Sergei Rachmaninoff — Prelude in G-Sharp Minor,Op. 32 No. 12 | T=1.2 | 39 | 0.025 | 4.68 | 3.42 |

Two shorter demo files (`notebook_demo_*.mid`) are also written when
`notebooks/walkthrough.ipynb` is executed.

The generated files are derivative works of the MAESTRO dataset and are
distributed under CC BY-NC-SA 4.0. See `../../NOTICE.md` for attribution.
