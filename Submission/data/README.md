# Data directory

The raw MAESTRO MIDI files are **not** included in the submission (about
140 MB). Download and unpack them with:

```bash
python -m musicgen.download
```

Included here:

| File | Description |
|---|---|
| `maestro-v3.0.0.csv` | Official MAESTRO metadata and split assignments |
| `processed/pieces.csv` | Per-piece table with note counts and split |
| `processed/piece_tokens.npz` | Cached pitch-token sequences (one array per piece) |
| `processed/data_stats.json` | Corpus-level counts reported in the README and report |

The processed token cache is derived from MAESTRO and is therefore shared under
**CC BY-NC-SA 4.0**. It is included so that training can be reproduced without
re-parsing the MIDI files. Deleting `processed/` and running
`python -m musicgen.data` rebuilds it.
