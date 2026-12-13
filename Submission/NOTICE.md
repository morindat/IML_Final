# Dataset attribution and licence

## MAESTRO v3.0.0

This project uses the **MAESTRO v3.0.0** dataset (MIDI-only archive):

- Curtis Hawthorne, Andriy Stasyuk, Adam Roberts, Ian Simon, Cheng-Zhi Anna
  Huang, Sander Dieleman, Erich Elsen, Jesse Engel, and Douglas Eck.
  *Enabling Factorized Piano Music Modeling and Generation with the MAESTRO
  Dataset.* International Conference on Learning Representations (ICLR), 2019.
  arXiv:1810.12247.
- Dataset page: <https://magenta.tensorflow.org/datasets/maestro>
- Download: <https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip>
  (56 MB, 1,276 MIDI performances, ~198.7 hours, 7.04 million notes)
- **Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0)**
  <https://creativecommons.org/licenses/by-nc-sa/4.0/>

### What the licence means here

- The MAESTRO recordings/MIDI files remain under CC BY-NC-SA 4.0.  They are
  **not** redistributed in this submission; `musicgen/download.py` fetches them
  from the official URL. The small metadata CSV and the processed pitch-token
  cache in `data/` are derived from MAESTRO and are shared under the same
  licence.
- The generated MIDI files in `outputs/generated_midi/` are adaptations
  produced by a model trained on MAESTRO.  They are therefore distributed under
  the same **CC BY-NC-SA 4.0** licence, with attribution to MAESTRO above.
- The source code in `musicgen/` may be reused for non-commercial purposes
  under CC BY-NC-SA 4.0 as well; if you prefer a permissive licence for the
  code alone, state that separately and keep the dataset-derived outputs under
  CC BY-NC-SA 4.0.

### Citation (BibTeX)

```bibtex
@inproceedings{hawthorne2019maestro,
  title     = {Enabling Factorized Piano Music Modeling and Generation with the {MAESTRO} Dataset},
  author    = {Hawthorne, Curtis and Stasyuk, Andriy and Roberts, Adam and Simon, Ian and Huang, Cheng-Zhi Anna and Dieleman, Sander and Elsen, Erich and Engel, Jesse and Eck, Douglas},
  booktitle = {International Conference on Learning Representations},
  year      = {2019},
  url       = {https://arxiv.org/abs/1810.12247}
}
```

### Official split sizes (v3.0.0)

| Split | Performances |
|---|---:|
| Train | 962 |
| Validation | 137 |
| Test | 177 |
| **Total** | **1,276** |

The experiments in this submission use a fixed random subset of each official
split (reported in the README and report) so that the full pipeline trains on
a CPU in reasonable time; no piece appears in more than one split and no
window crosses a piece boundary.
