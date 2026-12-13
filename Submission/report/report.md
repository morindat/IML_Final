---
title: "Generating Piano Music with a Recurrent Neural Network"
subtitle: "Introduction to Machine Learning — Final Project, Option 2"
author: "Papaa Morindat · 1020241748"
date: "13 December 2026"
---

# 1. What the task is

The goal is to teach a model to continue a piece of piano music. The model is
given a short seed passage and must predict the next note, then the note after
that, and so on. Each prediction is a choice from the 128 MIDI pitches. This is
a sequential prediction problem: the right note depends on the notes that came
before it.

I train a small recurrent neural network (a GRU) on piano performances from the
MAESTRO dataset. The main questions are:

1. Can the model predict the next note better than a simple frequency baseline?
2. Does a longer input sequence help?
3. How does the decoding method change the generated music?

# 2. Data

I use **MAESTRO v3.0.0** (MIDI-only archive). The corpus contains 1,276 piano
performances, 7,040,164 note events and 198.99 hours of music. The official
splits are 962 training, 137 validation and 177 test performances. The dataset
is licensed under CC BY-NC-SA 4.0 and is cited at the end of this report.

Every MIDI file is parsed once. Percussion tracks are ignored and all other
instruments are merged. Notes are sorted by `(onset, pitch, end)`, so
simultaneous notes are ordered by pitch. Each note becomes one pitch token
between 0 and 127. Duration and velocity are not modelled in the core task.

Because training all 962 pieces on a CPU is slow, I use a fixed random subset
of each official split. The subsets are drawn independently, so no piece is in
two splits.

| Split | Official pieces | Pieces used | Notes used | Windows (T=64) |
|---|---:|---:|---:|---:|
| Train | 962 | 120 | 697,115 | 28,786 |
| Validation | 137 | 30 | 160,311 | 6,614 |
| Test | 177 | 40 | 172,849 | 7,117 |

Input windows are built **inside one piece**. A window contains 64 consecutive
pitches and the target is the next pitch. A stride of 24 controls how many
windows are taken. No window crosses a piece boundary. Frequency baselines are
fitted only on training notes. The test split is used once, after training.

# 3. Model and training

The model is deliberately small and easy to explain:

1. An **embedding** turns each pitch into a vector of 128 numbers.
2. A **GRU** reads the 64 vectors one at a time and keeps a hidden state of
   size 256. The hidden state is the model's memory of the notes heard so far.
3. A **linear layer** turns the final hidden state into 128 scores, one for
   each possible next pitch.
4. **Softmax** turns the scores into probabilities. The loss is the
   cross-entropy between these probabilities and the true next pitch.

In tensor terms, a batch of 256 windows has shape `(256, 64)`. After the
embedding it is `(256, 64, 128)`, after the GRU `(256, 64, 256)`, and the final
scores are `(256, 128)`. Only the last time step is classified.

I use AdamW with learning rate 2e-3, weight decay 1e-4 and gradient clipping at
1.0. Dropout is 0.2. The best epoch is chosen by validation loss with early
stopping (patience 3). Every GRU run has 345,728 trainable parameters; the MLP control has
2,171,520. I compare four configurations:

| Run | Change |
|---|---|
| GRU T=32 | shorter context |
| **GRU T=64** | main model |
| GRU T=128 | longer context |
| MLP T=64 | no recurrence (control) |

Two frequency baselines are fitted on training notes: a **unigram** model that
ignores context, and a **bigram** model that uses only the previous pitch.

# 4. Results

| Model | Cross-entropy | Perplexity | Top-1 | Top-5 | Top-10 |
|---|---:|---:|---:|---:|---:|
| Unigram baseline | 4.034 | 56.46 | 2.7 % | 13.2 % | 26.5 % |
| Bigram baseline | 3.762 | 43.04 | 8.3 % | 26.8 % | 43.1 % |
| GRU (T=64) | **3.344** | 28.33 | 11.6 % | 42.4 % | 62.1 % |
| GRU (T=32) | 3.366 | 28.95 | 11.7 % | 40.9 % | 61.2 % |
| GRU (T=128) | 3.360 | 28.78 | **12.1 %** | 41.0 % | 61.5 % |
| MLP (T=64) | 3.658 | 38.79 | 9.2 % | 31.6 % | 49.4 % |

When the exact pitch is wrong, the average absolute error is 11.55 semitones; 20.8 % of all predictions are within two semitones. The GRU clearly beats both baselines. With a 64-note context, cross-entropy
falls from 3.76 (bigram) to 3.34, a reduction of 11.1 %. Top-1 accuracy rises
from 8.3 % to 11.6 %, and top-5 accuracy from 26.8 % to 42.4 %. In other words,
the model has learned something beyond the overall pitch frequency and beyond
the single previous note.

The context length makes only a small difference. T=32, T=64 and T=128 score
3.37, 3.34 and 3.36 cross-entropy respectively, which suggests that most
of the useful information is local. The MLP, which sees the same 64 notes but
has no recurrent memory, is worse, so the order of the notes matters. It also
overfits much faster: its validation loss is best after one epoch and then
rises sharply.

![Test performance of the four neural configurations, compared with the
frequency baselines.](../outputs/figures/fig_model_comparison.png){width=100%}

The model does overfit. Training loss falls to about 3.24 while validation loss
stays near 3.43, and the best epoch is usually 3 or 4. More training data or
stronger regularisation would probably help. The important comparison is still
fair: every model uses the same pieces, the same stride and the same test set.

# 5. Generating music

For generation, the model is primed with the first 64 notes of a held-out test
piece. It then samples 160 new pitches. With **greedy decoding** it always picks
the most likely pitch. With **temperature sampling** it draws from
`softmax(scores / T)`, so a higher temperature gives a flatter distribution and
more variety. I use three test seeds and four decoding settings.

| Decoding | Unique pitches (of 160) | Entropy (bits) | Repeat rate | 4-gram repetition | NLL |
|---|---:|---:|---:|---:|---:|
| Greedy | 2.3 | 0.99 | 0.233 | 0.964 | 1.33 |
| T = 0.8 | 31.7 | 4.24 | 0.050 | 0.002 | 2.70 |
| T = 1.0 | 42.3 | 4.86 | 0.029 | 0.000 | 3.26 |
| T = 1.2 | 47.3 | 5.07 | 0.036 | 0.000 | 3.60 |

Greedy decoding fails in a very visible way: it settles into a short loop of
two or three pitches. Temperature sampling avoids this. At T=0.8–1.2 the
continuations use between 30 and 47 different pitches, have low immediate repetition and
much higher pitch entropy. The cost is that the model's own likelihood of the
output falls: the notes are less predictable, and some passages sound
disconnected. In listening, T=0.8 gave the best balance; T=1.2 was more varied
but less coherent.

![Piano roll of a seed continuation. Grey notes are the held-out seed, orange
notes are generated. Greedy decoding repeats two pitches; temperature sampling
produces a varied line.](../outputs/figures/fig_pianoroll.png){width=100%}

![Diversity statistics for greedy decoding and three
temperatures.](../outputs/figures/fig_sampling.png){width=100%}

All 12 main generated files (plus two short notebook demos) are in
`outputs/generated_midi/`, with a listening index in that folder. They are derivatives of MAESTRO and are shared under
CC BY-NC-SA 4.0.

# 6. Limitations

- Only pitch is modelled. Rhythm, duration and velocity are fixed when the MIDI
  is written, so the output sounds like a fast monophonic melody.
- Simultaneous notes are flattened into a sequence. The model does not
  reconstruct chords.
- The training subset is small (120 pieces). Training loss is much lower than
  validation loss, so the model is overfitting.
- Neither decoding method plans ahead. Greedy decoding loops, and temperature
  sampling can lose the thread after a few notes.
- Musical quality was judged by listening and by simple statistics, not by a
  formal listening test.

# 7. Conclusion

A small GRU can learn useful local structure in piano music. It predicts the
next pitch better than unigram and bigram baselines on held-out performances,
and longer context gives only a small extra gain. The decoding method matters
as much as the model: greedy decoding is repetitive, while temperature sampling
produces varied but less predictable music. The code, notebook, trained
checkpoints, figures and generated MIDI files are included so that every number
in this report can be reproduced.

# References

1. Hawthorne, C., Stasyuk, A., Roberts, A., Simon, I., Huang, C.-Z. A.,
   Dieleman, S., Elsen, E., Engel, J., & Eck, D. (2019). *Enabling Factorized
   Piano Music Modeling and Generation with the MAESTRO Dataset.* ICLR 2019.
   arXiv:1810.12247.
2. Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
   Schwenk, H., & Bengio, Y. (2014). *Learning Phrase Representations using RNN
   Encoder–Decoder for Statistical Machine Translation.* EMNLP 2014.
3. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural
   Computation, 9(8), 1735–1780.

# Licence

The MAESTRO dataset is distributed under the **Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**
licence. The generated MIDI files are adaptations of that data and are shared
under the same licence. The dataset is not redistributed here; it is downloaded
from the official URL by `musicgen/download.py`.
