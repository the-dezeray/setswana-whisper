# Setswana ASR with Whisper

Fine-tuning OpenAI Whisper for **Setswana (`tsn`)** and documenting the method in enough detail to
reproduce it. The goal is a usable model plus a technical report — not a leaderboard position.

**Status:** ladder, base-epoch and medium probes complete (15 December 2026); next runs after the 19 Dec quota reset.
Numbers below are measured, not projected.

## Results so far

Anchor dev: 300 clips / 0.68 h / 8 speakers from ANV `tsn/dev`, identical audio for every row.
Greedy decoding. 95% CI is a 1,000-sample bootstrap over utterances.

| Model | Params | Train data | Steps | Train min | WER | CER | 95% CI |
|---|---|---|---|---|---|---|---|
| whisper-tiny | 37.8 M | 3,000 clips / 7.64 h | 1,000 | 22.8 | 24.44 | 10.47 | 21.2–27.4 |
| whisper-base | 72.6 M | 3,000 clips / 7.64 h | 1,000 | 48.1 | 22.33 | 10.14 | 19.6–25.1 |
| whisper-small | 241.7 M | 3,000 clips / 7.64 h | 872 * | 150.0 | 20.03 | 8.12 | 17.5–22.3 |
| whisper-medium | 763.9 M | 3,000 clips / 7.64 h | 654 * | 360.4 | 17.71 | 6.92 | 15.4–20.1 |
| turbo-tsn (frozen teacher) | 809 M | ANV | — | — | **10.55** | 4.50 | — |

`*` stopped by a wall-clock cap; both were still improving.

- Zero-shot Whisper is unusable on Setswana: 119–148 WER depending on the forced language token.
- Beam search loses 0.7–1.9 WER at every size on this dev, including for the teacher. Greedy is the
  primary metric.
- The size curve is shallow: 38 M → 764 M buys 6.7 WER while the teacher is still 7.2 ahead. At
  7.6 h the bottleneck is data, not capacity.

## Data ladder and epoch probes

Same anchor and the same 2,889 official NCHLT test clips for every row. Greedy decode.

| Rung | Model | Clips | Speakers | Epochs | Steps | ANV anchor WER | NCHLT WER |
|---|---|---|---|---|---|---|---|
| 7.64 h | whisper-small | 3,000 | 29 | 5.33 | 1,000 | 18.86 | 32.74 |
| 20 h | whisper-small | 7,715 | 76 | 2.07 | 1,000 | **14.79** | 33.35 |
| 40 h | whisper-small | 15,434 | 149 | 1.04 | 1,000 | 14.94 | **30.16** |
| 40 h base | whisper-base | 15,434 | 149 | 1.04 | 1,000 | 18.11 | 56.16 |
| 40 h base 2 ep | whisper-base | 15,434 | 149 | 2.07 | 2,000 | 13.43 | 47.34 |
| 40 h base 4 ep | whisper-base | 15,434 | 149 | 4.15 | 4,000 | **12.62** | 34.25 |
| 20 h medium | whisper-medium | 7,715 | 76 | 1.87 | 900 | 14.43 | 32.91 |
| teacher (frozen, not trained) | turbo-tsn | — | — | — | — | **10.55** | **24.30** |

- In-domain, more data helps up to 20 h: 7.64 → 20 h is **+4.07 WER**, paired 95% CI +2.55 to
  +5.61. At fixed 1,000 steps, 20 → 40 h is flat (−0.15, CI crosses zero).
- Out-of-domain the gain arrives later: 20 → 40 h is **−3.19 WER** on NCHLT (CI −5.13 to −0.40).
- The frozen teacher loses **13.75 WER** on NCHLT (10.55 → 24.30), so it is not a clean distillation
  source outside ANV either.
- **Medium buys nothing.** At 20 h, medium (764 M) scores 14.43 / 32.91 against small's
  14.79 / 33.35 — paired differences +0.36 and +0.44, both CIs cross zero — for 2.8× the
  training time (473 vs 167 min). The 7.64 h sweep's size ranking was a compute artefact.
- The 1,000-step base probe was **under-trained**, not capacity-limited: 1.04 epochs. At 4,000
  steps (202 min of training vs small's 175.5 min for 1,000 steps) base reaches 12.62 anchor and
  34.25 NCHLT. Against small at 40 h the paired differences are +2.32 anchor and −4.10 NCHLT —
  neither is distinguishable under the speaker-clustered bootstrap.

## Data

| Corpus | Access | Size | Use |
|---|---|---|---|
| ANV / Swivuriso `tsn` | gated on HF (`dsfsi-anv/za-african-next-voices`) | 84,390 train clips / **425.80 h raw**, 413 speakers | training + held-out dev |
| NCHLT Setswana | public (`danielshaps/nchlt_speech_tsn`), CC BY 3.0 | 55,515 train / 2,889 test | test only in this phase |
| Common Voice 27 `ts` | public | ~4.9 h | external test |
| FLEURS `tsn` | public | ~12 h | external test |

Verified facts about ANV `tsn` (see `LOG.md`):

- Splits are **speaker-disjoint**: pairwise speaker overlap is exactly 0 for train/dev,
  train/dev_test, dev/dev_test.
- The training recipe filters to 1.5–20 s and 4–30 chars/s, which leaves **146.26 h** of the 425.80 h.
  Most of the corpus is long-form audio that this recipe does not use.
- Streaming order is **speaker-clustered**, so a 3,000-clip prefix covers only 29 speakers and is
  ~96% scripted. Larger prefixes add speakers and unscripted audio along with hours; this is
  reported as a covariate rather than hidden.

## Method

The core recipe is full fine-tune, effective batch 16 (8 × grad-accum 2), AdamW, linear warmup of
10%, fp16 autocast, gradient checkpointing, and a size-scaled learning rate (tiny 1e-4, base 5e-5,
small 3e-5, medium 2e-5). Text is normalized by NFD diacritic stripping, lowercasing, and
punctuation removal.

The data ladder fixes the **step count** (1,000) rather than the epoch count, so every rung costs
the same GPU time and only the number of unique hours changes. Rungs are strict prefixes of one
deterministic stream (`seed=42`, shuffle buffer 100), which makes the 7.64 h rung an exact rerun of
the sweep. The base epoch probes keep data fixed at 40 h and vary steps (1,000 / 2,000 / 4,000) to
separate capacity from training budget.

Reproducibility gates baked into the kernels:

- ANV revision `9e95988ca3349524dfdf6c16a5b94a085001f591`, NCHLT revision
  `3d186f09f2e7c3fc433ab5deb2e9e20412830074`.
- 3,000-clip train prefix must hash to `2aa0f746cefd3a89`.
- 300-clip anchor dev must hash to `1be8cd6ef00869d6`.
- A mismatch aborts the kernel instead of producing an incomparable number.

## Repository layout

```
kaggle/            Kaggle kernels: cache, eval, train, size sweep, data ladder, teacher audit
kaggle/_gen_*.py   generators that write the kernels from one template
preflight/         CPU checks: split integrity, ladder sizing, NCHLT authenticity
manifests/         the 300-clip anchor and 3,000-clip train manifests (text + durations)
colab/             early Colab cache/eval scripts
report/            report generator and ladder analysis (PDF at the repo root)
logs/              sweep summary, ladder tables, pre-flight JSON, per-run result JSON
LOG.md             full experiment log, including failures
PLAN.md            current plan of record and compute budget
```

## Reproducing

The kernels embed no credentials. Set them in the environment before pushing:

```bash
export HF_TOKEN=hf_...          # read access to the gated ANV dataset
export KAGGLE_API_TOKEN=...     # Kaggle CLI
python kaggle/_gen_ladder.py    # regenerate the kernel scripts
kaggle kernels push -p kaggle/10-teacher-audit
kaggle kernels push -p kaggle/08-ladder-7-20
```

Pre-flight is CPU-only and needs no GPU:

```bash
python preflight/anv_splits.py
python preflight/ladder_size.py
python preflight/nchlt_check.py
```

## Caveats

- The anchor dev has 8 speakers. It is good for paired comparisons between models on identical
  audio, not for absolute claims about the language.
- The 300-clip dev and the 3,000-clip train cache were built with different shuffle buffers; they
  are speaker-disjoint by split, and the manifests here let anyone rebuild both exactly.
- All training results in this repo are single-seed.

## Licence

Code: MIT. Model weights: MIT (derived from OpenAI Whisper, MIT). NCHLT is CC BY 3.0 and is used
for evaluation only; see its citation in `LOG.md`.
