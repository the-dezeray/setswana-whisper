# Setswana Whisper: plan of record

**Goal.** Ship a usable Setswana ASR model and a technical report that documents, in enough detail to
reproduce it, how the model was built: data, splits, recipe, kernels, tooling, failures, hashes.
Beating a leaderboard entry is **not** the objective. The 48% `misterkissi` model is ignored.

Last updated: 2026-12-12.

## What we know

| Model | Data | Steps | Dev WER (300 clips / 8 spk) |
|---|---|---|---|
| whisper-tiny | 7.64 h | 1,000 | 24.44 |
| whisper-base | 7.64 h | 1,000 | 22.33 |
| whisper-small | 7.64 h | 872 | 20.03 |
| whisper-medium | 7.64 h | 654 | 17.71 |
| turbo-tsn teacher (frozen) | ANV | 1,000 × 64 | 10.55 |

The size curve is shallow (38 M → 764 M buys 6.7 WER) and the teacher is 7.2 WER ahead. At 7.6 h the
bottleneck is data, not capacity. The 7.64 h cache covered only 29 speakers.

Corpus reality (verified 12 Dec): ANV `tsn` train is 425.80 h raw but **146.26 h** after the recipe's
1.5–20 s + rate filter. dev 24.95 h raw / 7.76 h eligible, dev_test 25.78 / 9.00. Splits are
speaker-disjoint. NCHLT test is the official 8-speaker suite (2,889 clips, 2.76 h).

## Phase 1 — ladder + teacher audit (running now)

Two parallel channels, fixed compute: **1,000 steps × effective batch 16**, greedy decode.

**Channel A — teacher audit** (`tsn-teacher-audit`, ~1 h). Frozen turbo-tsn, no training, on the
300-clip anchor + full NCHLT test. Answers: is the teacher's skill general enough that distillation
could transfer, or is it ANV-specific?

**Channel B — data ladder** (`tsn-ladder-7-20`, then `tsn-ladder-40`, ~12.5 h). whisper-small on
nested prefixes of one deterministic stream: 7.64 h → 20 h → 40 h. Plus whisper-base at 40 h as the
capacity probe. Rungs are strict prefixes (seed 42, buffer 100), gated on the 3,000-clip fingerprint
`2aa0f746cefd3a89`, so the first rung is an exact rerun of 20.03.

Every model is scored on the anchor (teacher-comparable) and on NCHLT test (external corpus).
Per-utterance hypotheses are saved for speaker-clustered bootstrap.

## Decision rules

- 20 → 40 h gain < 0.5 WER: data has stopped being the lever at this recipe. Stop the ladder.
- 40 h gain ≥ 1.5 WER over 20 h: add a 60 h rung (fits: 60 h is 41% of the 146 h ceiling).
- 40 h worse than 20 h: under-trained at 1.2 epochs. Run 2,000 steps at 40 h before concluding.
- Teacher–student gap ≥ 3 WER **and** the teacher holds up OOD: run the CE vs CE+KD ablation.
- Gap ≤ 2 WER, or the student beats the teacher OOD: skip KD. The supervised ladder is the story.
- Report the rung confound: higher rungs add speakers and unscripted audio along with hours
  (7.6 h ≈ 29 spk / 96% scripted; 40 h ≈ 150 spk / 59% scripted).

## Phase 2 — release run

At the knee of the curve (expected 40 h): 3,000–5,000 steps, cosine schedule, one seed, same recipe.
Then evaluate on full eligible ANV dev (3,316 clips / 24 speakers), dev_test (3,587 / 25), NCHLT test,
Common Voice 27, FLEURS.

Package: fp32 + int8/CT2 + whisper.cpp, model card, Gradio Space, per-utterance eval JSON.
Needs a **write-scoped HF token** — the current one is read-only, so nothing can be uploaded yet.

## Phase 3 — paper

arXiv technical report. Main figure: WER vs unique hours at fixed compute, with speaker/type
covariates. Also: the teacher OOD table, the size sweep, the frozen-encoder ablation (Colab), the
failure log (LoRA dtype bug, 3-speaker dev, speaker-clustered streaming), dataset hashes and pinned
revisions. Paper scope is the model and the method, not a leaderboard position.

## Compute budget

Kaggle: 30.00 h available, refresh 2026-12-19.

| Item | Est. h |
|---|---|
| teacher audit | 1 |
| ladder 7.64 + 20 h | 7 |
| ladder 40 h + base 40 h | 5.5 |
| release run | 9 |
| eval + buffer | 4 |
| **total** | **26.5** |

Colab (separate, 0 compute units, ~4 h 30 min window): frozen-encoder ablation, in
`different mission.md`.

## Guardrails

- Never train on NCHLT or on any ANV dev split.
- Never blend a corpus change into a data-volume comparison.
- Rotate the HF and Kaggle tokens after this phase; both are embedded in project files.
