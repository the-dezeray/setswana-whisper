# Different mission: frozen-encoder ablation on Colab (independent of the Kaggle ladder)

**Audience:** a fresh agent session with no prior context. Read this whole file first, then `LOG.md`
(especially the "Pre-flight for the data ladder" section) and `logs/ladder_summary.txt`.
The main session owns Kaggle and the paper. **You own Colab only.** Do not touch the Kaggle queue,
do not edit `LOG.md`/`PLAN.md`/`report/`, and do not upload anything to Hugging Face.

## One-line goal

Train whisper-small on the *same* 7.64 h ANV subset as the main run but with the **encoder frozen**,
and report whether the gain over zero-shot comes from the acoustic encoder or the decoder. One
training run, ~2.5 h, fully checkpointed to Drive. This is an ablation the Kaggle ladder does not
cover, so it is genuinely new work rather than a duplicate.

## Why Colab and not Kaggle

The Kaggle quota is committed to the teacher audit and the 7.64/20/40 h ladder (two GPU slots, ~13 h).
This job runs on the user's spare free Colab T4 (0 compute units, **max ~4 h 30 min**, may disconnect
without warning). It must be resumable from Drive and must not depend on Kaggle credentials.

## Verified facts (do not re-derive, but do sanity-check in-session)

- ANV `tsn` split is speaker-disjoint: train 413 speakers / 84,390 clips / 425.80 h raw, dev 24 /
  4,949 / 24.95 h, dev_test 25 / 5,269 / 25.78 h. Pairwise speaker overlap = 0.
- The training recipe filters to **1.5 s ≤ duration ≤ 20 s** and 4–30 chars/s. Under that filter the
  train split is 55,673 clips / **146.26 h**.
- The main run's 7.64 h rung is the first **3,000 clips** of a deterministic stream
  (`load_dataset(...).filter(keep).shuffle(seed=42, buffer_size=100)`, then take 3,000).
  Its text fingerprint is `2aa0f746cefd3a89`. Reproduce it exactly.
- That 3,000-clip set covers only **29 speakers** and is ~96% scripted. That is a property of the
  stream order, not a bug; report it.
- Reference number to compare against: **whisper-small fully fine-tuned on those 3,000 clips, 1,000
  steps, effective batch 16, LR 3e-5 → WER 20.03 / CER 8.12** on the 300-clip anchor dev
  (95% CI 17.5–22.3). Beam 5 was worse (20.68), so use greedy.
- The anchor dev is 300 clips / 0.68 h / 8 speakers, built with the same `keep` filter,
  `shuffle(seed=42, buffer_size=500)`, first 300 clips. Text fingerprint `1be8cd6ef00869d6`.
  Manifest: `preflight/sweep_out/dev.json` (fields: offset, length, text; audio is ANV `dev`).
  Train manifest: `preflight/sweep_out/train.json`.
- If a rebuilt anchor's fingerprint does not match, stop and report a harness mismatch. Do not
  substitute a different dev and call the numbers comparable.

## Constraints

- **Colab GPU only.** No Kaggle kernels, no Kaggle datasets, no Kaggle quota.
- No NCHLT training. NCHLT is held out as an external test in this phase.
- No KD, no release packaging, no model card, no HF upload.
- One Colab session at a time.
- Never print HF tokens into cell output, saved notebooks, or files.
- Idempotent cells: the runtime can die at any point. Save every 100 steps to Drive.

## Inputs

- ANV is gated: needs a read-scoped HF token. Ask the user to add `HF_TOKEN` in Colab Secrets
  (key icon) or run `huggingface_hub.login()`. The token that exists in the project files is
  read-only and must not be pasted into a notebook cell.
- Do **not** use `desireechingwaru/tsn-cache`'s `dev.json`: it is a different, 3-speaker dev.
  The sweep manifests in `preflight/sweep_out/` are the authority.
- Pin the dataset revision: ANV `9e95988ca3349524dfdf6c16a5b94a085001f591`.
- `datasets[audio]==3.6.0`, `transformers==4.52.4`, `jiwer`, `soundfile`, `scipy`, `accelerate`.

## Build the data (one pass, ~15 min)

Reuse the project's `norm()` and `keep()` exactly as in `kaggle/_gen_ladder.py` (lowercase, NFD
diacritic strip, `[^\w\s'-] → space`, then bracket check). Stream `tsn/train`, apply `keep` via
`filter(input_columns=["duration","transcript"])`, `shuffle(seed=42, buffer_size=100)`,
`cast_column("audio", Audio(decode=False))`, decode to 16 kHz mono int16, write one flat `.i16`
plus a JSON manifest. Stop at 3,000 clips and **assert the text fingerprint `2aa0f746cefd3a89`**.
Then build the 300-clip anchor the same way from `tsn/dev` with `buffer_size=500` and assert
`1be8cd6ef00869d6`. Write both to Drive so a disconnect does not cost the build.

## Train the ablation (the actual experiment)

1. Load `openai/whisper-small` in fp32. Set `requires_grad=False` on **every** encoder parameter
   (including `encoder.conv1/conv2`, embeddings, all layers, and `encoder.layer_norm`). Decoder,
   `proj_out`, and the cross-attention stay trainable. Print the trainable/total parameter count.
2. Same recipe as the reference run: 1,000 steps, per-device batch 8 × grad-accum 2, LR **3e-5**,
   warmup 100, AdamW, fp16 autocast, gradient checkpointing off (it is not needed when the encoder
   is frozen), no SpecAugment, `max_new_tokens=200`, `generation_config.language="swahili"`,
   `task="transcribe"`, `forced_decoder_ids=None`.
3. Eval greedy on the 300-clip anchor every 250 steps (cheap: ~45 s). Save a checkpoint to Drive
   every 100 steps into `MyDrive/yapper-colab/2026-12-12/frozen-encoder/`.
4. At step 1,000, evaluate greedy on the anchor and, if ≥ 45 min remain, on NCHLT test
   (2,889 clips, 8 speakers, 2.76 h, public, CC BY 3.0) as a secondary point.
5. Write `summary.json` + `README.md` with: trainable params, step curve, final anchor WER/CER,
   the 20.03 reference, the delta, and wall time. Also write per-utterance JSON so the delta can be
   bootstrapped later.

**Interpretation to report:** if the frozen-encoder run lands within ~1 WER of 20.03, adaptation is
mostly in the decoder and a frozen-encoder + adapter deployment is viable. If it is 3+ WER worse,
the encoder is doing real acoustic adaptation and freezing it is not a shortcut.

## Timing / abort rules

- Start only after the user confirms the Kaggle kernels are running, so the 4 h 30 min window
  overlaps them instead of delaying them.
- Do not start training with < 2 h 15 min of runtime left.
- If the build takes > 25 min, abort and report; the stream is slower than expected.
- If the anchor fingerprint mismatches, stop — a different dev invalidates the comparison.

## Fallbacks

- **No HF token:** stop and ask the user. Do not try to scrape the gated dataset.
- **Runtime dies mid-training:** reconnect and resume from the last Drive checkpoint with
  `trainer.train(resume_from_checkpoint=...)`. Verify the frozen-encoder flags are reapplied.
- **RAM crash while building:** write int16 (not float32) and free the dataset handle before training.
- **NCHLT load fails:** it is public; retry with streaming. It is optional for this mission.

## Deliverable

A short table:

| run | data | steps | trainable | anchor WER | anchor CER | NCHLT WER |
|---|---|---|---|---|---|---|
| full fine-tune (reference) | 3,000 clips / 7.64 h | 1,000 | 241.7 M | 20.03 | 8.12 | — |
| frozen encoder | same | 1,000 | ... | ... | ... | ... |

Plus one paragraph of interpretation and the Drive paths. Do not claim a paper result until the
main session folds it into the report.
