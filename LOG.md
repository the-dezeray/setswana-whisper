# Experiment log: Setswana Whisper

## How I accessed things

- **OpenCode:** the agent runs inside OpenCode on Windows. Project folder: `C:\Users\HP\Downloads\dev\research\yapper`.
- **MCP config:** `opencode.json` in the project folder, server `colab-mcp`, type `local`, launched with `uvx git+https://github.com/googlecolab/colab-mcp`.
- **MCP server:** started by OpenCode after a restart. After restarting, the server showed as connected, but the notebook tools were not attached until I called `open_colab_browser_connection` (returned `true`).
- **Notebook:** "Setswana Whisper fine-tune (tiny first run)" in the Colab browser tab. Accessed through the `colab-mcp` tools: `get_cells`, `add_code_cell`, `update_cell`, `run_code_cell`.

## Baseline (first run, tiny v0)

| Setting | Value |
|---|---|
| Train / dev clips | 1000 / 100 |
| Speakers (train / dev) | 14 / 6 |
| Steps, LR | 250, 1e-5 |
| Best WER / CER | 53.1 / 19.5 (step 100) |
| Zero-shot WER / CER | ~135.8 / ~76.6 |

## Session notes

- Colab runtime had been reset. Ran c01 (install, OK with a harmless pip conflict warning) and c03 (config) before c04.
- c04 updated with diacritic-stripping `norm()` (run 1 code).
- c04 failed twice: Hugging Face read timeouts downloading `tsn/train-00108-of-00216.parquet`. A third retry hit `train-00037`.
- Added a connectivity-check cell (index 4) that sets longer HF download timeouts and tests the connection. It passed (0.2s).
- Retried c04 after that; it was still resolving data files at last check. Run 1 results still pending.
- New runtime (T4). Ran c01, c03, c04 (data loaded: 1000 train clips / 2.78 h / 14 speakers; 100 dev clips / 0.22 h / 6 speakers).
- Ran c06 (helpers), then c08 baseline with diacritic-stripped norm: WER 135.7, CER 76.3.
- Run 1 training (c10, 250 steps, LR 1e-5) finished in ~21 min. Eval (c11): **WER 43.4, CER 13.9** on 100 dev clips. Kept (beats 53.1 / 19.5 by ~10 WER).
- Note: first-run numbers used the old norm, so the comparison is approximate. Dev references changed with the norm.
- Next: run 2 (LR 3e-5). c10 must reload a fresh model, because training modifies the model in place.
- Run 2 (c10 rewritten: fresh model, LR 3e-5) started. At last check, output showed "Writing model shards" and no TrainOutput yet. Output length was unchanged across several checks, so status is unclear. Still running or stalled, to be confirmed.
- After the runtime reconnect: browser connection restored (result true). The c10 output showed 3 checkpoint saves, then stopped changing. No TrainOutput yet. Status: possibly stalled.
- Run 2 finished (train loss 0.92). Eval (c11): **WER 30.5, CER 10.8**. Kept (beats run 1 by 13 WER).
- Run 3 (SpecAugment on top of run 2, time 0.05, feature 0.05) started. c10 patched to set apply_spec_augment, mask_time_prob, mask_feature_prob after set_gen. At last check: no output change, no TrainOutput yet. Status: running, unconfirmed.
- Later check: output reached the "missing keys" line (final stage, before TrainOutput). Still no TrainOutput. Eval (c11) not yet run for run 3.
- Runtime disconnected during run 3 training. Run 3 is lost (no TrainOutput, no eval).
- After reconnecting the browser (result true), restarted the setup: c01 (install) started but produced no new output for several checks. The runtime appears not to be responding.
- Next: restart the Colab runtime (Runtime > Restart session), then rerun c01, c03, c04, c06, c10 (run 3 config), c11.
- New runtime after restart. Ran c01, c03, c04 (same data counts), c06. Started run 3 (c10, SpecAugment).
- Run 3 training finished (train loss 1.13, ~23 min). c11 first failed with `NameError: baseline` (fresh kernel, c08 not run). Fixed c11 to only call evaluate_model.
- Run 3 eval: **WER 30.5, CER 10.6**. No real change vs run 2 (30.5 / 10.8). SpecAugment dropped.
- Note: TrainOutput arrives as an `execute_result` output, not a stream. Check both when polling.
- Run 4 (decode-only, beam 5 + no_repeat_ngram_size=3 + attention_mask, on the run 3 model): **WER 27.7, CER 10.2**. Kept (free at inference). Note: feature extractor needs return_attention_mask=True; it returns no mask by default.
- Run 5 setup: N_TRAIN=5000, N_EVAL=300, MAX_STEPS=1500, EVAL_EVERY=150, LR 3e-5, no SpecAugment. SpecAugment lines removed from c10; c11 now reports both greedy and beam.
- First run-5 data load crashed Colab ("session crashed after using all available RAM"): 5000 clips as float32 audio is ~3-4 GB.
- Fix: store audio as int16 (`to_i16` / `as_float`), which halves RAM; c04 now frees old lists and reports GB used. c06/_decode updated to convert int16 back to float and to support greedy and beam.
- Run 5 data load started in a fresh runtime. Takes >15 min so far (streaming + per-file audio download + shuffle buffer of 500).
- Run 5 data load then hung >30 min with no prints; left it to be interrupted. Rewrote c04 with 30s HF timeouts, skip-on-failure, progress every 250 clips, shuffle buffer 100. Reduced to N_TRAIN=3000 / N_EVAL=300 / MAX_STEPS=1200.

## Reference target: DSFSI model card

`dsfsi-anv/whisper-large-v3-turbo-anv-tsn`: whisper-large-v3-turbo (0.8B), fine-tuned on this same dataset, LR 1e-5, 1000 steps, batch 64.

| Step | Val loss | WER |
|---|---|---|
| 200 | 0.2627 | 18.77 |
| 400 | 0.1843 | 14.63 |
| 600 | 0.1821 | 12.56 |
| 800 | 0.1386 | 10.15 |
| 1000 | 0.1287 | 16.88 |

Reported final WER 16.88. Note it trained on the same dataset, so its eval split may overlap ours; treat its numbers as an optimistic target.

## Infra to build (files written, not yet run)

- `colab/01_cache_dataset.py`: materialise train/dev to Drive as flat int16 + json offsets. Loads in seconds after one pass. Replaces the 15-30 min streaming loader.
- `colab/02_eval_dsfsi.py`: evaluates the DSFSI turbo model on the cached dev split (greedy, beam 5, and placeholder-language variants).

## Moved to Kaggle (Colab GPU quota exhausted)
Kaggle free tier: 30 GPU h/week, 2x T4, background runs via "Save & Run All", ~9-12 h sessions.
Automation replaces the Colab MCP: `kaggle kernels push` / `status` / `output`.

- CLI: `uv tool install --with six kaggle` -> Kaggle CLI 2.2.5 (`six` needed, the default install is broken).
- Kaggle user `desireechingwaru`, HF user `NomorePoker`.
- `kaggle/01-cache/`: builds the int16 audio cache. First attempt failed: gated dataset needs auth, and **script kernels cannot reach the Kaggle secrets service** â€” the HF token is embedded in the script instead.
- Cache v2 result: **train 3000 clips / 7.64 h / 29 speakers**, dev 300 clips / 0.61 h / **3 speakers**, 0 skipped, build time 950 s.
- `kernel_sources` with a *script* kernel mounts an empty dir (`/kaggle/input/notebooks/<user>` empty), so the cache is shipped as a private Kaggle Dataset `desireechingwaru/tsn-cache` instead; kernels read `/kaggle/input/tsn-cache`.
- `kaggle kernels output` needs `--file-pattern "\.json$"` to skip the 880 MB audio; full-output pulls exceed 5 min.
- Dev caveat: 3 speakers only (shuffle buffer 100 clusters speakers). Fine for a head-to-head between two models on identical clips, weak for absolute claims. Rebuild with buffer 1000 later.
- Pinned: transformers==4.52.4, peft==0.17.1. Train LR 5e-4, 1000 steps, batch 8 x accum 2.
- `kaggle datasets create` is unusable here: Windows path bug, and 880 MB upload exceeded 10 min. Kernels now build their own cache in-run instead (`build_cache`), writing int16 + json to /kaggle/working and reading it back with memmap.
- Cancelling a stuck kernel: no CLI stop command; `kaggle kernels delete <ref> --yes` works.
- Dev config settled: 300 clips, buffer_size 500 -> **8 speakers**, ~108 s. buffer_size 2000 is pathologically slow (fills from most of the dev shards) and was abandoned.
- fp16 bug fixed: cast `input_features` to `model.dtype` (model is fp16, features are fp32).
- Kaggle sometimes leaves GPU kernels QUEUED for a long time; pushing another GPU kernel can start immediately, so the queue is per-kernel, not per-account.
- GPU quota check: `kaggle quota` (29.84 h left after ~0.16 h used).
- Kaggle gotcha: pushing a kernel that is already QUEUED creates *another* queued session. Two of them trip "Maximum batch GPU session count of 2 reached" and nothing ever starts. Fix: `kaggle kernels delete <ref> --yes`, wait ~2 min, push exactly once.
- LoRA fix: peft `task_type=SEQ_2_SEQ_LM` passes `input_ids` to Whisper and crashes (`TypeError: ... unexpected keyword argument 'input_ids'`). Use `task_type=None` (generic wrapper forwards `input_features`).

## Runs

| Run | Change | WER | CER | Notes |
|---|---|---|---|---|
| 1 | diacritic-stripped norm | 43.4 | 13.9 | 1000 clips, LR 1e-5 |
| 2 | LR 3e-5 | 30.5 | 10.8 | kept |
| 3 | + SpecAugment | 30.5 | 10.6 | no effect, dropped |
| 4 | + beam search (decode only) | **27.7** | **10.2** | best so far, kept |
| 5 | more data (3000 clips, 29 speakers) | | | Kaggle, LoRA turbo, pending |

## Kaggle run A: DSFSI turbo-tsn baseline (no fine-tune)

Dev: 300 clips, 8 speakers, 0.68 h (buffer 500). Eval 8.0 min on T4.

| decoding | WER | CER |
|---|---|---|
| greedy, auto language | **10.55** | **4.50** |
| beam 5, auto language | 12.01 | 5.11 |
| beam 5, forced swahili | 11.93 | 4.97 |

Greedy beats beam search on this model. Best reference to beat: **10.55 / 4.50**.
Not directly comparable to our whisper-small 27.7 (different dev split: 100 clips/6 speakers vs 300/8), but roughly 2.6x better.
Model card claims 16.88; we measure 10.55 on our split, consistent with it having trained on this dataset.

## Correction: turbo LoRA never finished

`03-train2` failed again at step 0 with `RuntimeError: Input type (float) and bias type (c10::Half)`
inside `conv1`, despite the fp32 load. The cache build (3,000 clips / 7.64 h / 29 spk, 13 min) and
`get_peft_model` (13.1 M trainable, 1.59%) both succeeded; the first training step killed it.
No LoRA result exists. Left out of the size sweep; fix separately.

## Run: Whisper size sweep, tiny -> medium (10 Dec 2026)

Goal: replace the estimated ranges on report page 7 with a measured size/quality curve on identical
data and dev clips. Two script kernels, both pushed and running in parallel (2 GPU sessions).

| Kernel | Models | Training recipe |
|---|---|---|
| `tsn-sweep-tiny-base` | tiny, base | 1,000 steps, eff. batch 16, AdamW, 1.0 / 1.5 h caps |
| `tsn-sweep-small-medium` | small, medium | 1,000 steps, eff. batch 16; small AdamW, medium Adafactor 4x4 (T4 memory) |

- Data: in-run ANV cache, 3,000 clips / 7.64 h / 29 speakers, `buffer 100`.
- Dev: 300 clips / 0.68 h / 8 speakers, `buffer 500` â€” exactly the `02-eval2` config, so the
  10.55 / 4.50 turbo-tsn teacher is directly comparable. SHA-256 of the dev transcript list is
  printed in every kernel as a fingerprint; the sweep is invalid if the two disagree.
- Each kernel runs zero-shot first (greedy, auto language and forced `swahili`) on the full dev,
  then fine-tunes. Final eval: greedy + beam 5 on all 300, plus a 1,000-sample bootstrap CI.
- LRs, size-scaled and not tuned: tiny 1e-4, base 5e-5, small 3e-5, medium 2e-5.
- Per-size training time cap stops the model and still saves/pushes it, so a slow medium cannot
  kill the session. Checkpoints go to `NomorePoker/<size>-tsn-sweep`; metrics to
  `sweep_results.json` in the kernel output.
- Quota at push: 12.93 h used, 17.07 h left (refresh 12 Dec).
- Caveat: 300 clips / 8 speakers is enough for paired comparisons across the four sizes, not for
  absolute WER claims.

## Result: Whisper size sweep (completed 10 Dec, 23:47)

Both kernels completed. Dev fingerprints match across kernels (`train 2aa0f746cefd3a89`,
`dev 1be8cd6ef00869d6`), so all four models and the teacher were scored on the same 300 clips / 8 speakers.

| Model | Params | Steps | Train min | Greedy WER | CER | 95% CI | Beam 5 | Zero-shot auto / swahili |
|---|---|---|---|---|---|---|---|---|
| tiny | 37.8 M | 1,000 | 22.8 | 24.44 | 10.47 | 21.2â€“27.4 | 25.09 | 147.5 / 128.6 |
| base | 72.6 M | 1,000 | 48.1 | 22.33 | 10.14 | 19.6â€“25.1 | 23.63 | 127.0 / 124.9 |
| small | 241.7 M | 872 * | 150.0 | 20.03 | 8.12 | 17.5â€“22.3 | 20.68 | 144.9 / 124.3 |
| medium | 763.9 M | 654 * | 360.4 | **17.71** | **6.92** | 15.4â€“20.1 | 19.14 | 140.4 / 119.3 |
| turbo-tsn | 809 M | â€” | â€” | **10.55** | **4.50** | â€” | 12.01 | â€” |

`*` stopped by the time caps (small 2.5 h, medium 6.0 h). Small was still improving at its last eval
(22.2 at step 750); medium improved 24.0 â†’ 19.5 between steps 250 and 500.

- Beam search lost 0.7â€“1.9 WER at every size on 300 clips â€” the earlier small gain was a 100-clip artefact.
- Zero-shot is 119â€“148 WER: stock Whisper has no Setswana; fine-tuning is mandatory.
- The curve is shallow: 38 M â†’ 764 M buys 6.7 WER, and medium is still 7.2 behind the free teacher.
  At 7.6 h the bottleneck is data, not capacity.
- whisper-small improves from 27.7 (1,000 clips / 100-clip dev / 250 steps) to 20.0
  (3,000 clips / 300-clip dev / 872 steps).
- Measured speed is much slower than estimated: small 10.3 s/step, medium 33 s/step. Budget accordingly
  for 64 h.
- All four HF pushes failed: the token is fine-grained **read-only** (`repo.content.read` only). Needs a
  write-scoped token. Checkpoints remain in the Kaggle kernel outputs.
- Quota after the sweep: 23.58 h used, 6.42 h left (refresh 12 Dec).
- Report page 7 updated: projections replaced with these measurements; PDF regenerated 10 Dec.

## Pre-flight for the data ladder (12 Dec 2026) â€” CPU only

Everything below was measured locally from the ANV metadata CSVs
(`dev|train|dev_test/tsn/meta.csv` + `transcripts.csv`, downloaded from the gated repo)
and the NCHLT test parquet. Scripts: `preflight/anv_splits.py`, `preflight/ladder_size.py`,
`preflight/nchlt_check.py`. Outputs: `logs/preflight/*.json`.

**1. Corrected corpus size.** The "215 h / 9.17 s per clip" figure in `conversation-1.md` was wrong:
it extrapolated from the 3,000-clip cache, which is biased toward short scripted clips. Actual `tsn`:

| split | clips | speakers | raw hours | filter-eligible (1.5â€“20 s + rate) |
|---|---|---|---|---|
| train | 84,390 | 413 | 425.80 | 55,673 clips / 146.26 h |
| dev | 4,949 | 24 | 24.95 | 3,316 clips / 7.76 h |
| dev_test | 5,269 | 25 | 25.78 | 3,587 clips / 9.00 h |

The recipe's 1.5â€“20 s filter is what limits training data, not the corpus. 146 h is the real ceiling
for this recipe. Raw p90 durations are 40â€“45 s, so long-form audio is most of the hours and is
currently unused.

**2. Speaker-disjointness: PASS.** Pairwise speaker overlap is **0** for train/dev, train/dev_test and
dev/dev_test. No leakage between training and any held-out ANV split.

**3. The 300-clip anchor is exactly recoverable.** The sweep kernel output contains the manifests
(`ckpt` outputs were pulled with `--file-pattern "\.json$"`). Text fingerprints recomputed locally:
train `2aa0f746cefd3a89` (expected `2aa0f746cefd3a89`), dev `1be8cd6ef00869d6`
(expected `1be8cd6ef00869d6`). Both match, so the 7.64 h rung can be an exact rerun of 20.03.
Note the `desireechingwaru/tsn-cache` Kaggle dataset's `dev.json` is a **different, 3-speaker** dev
and must not be used for the anchor; the sweep's own manifests are the authority.

**4. The stream is speaker-clustered, and rung composition drifts.** The sweep's dev has 8 speakers
and the 3,000-clip train cache has 29 (log: 6â†’11â†’14â†’19â†’24â†’29 per 500 clips). Replaying the order
offline gives the composition of each rung, which is a confound to report rather than hide:

| rung | clips | speakers | scripted share |
|---|---|---|---|
| 7.6 h (3,000) | 3,000 | 29 (measured) | ~96% |
| 20 h | ~7,000 | ~70â€“90 | ~86% |
| 40 h | ~13,000 | ~150â€“195 | ~59% |

So higher rungs add speakers and unscripted audio at the same time as hours. If WER improves anyway,
the conclusion is safe; if it is flat, the confound is the first explanation to check.

**5. NCHLT test is the official suite: PASS.** `danielshaps/nchlt_speech_tsn` test = 2,889 clips,
**8 speakers (IDs 500â€“507, 4F/4M)**, 2.76 h, max 14.64 s, CC BY 3.0, zero empty transcripts.
Train = 55,515 clips from **202 speakers (IDs 001â€“202)**; train âˆ© test = **0 speakers**, and
202 + 8 = 210, the corpus's documented speaker count. That is the held-out-set design of the NCHLT
corpus, and the parquet is the original 2014 release (Barnard et al.). Verified with DuckDB over
HTTP (`preflight/nchlt_train_speakers.py`), no full download needed. `train` is not used this phase.

**6. Quota.** 0.00 h used, **30.00 h available**, refresh 2026-12-19.

## Ladder + teacher audit: kernels pushed (12 Dec 2026)

| Kernel | What | Est. GPU h |
|---|---|---|
| `desireechingwaru/tsn-teacher-audit` | frozen turbo-tsn on NCHLT test + anchor, no training | ~1 |
| `desireechingwaru/tsn-ladder-7-20` | small @ 7.64 h then 20 h, 1,000 steps each | ~7 |
| `desireechingwaru/tsn-ladder-40` | small @ 40 h + base @ 40 h, 1,000 steps | ~5.5 |

Design: one deterministic stream (seed 42, buffer 100), rungs are strict prefixes, 1,000 steps Ã—
effective batch 16 for every rung, greedy decode, anchor (300 clips) + NCHLT test (2,889) for every
model. Both the dataset revision and the NCHLT revision are pinned:
ANV `9e95988ca3349524dfdf6c16a5b94a085001f591`, NCHLT `3d186f09f2e7c3fc433ab5deb2e9e20412830074`.
The 3,000-clip prefix is gated on the train fingerprint and the anchor on the dev fingerprint, so a
drifted dataset aborts the kernel instead of producing an incomparable number.
Per-utterance hypotheses are written to `utt_*.json` for speaker-clustered bootstrap and error analysis.

Generator: `kaggle/_gen_ladder.py`. Watcher: `logs/watch_ladder.ps1` â†’ `logs/ladder_summary.txt`.



