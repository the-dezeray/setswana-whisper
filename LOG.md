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
- `kaggle/01-cache/`: builds the int16 audio cache. First attempt failed: gated dataset needs auth, and **script kernels cannot reach the Kaggle secrets service** — the HF token is embedded in the script instead.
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
- Dev: 300 clips / 0.68 h / 8 speakers, `buffer 500` — exactly the `02-eval2` config, so the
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
| tiny | 37.8 M | 1,000 | 22.8 | 24.44 | 10.47 | 21.2–27.4 | 25.09 | 147.5 / 128.6 |
| base | 72.6 M | 1,000 | 48.1 | 22.33 | 10.14 | 19.6–25.1 | 23.63 | 127.0 / 124.9 |
| small | 241.7 M | 872 * | 150.0 | 20.03 | 8.12 | 17.5–22.3 | 20.68 | 144.9 / 124.3 |
| medium | 763.9 M | 654 * | 360.4 | **17.71** | **6.92** | 15.4–20.1 | 19.14 | 140.4 / 119.3 |
| turbo-tsn | 809 M | — | — | **10.55** | **4.50** | — | 12.01 | — |

`*` stopped by the time caps (small 2.5 h, medium 6.0 h). Small was still improving at its last eval
(22.2 at step 750); medium improved 24.0 → 19.5 between steps 250 and 500.

- Beam search lost 0.7–1.9 WER at every size on 300 clips — the earlier small gain was a 100-clip artefact.
- Zero-shot is 119–148 WER: stock Whisper has no Setswana; fine-tuning is mandatory.
- The curve is shallow: 38 M → 764 M buys 6.7 WER, and medium is still 7.2 behind the free teacher.
  At 7.6 h the bottleneck is data, not capacity.
- whisper-small improves from 27.7 (1,000 clips / 100-clip dev / 250 steps) to 20.0
  (3,000 clips / 300-clip dev / 872 steps).
- Measured speed is much slower than estimated: small 10.3 s/step, medium 33 s/step. Budget accordingly
  for 64 h.
- All four HF pushes failed: the token is fine-grained **read-only** (`repo.content.read` only). Needs a
  write-scoped token. Checkpoints remain in the Kaggle kernel outputs.
- Quota after the sweep: 23.58 h used, 6.42 h left (refresh 12 Dec).
- Report page 7 updated: projections replaced with these measurements; PDF regenerated 10 Dec.

## Pre-flight for the data ladder (12 Dec 2026) — CPU only

Everything below was measured locally from the ANV metadata CSVs
(`dev|train|dev_test/tsn/meta.csv` + `transcripts.csv`, downloaded from the gated repo)
and the NCHLT test parquet. Scripts: `preflight/anv_splits.py`, `preflight/ladder_size.py`,
`preflight/nchlt_check.py`. Outputs: `logs/preflight/*.json`.

**1. Corrected corpus size.** The "215 h / 9.17 s per clip" figure in `conversation-1.md` was wrong:
it extrapolated from the 3,000-clip cache, which is biased toward short scripted clips. Actual `tsn`:

| split | clips | speakers | raw hours | filter-eligible (1.5–20 s + rate) |
|---|---|---|---|---|
| train | 84,390 | 413 | 425.80 | 55,673 clips / 146.26 h |
| dev | 4,949 | 24 | 24.95 | 3,316 clips / 7.76 h |
| dev_test | 5,269 | 25 | 25.78 | 3,587 clips / 9.00 h |

The recipe's 1.5–20 s filter is what limits training data, not the corpus. 146 h is the real ceiling
for this recipe. Raw p90 durations are 40–45 s, so long-form audio is most of the hours and is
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
and the 3,000-clip train cache has 29 (log: 6→11→14→19→24→29 per 500 clips). Replaying the order
offline gives the composition of each rung, which is a confound to report rather than hide:

| rung | clips | speakers | scripted share |
|---|---|---|---|
| 7.6 h (3,000) | 3,000 | 29 (measured) | ~96% |
| 20 h | ~7,000 | ~70–90 | ~86% |
| 40 h | ~13,000 | ~150–195 | ~59% |

So higher rungs add speakers and unscripted audio at the same time as hours. If WER improves anyway,
the conclusion is safe; if it is flat, the confound is the first explanation to check.

**5. NCHLT test is the official suite: PASS.** `danielshaps/nchlt_speech_tsn` test = 2,889 clips,
**8 speakers (IDs 500–507, 4F/4M)**, 2.76 h, max 14.64 s, CC BY 3.0, zero empty transcripts.
Train = 55,515 clips from **202 speakers (IDs 001–202)**; train ∩ test = **0 speakers**, and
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

Design: one deterministic stream (seed 42, buffer 100), rungs are strict prefixes, 1,000 steps ×
effective batch 16 for every rung, greedy decode, anchor (300 clips) + NCHLT test (2,889) for every
model. Both the dataset revision and the NCHLT revision are pinned:
ANV `9e95988ca3349524dfdf6c16a5b94a085001f591`, NCHLT `3d186f09f2e7c3fc433ab5deb2e9e20412830074`.
The 3,000-clip prefix is gated on the train fingerprint and the anchor on the dev fingerprint, so a
drifted dataset aborts the kernel instead of producing an incomparable number.
Per-utterance hypotheses are written to `utt_*.json` for speaker-clustered bootstrap and error analysis.

Generator: `kaggle/_gen_ladder.py`. Watcher: `logs/watch_ladder.ps1` → `logs/ladder_summary.txt`.



## Failure: JSON literal in Python source (13 Dec 2026, 00:49)

The ladder kernel finally started after **2 h 13 min** in the free-GPU queue and died **1.5 s** later:

```
File "/kaggle/src/script.py", line 30, in <module>
    "first": true
NameError: name 'true' is not defined. Did you mean: 'True'?
```

- **Cause:** `kaggle/_gen_ladder.py` embedded the run config with `json.dumps`, which emits JSON
  `true`. The target is Python source, so the literal must be `True`. `true` is a legal Python
  identifier, so `py_compile` passed and nothing failed until the interpreter executed the line.
- **Cost:** 0.00 GPU hours (it died before touching CUDA), but a lost queue position of ~2 h.
- **Fix:** generate with `pprint.pformat` (Python literals) and add an AST gate that parses every
  generated kernel and rejects `true`/`false`/`null` Name nodes before push. Fail locally, not after
  a two-hour queue.
- **Re-pushed** as version 2 at 00:51.

Also observed: deleting the teacher kernel at 00:36 did **not** unblock the queue; the ladder
started on its own 13 min later. The 2-session cap was never the problem — it was a plain platform
queue. Do not delete kernels to "unblock" again.

The quota check after the failure read 0.00 h used, which confirms a 1.5 s crash is not billed.

## Failure: NCHLT audio decoded through librosa, every clip silently skipped (13 Dec 2026, 01:00)

The first real run of the teacher and ladder kernels produced this:

```
anchor: 300 clips, 0.68 h, 8 speakers, fp 1be8cd6ef00869d6     <- PASS
nchlt test: 0 clips, 0.00 h, 0 speakers (5s)
ValueError: cannot mmap an empty file
```

- **What worked:** the ANV anchor rebuilt exactly and matched its fingerprint on Kaggle. That gate is
  now confirmed against real infrastructure, not just locally.
- **Cause:** `datasets` decodes the `Audio` feature with **librosa** when `decode=True` (the default).
  librosa is not installed (the `datasets[audio]` extra did not pull it), so every `ex["audio"]`
  raised `ImportError`. The build loop's broad `except Exception: continue` swallowed all 2,889
  failures, wrote a zero-byte `.i16` file, and the memmap then crashed.
- **Fix:** cast the NCHLT column with `Audio(decode=False)` and decode the raw bytes with soundfile,
  which the loader already supports. The loader also accepts an already-decoded `array` now, so
  either path works.
- **Guard:** a build that yields zero clips now raises with the failure count instead of continuing.
  This class of silent-skip bug cannot reach the memmap again.
- **Verified offline** against the real parquet before re-pushing: 2,889 rows, 50/50 clips decoded,
  sample counts exact to 0.000% of the stated duration, no librosa required
  (`preflight/test_load_16k.py`).
- **Cost:** about 8 minutes per kernel, roughly 0.27 GPU hours.

Unrelated but worth recording: the local disk hit zero free space during the offline test, which
surfaced as a `MemoryError` in the watcher and an `OSError: No space left on device` in datasets.
Cleaning 3 GB of NCHLT parquet and stale kernel downloads fixed it. Local disk pressure looks like
memory pressure and is worth checking first next time.

## Result: teacher audit on external data (13 Dec 2026, 01:36)

Frozen `dsfsi-anv/whisper-large-v3-turbo-anv-tsn`, no training, greedy decode, 0.39 h wall.
Anchor fingerprint `1be8cd6ef00869d6` matched on Kaggle, so this is the same 300 clips as every
earlier number.

| test | clips | decode | WER | CER | 95% CI |
|---|---|---|---|---|---|
| ANV anchor (in-domain) | 300 | greedy, auto | **10.55** | 4.50 | 5.35–15.96 |
| ANV anchor | 300 | greedy, forced swahili | 10.72 | 4.67 | 5.35–16.28 |
| NCHLT test (external) | 2,889 | greedy, auto | **24.30** | 11.27 | 20.55–29.11 |

- The anchor number reproduces **10.55 / 4.50 exactly**, two days and one rewrite later. Same audio,
  same decode, same result: the harness is stable.
- The teacher loses **13.75 WER** out of domain. Its in-domain skill is substantially ANV-specific.
- NCHLT by speaker spreads 17.15–35.91 WER, so the 8-speaker mean hides roughly a 2x range:

| speaker | clips | WER | CER |
|---|---|---|---|
| 500 | 302 | 33.59 | 16.04 |
| 501 | 337 | 17.15 | 4.87 |
| 502 | 326 | 18.43 | 6.03 |
| 503 | 375 | 23.65 | 10.91 |
| 504 | 355 | 23.69 | 9.78 |
| 505 | 387 | 35.91 | 25.10 |
| 506 | 405 | 21.40 | 10.11 |
| 507 | 402 | 21.10 | 6.87 |

- **KD implication:** the decision rule compares student and teacher on the *same* test. On NCHLT the
  teacher sits at 24.30, not 10.55, so the headroom is much smaller than the in-domain gap implies.
  If a 40 h student lands below 24.30 on NCHLT, that is a "no KD" signal. If it lands 3+ above, the
  CE vs CE+KD ablation is justified, but the teacher's OOD weakness predicts only a partial transfer.
- Cost: 0.39 GPU h. Quota after: 0.72 h used.

Analysis: `report/ladder_analysis.py` → `logs/ladder_tables.md` (per-speaker table included).

## Result: data ladder 7.64 h -> 20 h (13 Dec 2026, 01:10-07:30)

Both rungs: whisper-small, 1,000 steps, effective batch 16, LR 3e-5, greedy decode. Same anchor and
the same 2,889 NCHLT clips for both. Total wall 6.33 h. NCHLT decoded 2,889/2,889 with 0 failures.

| rung | clips | hours | speakers | scripted | epochs | anchor WER | CER | NCHLT WER | CER |
|---|---|---|---|---|---|---|---|---|---|
| 7.64 h | 3,000 | 7.64 | 29 | 79.0% | 5.33 | **18.86** | 7.33 | 32.74 | 11.35 |
| 20 h | 7,715 | 20.00 | 76 | 76.3% | 2.07 | **14.79** | 7.86 | 33.35 | 15.53 |

Paired bootstrap on identical clips (2,000 resamples; NCHLT clustered by speaker):

| comparison | test | delta WER (7.64 h - 20 h) | 95% CI | reading |
|---|---|---|---|---|
| 7.64 vs 20 h | ANV anchor | **+4.07** | +2.46 to +5.61 | clear in-domain gain |
| 7.64 vs 20 h | NCHLT | -0.61 | -4.27 to +2.80 | **no out-of-domain gain** |

### What this says

1. **In-domain, data is still the lever.** 2.6x the hours buys 4.07 WER, and the paired interval
   excludes zero. The curve has not flattened at 20 h.
2. **Out-of-domain, data is not the lever.** NCHLT is flat at ~33 WER. Adding ANV speakers changes
   nothing there, so the OOD gap is a domain gap, not a volume gap.
3. **The student is ~9 WER behind the teacher on NCHLT** (33.35 vs 24.30). By the decision rule that
   is a "distill" signal, but the teacher itself loses 13.75 WER out of domain, so its logits carry
   ANV-specific behaviour. A CE vs CE+KD ablation is justified; a large OOD gain is not expected.
4. **NCHLT CER got worse while WER stayed flat** (11.35 -> 15.53). The 20 h model is making different,
   more numerous small errors on this corpus rather than fewer word-level ones. Worth a look in the
   error analysis; it also argues against reading the flat WER as "no change at all".
5. **The rung-1 number improves on the sweep.** Same 3,000 clips and same fingerprint, but a full
   1,000 steps instead of the sweep's capped 872: 18.86 vs 20.03. The wall-clock cap cost ~1.2 WER.

Composition drift was milder than predicted from corpus order: 79.0% scripted at 7.64 h vs 76.3% at
20 h, not the 96% -> 86% I estimated offline. The CSV order is not the stream order; only the
kernel-measured numbers count.

## Result: ladder 40 h + capacity probe (14 Dec 2026, ~03:20)

Both rungs completed 1,000 steps. Same anchor and the same NCHLT test clips as every earlier model.

| rung | model | clips | hours | speakers | scripted | epochs | anchor WER | CER | NCHLT WER | CER |
|---|---|---|---|---|---|---|---|---|---|---|
| 7.64 h | small | 3,000 | 7.64 | 29 | 79.0% | 5.33 | 18.86 | 7.33 | 32.74 | 11.35 |
| 20 h | small | 7,715 | 20.00 | 76 | 76.3% | 2.07 | **14.79** | 7.86 | 33.35 | 15.53 |
| 40 h | small | 15,434 | 40.00 | 149 | 77.5% | 1.04 | 14.94 | 9.86 | **30.16** | 14.90 |
| 40 h | base | 15,434 | 40.00 | 149 | 77.5% | 1.04 | 18.11 | 9.73 | 56.16 | 34.36 |

Train time: small 175.5 min, base 49.4 min for 1,000 steps. Kernel wall ~5.3 h including both builds.

Paired bootstrap (2,000 resamples; NCHLT clustered by speaker):

| comparison | test | delta WER (A - B) | 95% CI | reading |
|---|---|---|---|---|
| 7.64 vs 20 h | anchor | +4.07 | +2.55 to +5.61 | clear |
| 7.64 vs 20 h | NCHLT | -0.61 | -4.21 to +2.67 | not distinguishable |
| 20 vs 40 h | anchor | -0.15 | -4.29 to +2.71 | not distinguishable |
| 20 vs 40 h | NCHLT | **+3.19** | +0.40 to +5.13 | **clear** |
| 7.64 vs 40 h | anchor | +3.93 | -0.71 to +7.30 | not distinguishable |
| 7.64 vs 40 h | NCHLT | +2.58 | -2.11 to +6.86 | not distinguishable |
| 40 h small vs base | anchor | **-3.18** | -10.94 to +3.18 | not distinguishable |
| 40 h small vs base | NCHLT | **-26.00** | -34.83 to -16.26 | **clear** |

### What this says

1. **The in-domain curve knees at 20 h.** 14.79 -> 14.94 is flat. Caveat: 40 h at 1,000 steps is
   only 1.04 epochs, so flatness here is partly under-training, not saturation. The 40 h model's
   anchor CER is worse too (9.86 vs 7.86), which fits under-training.
2. **The out-of-domain curve moves later than the in-domain one.** 7.64 -> 20 h does nothing on
   NCHLT, but 20 -> 40 h is **-3.19 WER, CI excludes zero**. More diverse ANV speakers do help
   externally, just with a threshold. This partially reverses the earlier "domain gap, not volume
   gap" reading: volume helps OOD, but only past ~20 h.
3. **Capacity is an out-of-domain problem, not an in-domain one.** Base at 40 h is only 3.18 WER
   behind small in-domain (CI crosses zero) but **26 WER behind on NCHLT** (56.16 vs 30.16, CER
   34.36). A small model can fit ANV; it cannot generalise from it. This is the strongest argument
   for shipping small rather than a smaller/faster model.
4. **The teacher is still 5.9 WER ahead on NCHLT** (24.30 vs 30.16). The gap narrowed from ~9 at
   20 h to ~5.9 at 40 h without any distillation, so the KD headroom keeps shrinking with data.

### Release implication

The best ANV-only student is small at 40 h: 14.94 in-domain, 30.16 external. Two levers remain:
more steps at 40 h (fix the 1.04-epoch under-training) and NCHLT **train** (55,515 clips / 202
speakers), which is legitimate to train on as long as scoring stays on the official NCHLT test split.

## Result: base capacity probe at 2 and 4 epochs (14 Dec 2026, ~18:00)

`tsn-base-epochs` completed. Same anchor (`1be8cd6ef00869d6`) and the same 2,889 NCHLT test clips;
whisper-base on the 40 h rung, linear schedule, LR 5e-5, effective batch 16, greedy decode.

| rung | model | steps | epochs | train min | anchor WER | CER | NCHLT WER | CER |
|---|---|---|---|---|---|---|---|---|
| 40 h base | whisper-base | 1,000 | 1.04 | 49.4 | 18.11 | 9.73 | 56.16 | 34.36 |
| 40 h base 2 ep | whisper-base | 2,000 | 2.07 | 101.1 | 13.43 | 7.12 | 47.34 | 28.37 |
| 40 h base 4 ep | whisper-base | 4,000 | 4.15 | 202.0 | **12.62** | **5.87** | **34.25** | **16.51** |
| 40 h | whisper-small | 1,000 | 1.04 | 175.5 | 14.94 | 9.86 | **30.16** | 14.90 |

Kernel wall 6.31 h including the ANV/NCHLT builds. Anchor fingerprint matches every earlier run
(`1be8cd6ef00869d6`), and per-utterance hypotheses are in `logs/ladder/base-epochs/`.

Paired bootstrap (2,000 resamples; NCHLT clustered by speaker):

| comparison | test | delta WER (A - B) | 95% CI | reading |
|---|---|---|---|---|
| base 1,000 vs 2,000 steps | anchor | +4.68 | +0.91 to +11.30 | **clear** |
| base 1,000 vs 2,000 steps | NCHLT | +8.81 | +0.45 to +17.46 | **clear** |
| base 1,000 vs 4,000 steps | anchor | +5.49 | +1.70 to +12.13 | **clear** |
| base 1,000 vs 4,000 steps | NCHLT | +21.90 | +15.77 to +27.93 | **clear** |
| base 2,000 vs 4,000 steps | anchor | +0.81 | -0.04 to +1.64 | not distinguishable |
| base 2,000 vs 4,000 steps | NCHLT | +13.09 | +4.60 to +20.83 | **clear** |
| small 40 h vs base 4 ep | anchor | +2.32 | -0.84 to +6.86 | not distinguishable |
| small 40 h vs base 4 ep | NCHLT | -4.10 | -10.99 to +2.50 | not distinguishable |

### What this says

1. **The 1,000-step base probe was under-trained, not capacity-limited.** At 1,000 steps base got
   only 1.04 epochs. Doubling to 2,000 steps buys 4.68 WER on the anchor and 8.81 on NCHLT (both CIs
   exclude zero); 4,000 steps reaches 12.62 / 34.25. The 2,000 → 4,000 step NCHLT gain is still
   clear (+13.09), while the anchor has plateaued (+0.81, CI crosses zero).
2. **At comparable wall-clock the base-vs-small capacity gap mostly disappears.** Base 4,000 steps
   costs 202 min of training vs small's 175.5 min for 1,000 steps. Base is then **2.32 WER better
   on the anchor** (12.62 vs 14.94) and only **4.10 WER worse on NCHLT** (34.25 vs 30.16); neither
   paired difference is distinguishable under the speaker-clustered bootstrap. The earlier "26 WER
   behind on NCHLT" reading was a step-budget confound.
3. **Small keeps the best external point estimate; base now leads in-domain.** Best ANV-only numbers:
   base 40 h @ 4 epochs = **12.62** anchor, small 40 h @ 1,000 steps = **30.16** NCHLT.
4. **Teacher lead on NCHLT is now ~10 WER for base** (24.30 vs 34.25), down from ~32 at 1,000 steps.
   The KD signal is shrinking with training budget, as it did with data.

Next: `tsn-medium-20` (medium on the 20 h rung, 900 steps) was still running when this entry was
written; its result will be appended when collected.

## Result: medium at 20 h (15 Dec 2026, ~13:50)

`tsn-medium-20`: whisper-medium (764 M), ANV 20 h rung, 900 steps, LR 2e-5, Adafactor 4x4,
effective batch 16, linear schedule, greedy. 473 min of training (7.9 h), 1.87 epochs.

| run | model | params | data | steps | epochs | train min | anchor WER | CER | NCHLT WER | CER |
|---|---|---|---|---|---|---|---|---|---|---|
| 20 h | small | 242 M | 20 h | 1,000 | 2.07 | 167 | 14.79 | 7.86 | 33.35 | 15.53 |
| 20 h | medium | 764 M | 20 h | 900 | 1.87 | 473 | **14.43** | 7.13 | **32.91** | 16.76 |

Paired (same clips, same order, 2,000 resamples; NCHLT clustered by speaker):

| comparison | anchor | NCHLT |
|---|---|---|
| small 20 h vs medium 20 h | +0.36 (-2.60 to +2.64) ns | +0.44 (-3.01 to +4.45) ns |
| small 40 h vs medium 20 h | +0.50 (-3.67 to +5.52) ns | -2.75 (-6.93 to +2.23) ns |

### What this says

- **Capacity is not the lever at 20 h.** Doubling parameters buys 0.36 WER in-domain and 0.44
  externally, both indistinguishable from zero, for 2.8x the training time (473 vs 167 min).
- **Medium does not beat small on the 40 h rung either** (NCHLT -2.75, CI crosses zero), so the
  extra parameters do not buy the one thing that mattered, the external score.
- **The model-size ranking at 7.64 h was a compute artefact.** In the sweep medium looked 2.3 WER
  better than small, but small was capped at 872 steps and medium at 654; with epochs matched at
  20 h the gap vanishes.
- Together with the base epoch probe, the picture is: what buys WER here is **epochs and data
  diversity**, not parameters. small stays the right release base; medium costs 2.8x for noise.

Quota after this run: 27.25 h used, 2.75 h left, reset 19 Dec.
