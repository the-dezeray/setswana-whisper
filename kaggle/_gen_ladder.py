# Local generator for the Setswana data-ladder + teacher-audit Kaggle kernels.
# Writes:
#   kaggle/08-ladder-7-20   rungs 7.64 h and 20 h
#   kaggle/09-ladder-40     rung 40 h + whisper-base probe at 40 h
#   kaggle/10-teacher-audit frozen turbo-tsn teacher on NCHLT test + the 300-clip anchor
# Usage: python kaggle/_gen_ladder.py
import json
import os
import pprint
import py_compile

HERE = os.path.dirname(os.path.abspath(__file__))

TPL = r'''
# Kaggle __TITLE__
# Setswana Whisper data ladder: fixed optimizer steps, nested ANV subsets.
#
# Every rung trains on a PREFIX of one deterministic stream (seed 42, shuffle buffer
# 100), so rung k's data is a strict subset of rung k+1's. The 3,000-clip prefix is
# gated on the sweep's fingerprint 2aa0f746cefd3a89, which makes the 7.64 h rung an
# exact rerun of the recipe that produced 20.03 WER.
#
# Eval sets (both cheap to build, both external to training):
#   anchor  300 clips / buffer 500, fingerprint 1be8cd6ef00869d6 -- teacher-comparable
#   nchlt   full official test split, 2,889 clips, 8 speakers, CC BY 3.0
#
# Fixed compute: 1,000 steps x effective batch 16 for every rung, greedy decode.

import os, sys, json, time, io, re, unicodedata, subprocess, hashlib, random, gc, shutil
import numpy as np
from math import gcd

RUNGS = __RUNGS__
EVAL_NCHLT = __EVAL_NCHLT__
DATASET_TAG = "__TAG__"

DATASET = "dsfsi-anv/za-african-next-voices"
DATASET_REV = "9e95988ca3349524dfdf6c16a5b94a085001f591"
LANG = "tsn"
PLACEHOLDER_LANG = "swahili"
WORK = "/kaggle/working"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
NCHLT = "danielshaps/nchlt_speech_tsn"
NCHLT_REV = "3d186f09f2e7c3fc433ab5deb2e9e20412830074"
N_DEV = 300
DEV_BUFFER = 500
DEV_FP = "1be8cd6ef00869d6"
TRAIN_BUFFER = 100
N_FIRST = 3000
FIRST_FP = "2aa0f746cefd3a89"
MAX_STEPS = __STEPS__
SCHEDULE = "__SCHEDULE__"
EVAL_EVERY = 250
EVAL_CLIPS = 100

os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "datasets[audio]==3.6.0", "transformers==4.52.4",
                "jiwer", "soundfile", "scipy", "accelerate"], check=False)

import soundfile as sf
import torch
import jiwer
from datasets import load_dataset, Audio
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments,
                          WhisperTokenizer, TrainerCallback)
from scipy.signal import resample_poly

CHECK_TOK = WhisperTokenizer.from_pretrained("openai/whisper-small",
                                             language=PLACEHOLDER_LANG, task="transcribe")


def norm(t):
    t = unicodedata.normalize("NFD", str(t))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"[^\w\s'-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def keep(duration, transcript):
    if not transcript or not str(transcript).strip():
        return False
    if not (1.5 <= duration <= 20):
        return False
    return 4 <= len(norm(transcript)) / duration <= 30


def load_16k(audio):
    # load_dataset decodes Audio by default, so the common case is an "array";
    # ANV is cast to decode=False and arrives as raw "bytes".
    if audio.get("array") is not None:
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate") or 16000)
    elif audio.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(audio["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g)
    return wav.astype(np.float32)


def i16(wav):
    return np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)


def sha_texts(clips):
    return hashlib.sha256("\n".join(c["text"] for c in clips).encode("utf-8")).hexdigest()[:16]


def build_anv_split(split, n, buf, label):
    """Stream an ANV split in the exact order used by the size sweep."""
    i16p = os.path.join(WORK, f"{label}.i16")
    ds = load_dataset(DATASET, LANG, split=split, streaming=True, revision=DATASET_REV)
    ds = ds.filter(keep, input_columns=["duration", "transcript"])
    ds = ds.shuffle(seed=42, buffer_size=buf)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, speakers, off, t0 = [], set(), 0, time.time()
    with open(i16p, "wb") as f:
        for ex in ds:
            text = norm(ex["transcript"])
            if not text or len(CHECK_TOK(text).input_ids) > 440:
                continue
            try:
                a = i16(load_16k(ex["audio"]))
            except Exception:
                continue
            f.write(a.tobytes())
            clips.append({"offset": off, "length": int(len(a)), "text": text,
                          "speaker": ex.get("recorder_uuid"), "type": ex.get("type")})
            off += len(a)
            speakers.add(ex.get("recorder_uuid"))
            if len(clips) >= n:
                break
    hours = off / 16000 / 3600
    fp = sha_texts(clips)
    print(f"{label}: {len(clips)} clips, {hours:.2f} h, {len(speakers)} speakers, "
          f"fingerprint {fp} ({time.time()-t0:.0f}s)", flush=True)
    return {"clips": clips, "i16": i16p, "hours": hours, "speakers": len(speakers),
            "fingerprint": fp,
            "scripted_pct": round(100 * sum(c["type"] == "scripted" for c in clips) / len(clips), 1)}


def build_train_ladder(max_hours):
    """One pass to the largest rung; records the prefix boundary for each rung hour."""
    i16p = os.path.join(WORK, "train_ladder.i16")
    targets = sorted({r["hours"] for r in RUNGS if r["hours"] and not r.get("first")})
    ds = load_dataset(DATASET, LANG, split="train", streaming=True, revision=DATASET_REV)
    ds = ds.filter(keep, input_columns=["duration", "transcript"])
    ds = ds.shuffle(seed=42, buffer_size=TRAIN_BUFFER)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, speakers, off, t0 = [], set(), 0, time.time()
    marks = {}
    with open(i16p, "wb") as f:
        for ex in ds:
            text = norm(ex["transcript"])
            if not text or len(CHECK_TOK(text).input_ids) > 440:
                continue
            try:
                a = i16(load_16k(ex["audio"]))
            except Exception:
                continue
            f.write(a.tobytes())
            clips.append({"offset": off, "length": int(len(a)), "text": text,
                          "speaker": ex.get("recorder_uuid"), "type": ex.get("type")})
            off += len(a)
            speakers.add(ex.get("recorder_uuid"))
            hours = off / 16000 / 3600
            if len(clips) == N_FIRST:
                fp = sha_texts(clips)
                print(f"  first {N_FIRST} clips: {hours:.2f} h, {len(speakers)} speakers, "
                      f"fingerprint {fp}", flush=True)
                if fp != FIRST_FP:
                    raise SystemExit(f"FINGERPRINT MISMATCH: {fp} != {FIRST_FP}")
                marks["first_fp"] = fp
                marks["first_hours"] = round(hours, 2)
            if len(clips) % 2000 == 0:
                print(f"  train: {len(clips)} clips, {hours:.1f} h, {len(speakers)} speakers, "
                      f"{time.time()-t0:.0f}s", flush=True)
            for t in targets:
                if hours >= t and t not in marks:
                    marks[t] = len(clips)
                    print(f"  reached {hours:.2f} h at {len(clips)} clips "
                          f"({len(speakers)} speakers)", flush=True)
            if all(t in marks for t in targets) and hours >= max(targets):
                break
    # make sure every requested rung has a boundary
    for t in targets:
        if t not in marks:
            raise SystemExit(f"never reached {t} h, stopped at {off/16000/3600:.2f} h")
    return {"clips": clips, "i16": i16p, "marks": marks,
            "total_hours": off / 16000 / 3600, "speakers": len(speakers)}


def build_nchlt():
    i16p = os.path.join(WORK, "nchlt_test.i16")
    ds = load_dataset(NCHLT, split="test", revision=NCHLT_REV)
    # datasets decodes Audio through librosa, which is not always installed; keep raw
    # bytes and let soundfile handle the decode so this cannot fail silently.
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, off, t0 = [], 0, time.time()
    fails = 0
    with open(i16p, "wb") as f:
        for ex in ds:
            try:
                a = i16(load_16k(ex["audio"]))
            except Exception:
                fails += 1
                continue
            text = norm(ex["text"])
            if not text:
                continue
            f.write(a.tobytes())
            clips.append({"offset": off, "length": int(len(a)), "text": text,
                          "speaker": str(ex.get("speaker_id")), "type": "nchlt"})
            off += len(a)
    if not clips:
        raise SystemExit(f"nchlt build produced 0 clips ({fails} decode failures)")
    print(f"nchlt test: {len(clips)} clips, {off/16000/3600:.2f} h, "
          f"{len({c['speaker'] for c in clips})} speakers, {fails} failed "
          f"({time.time()-t0:.0f}s)", flush=True)
    return {"clips": clips, "i16": i16p, "hours": off / 16000 / 3600}


def load_split(meta, i16p=None):
    raw = np.memmap(i16p or meta["i16"], dtype=np.int16, mode="r")
    return [{"array": raw[c["offset"]:c["offset"] + c["length"]], "text": c["text"],
             "speaker": c["speaker"]} for c in meta["clips"]]


def as_float(a):
    return np.asarray(a, dtype=np.float32) / 32768.0


def bootstrap_ci(refs, hyps, groups=None, n=1000, seed=0):
    rng = random.Random(seed)
    N = len(refs)
    vals = []
    if groups is None:
        for _ in range(n):
            idx = [rng.randrange(N) for _ in range(N)]
            try:
                vals.append(jiwer.wer([refs[i] for i in idx], [hyps[i] for i in idx]))
            except Exception:
                pass
    else:
        uniq = sorted(set(groups))
        buckets = {g: [i for i in range(N) if groups[i] == g] for g in uniq}
        for _ in range(n):
            pick = [rng.choice(uniq) for _ in uniq]
            idx = [i for g in pick for i in buckets[g]]
            try:
                vals.append(jiwer.wer([refs[i] for i in idx], [hyps[i] for i in idx]))
            except Exception:
                pass
    if not vals:
        return None
    vals.sort()
    return [round(100 * vals[int(0.025 * len(vals))], 2),
            round(100 * vals[int(0.975 * len(vals))], 2)]


@torch.no_grad()
def generate_eval(model, items, fe, tok, beams=1, language=None, bs=8, show=0, tag=""):
    model.eval()
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = language
    hyps, refs = [], []
    t0 = time.time()
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        enc = fe([as_float(b["array"]) for b in batch], sampling_rate=16000,
                 return_tensors="pt", return_attention_mask=True)
        f = enc.input_features.to(model.device, dtype=model.dtype)
        attn = enc.get("attention_mask")
        attn = (torch.ones(f.shape[:2], dtype=torch.long, device=model.device)
                if attn is None else attn.to(model.device))
        kw = dict(max_new_tokens=200, attention_mask=attn)
        if beams > 1:
            kw.update(num_beams=beams, no_repeat_ngram_size=3)
        ids = model.generate(f, **kw)
        hyps += [norm(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
        refs += [b["text"] for b in batch]
    wer = 100 * jiwer.wer(refs, hyps)
    cer = 100 * jiwer.cer(refs, hyps)
    groups = [b.get("speaker") for b in items]
    ci = bootstrap_ci(refs, hyps, groups if len(set(groups)) > 1 else None)
    print(f"{tag}: WER {wer:.2f} CER {cer:.2f} CI {ci} ({len(refs)} clips, "
          f"{time.time()-t0:.0f}s, beams={beams}, lang={language})", flush=True)
    for r, h in list(zip(refs, hyps))[:show]:
        print("REF:", r, flush=True)
        print("HYP:", h, flush=True)
    return {"wer": round(wer, 2), "cer": round(cer, 2), "ci95": ci,
            "n": len(refs), "beams": beams, "language": language,
            "utt": [{"ref": r, "hyp": h, "speaker": g}
                    for r, h, g in zip(refs, hyps, groups)]}


class TimeLimit(TrainerCallback):
    def __init__(self, hours):
        self.seconds = hours * 3600
        self.t0 = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.t0 is not None and time.time() - self.t0 > self.seconds:
            print(f"TIME LIMIT {self.seconds/3600:.1f}h hit at step {state.global_step}",
                  flush=True)
            control.should_training_stop = True


def fine_tune(run, processor, train_items, eval_items, tag):
    fe, tok = processor.feature_extractor, processor.tokenizer
    steps = int(run.get("steps", MAX_STEPS))
    sched = run.get("schedule", SCHEDULE)
    print(f"=== {tag}: {run['model_id']} lr={run['lr']} batch={run['batch']}x{run['accum']} "
          f"optim={run['optim']} steps={steps} sched={sched} train_n={len(train_items)} ===",
          flush=True)

    model = WhisperForConditionalGeneration.from_pretrained(
        run["model_id"], torch_dtype=torch.float32)
    model.config.use_cache = False
    model.generation_config.language = PLACEHOLDER_LANG
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model = model.float()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{tag}: {n_params/1e6:.0f}M params", flush=True)

    class Clips(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            it = self.items[i]
            return {
                "input_features": fe(as_float(it["array"]), sampling_rate=16000).input_features[0],
                "labels": tok(it["text"]).input_ids,
            }

    class Collator:
        def __call__(self, features):
            batch = fe.pad([{"input_features": f["input_features"]} for f in features],
                           return_tensors="pt")
            lb = tok.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
            labels = lb["input_ids"].masked_fill(lb.attention_mask.ne(1), -100)
            if (labels[:, 0] == model.config.decoder_start_token_id).all().cpu().item():
                labels = labels[:, 1:]
            batch["labels"] = labels
            return batch

    def compute_metrics(pred):
        ids = pred.label_ids.copy()
        ids[ids == -100] = tok.pad_token_id
        hyps = [norm(t) for t in tok.batch_decode(pred.predictions, skip_special_tokens=True)]
        refs = [norm(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
        return {"wer": 100 * jiwer.wer(refs, hyps), "cer": 100 * jiwer.cer(refs, hyps)}

    args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(WORK, "ckpt", tag),
        per_device_train_batch_size=run["batch"],
        gradient_accumulation_steps=run["accum"],
        learning_rate=run["lr"],
        warmup_steps=max(1, steps // 10),
        max_steps=steps,
        lr_scheduler_type=sched,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=True,
        optim=run["optim"],
        eval_strategy="steps",
        eval_steps=EVAL_EVERY,
        save_steps=steps,
        save_total_limit=1,
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=25,
        load_best_model_at_end=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        args=args,
        model=model,
        train_dataset=Clips(train_items),
        eval_dataset=Clips(eval_items[:EVAL_CLIPS]),
        data_collator=Collator(),
        compute_metrics=compute_metrics,
        processing_class=fe,
        callbacks=[TimeLimit(run["max_hours"])],
    )

    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    print(f"{tag}: trained {minutes:.0f} min to step {trainer.state.global_step}", flush=True)

    history = []
    for row in trainer.state.log_history:
        k = {x: row[x] for x in ("step", "loss", "eval_loss", "eval_wer", "eval_cer") if x in row}
        if k:
            history.append(k)

    out = os.path.join(WORK, tag)
    trainer.model.save_pretrained(out)
    processor.save_pretrained(out)
    shutil.rmtree(os.path.join(WORK, "ckpt", tag), ignore_errors=True)
    print(f"{tag}: saved to {out}", flush=True)

    trainer.optimizer = None
    trainer.lr_scheduler = None
    gc.collect()
    torch.cuda.empty_cache()
    model = trainer.model.to("cuda").half()
    return {"params_m": round(n_params / 1e6, 1), "model_id": run["model_id"],
            "lr": run["lr"], "batch": run["batch"], "accum": run["accum"],
            "optim": run["optim"], "steps": int(trainer.state.global_step),
            "train_minutes": round(minutes, 1), "history": history,
            "checkpoint": out}, model


def push_results(results, name):
    p = os.path.join(WORK, name)
    json.dump(results, open(p, "w"), indent=2)
    print(f"wrote {p}", flush=True)


def main():
    t_start = time.time()
    print(f"rungs: {RUNGS} eval_nchlt={EVAL_NCHLT}", flush=True)

    anchor = build_anv_split("dev", N_DEV, DEV_BUFFER, "anchor")
    if anchor["fingerprint"] != DEV_FP:
        raise SystemExit(f"ANCHOR MISMATCH {anchor['fingerprint']} != {DEV_FP}")
    anchor_items = load_split(anchor)
    nchlt = build_nchlt() if EVAL_NCHLT else None
    nchlt_items = load_split(nchlt) if nchlt else None

    max_hours = max(r["hours"] for r in RUNGS)
    ladder = build_train_ladder(max_hours)
    train_items = load_split(ladder)

    processor = WhisperProcessor.from_pretrained("openai/whisper-small",
                                                 language=PLACEHOLDER_LANG, task="transcribe")
    fe, tok = processor.feature_extractor, processor.tokenizer

    results = {"dataset": DATASET_TAG,
               "anchor_n": len(anchor["clips"]),
               "anchor_hours": round(anchor["hours"], 2),
               "anchor_speakers": anchor["speakers"],
               "anchor_fingerprint": anchor["fingerprint"],
               "anchor_scripted_pct": anchor["scripted_pct"],
               "nchlt_n": nchlt and len(nchlt["clips"]),
               "ladder": {str(k): v for k, v in ladder["marks"].items()},
               "ladder_total_hours": round(ladder["total_hours"], 2),
               "runs": {}}

    for run in RUNGS:
        tag = run["tag"]
        t_hours = run["hours"]
        n = N_FIRST if run.get("first") else ladder["marks"][t_hours]
        prefix = ladder["clips"][:n]
        hours = sum(c["length"] for c in prefix) / 16000 / 3600
        speakers = len({c["speaker"] for c in prefix})
        scripted = round(100 * sum(c["type"] == "scripted" for c in prefix) / n, 1)
        print(f"--- rung {tag}: {n} clips {hours:.2f} h {speakers} speakers "
              f"{scripted}% scripted ---", flush=True)
        tr = train_items[:n]
        meta, model = fine_tune(run, processor, tr, anchor_items, tag)

        ev = {"clips": n, "hours": round(hours, 2), "speakers": speakers,
              "scripted_pct": scripted,
              "epochs": round(int(run.get("steps", MAX_STEPS)) * run["batch"] * run["accum"] / n, 2)}
        ev["anchor_placeholder"] = generate_eval(
            model, anchor_items, fe, tok, beams=1, language=PLACEHOLDER_LANG,
            show=2, tag=f"{tag} anchor greedy/placeholder")
        ev["anchor_auto"] = generate_eval(
            model, anchor_items, fe, tok, beams=1, language=None,
            show=0, tag=f"{tag} anchor greedy/auto")
        if nchlt_items:
            ev["nchlt"] = generate_eval(
                model, nchlt_items, fe, tok, beams=1, language=PLACEHOLDER_LANG,
                show=2, tag=f"{tag} nchlt greedy/placeholder")

        results["runs"][tag] = {**meta, **ev}
        push_results(results, "ladder_results.json")
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # keep only compact per-utterance records
    for tag, r in results["runs"].items():
        for k in ("anchor_placeholder", "anchor_auto", "nchlt"):
            if k in r:
                utt = r[k].pop("utt", [])
                fn = f"utt_{tag}_{k}.json"
                json.dump(utt, open(os.path.join(WORK, fn), "w"))
                r[k]["utt_file"] = fn
    push_results(results, "ladder_results.json")
    print(f"total wall {((time.time()-t_start)/3600):.2f} h", flush=True)


main()
'''

TEACHER_TPL = r'''
# Kaggle __TITLE__
# Frozen teacher audit: dsfsi turbo-tsn on NCHLT test + the 300-clip ANV anchor.
# No training. Establishes whether distillation has anything to transfer.

import os, sys, json, time, io, re, unicodedata, subprocess, hashlib, random, gc, shutil
import numpy as np
from math import gcd

DATASET_TAG = "__TAG__"
DATASET = "dsfsi-anv/za-african-next-voices"
DATASET_REV = "9e95988ca3349524dfdf6c16a5b94a085001f591"
LANG = "tsn"
PLACEHOLDER_LANG = "swahili"
WORK = "/kaggle/working"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
NCHLT = "danielshaps/nchlt_speech_tsn"
NCHLT_REV = "3d186f09f2e7c3fc433ab5deb2e9e20412830074"
TEACHER = "dsfsi-anv/whisper-large-v3-turbo-anv-tsn"

N_DEV = 300
DEV_BUFFER = 500
DEV_FP = "1be8cd6ef00869d6"

os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "60"

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "datasets[audio]==3.6.0", "transformers==4.52.4",
                "jiwer", "soundfile", "scipy", "accelerate"], check=False)

import soundfile as sf
import torch
import jiwer
from datasets import load_dataset, Audio
from transformers import WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer
from scipy.signal import resample_poly

CHECK_TOK = WhisperTokenizer.from_pretrained("openai/whisper-small",
                                             language=PLACEHOLDER_LANG, task="transcribe")


def norm(t):
    t = unicodedata.normalize("NFD", str(t))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"[^\w\s'-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def keep(duration, transcript):
    if not transcript or not str(transcript).strip():
        return False
    if not (1.5 <= duration <= 20):
        return False
    return 4 <= len(norm(transcript)) / duration <= 30


def load_16k(audio):
    # load_dataset decodes Audio by default, so the common case is an "array";
    # ANV is cast to decode=False and arrives as raw "bytes".
    if audio.get("array") is not None:
        wav = np.asarray(audio["array"], dtype=np.float32)
        sr = int(audio.get("sampling_rate") or 16000)
    elif audio.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(audio["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        wav = resample_poly(wav, 16000 // g, int(sr) // g)
    return wav.astype(np.float32)


def i16(wav):
    return np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)


def sha_texts(clips):
    return hashlib.sha256("\n".join(c["text"] for c in clips).encode("utf-8")).hexdigest()[:16]


def build_anv(split, n, buf, label):
    i16p = os.path.join(WORK, f"{label}.i16")
    ds = load_dataset(DATASET, LANG, split=split, streaming=True, revision=DATASET_REV)
    ds = ds.filter(keep, input_columns=["duration", "transcript"])
    ds = ds.shuffle(seed=42, buffer_size=buf)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, speakers, off, t0 = [], set(), 0, time.time()
    with open(i16p, "wb") as f:
        for ex in ds:
            text = norm(ex["transcript"])
            if not text or len(CHECK_TOK(text).input_ids) > 440:
                continue
            try:
                a = i16(load_16k(ex["audio"]))
            except Exception:
                continue
            f.write(a.tobytes())
            clips.append({"offset": off, "length": int(len(a)), "text": text,
                          "speaker": ex.get("recorder_uuid"), "type": ex.get("type")})
            off += len(a)
            speakers.add(ex.get("recorder_uuid"))
            if len(clips) >= n:
                break
    print(f"{label}: {len(clips)} clips, {off/16000/3600:.2f} h, {len(speakers)} speakers, "
          f"fp {sha_texts(clips)}", flush=True)
    return {"clips": clips, "i16": i16p, "hours": off/16000/3600,
            "speakers": len(speakers), "fingerprint": sha_texts(clips)}


def build_nchlt():
    i16p = os.path.join(WORK, "nchlt_test.i16")
    ds = load_dataset(NCHLT, split="test", revision=NCHLT_REV)
    # datasets decodes Audio through librosa, which is not always installed; keep raw
    # bytes and let soundfile handle the decode so this cannot fail silently.
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, off, t0 = [], 0, time.time()
    fails = 0
    with open(i16p, "wb") as f:
        for ex in ds:
            try:
                a = i16(load_16k(ex["audio"]))
            except Exception:
                fails += 1
                continue
            text = norm(ex["text"])
            if not text:
                continue
            f.write(a.tobytes())
            clips.append({"offset": off, "length": int(len(a)), "text": text,
                          "speaker": str(ex.get("speaker_id")), "type": "nchlt"})
            off += len(a)
    if not clips:
        raise SystemExit(f"nchlt build produced 0 clips ({fails} decode failures)")
    print(f"nchlt test: {len(clips)} clips, {off/16000/3600:.2f} h, "
          f"{len({c['speaker'] for c in clips})} speakers, {fails} failed "
          f"({time.time()-t0:.0f}s)", flush=True)
    return {"clips": clips, "i16": i16p, "hours": off/16000/3600}


def load_split(meta):
    raw = np.memmap(meta["i16"], dtype=np.int16, mode="r")
    return [{"array": raw[c["offset"]:c["offset"] + c["length"]], "text": c["text"],
             "speaker": c["speaker"]} for c in meta["clips"]]


def as_float(a):
    return np.asarray(a, dtype=np.float32) / 32768.0


def bootstrap_ci(refs, hyps, groups=None, n=1000, seed=0):
    rng = random.Random(seed)
    N = len(refs)
    vals = []
    if groups is None:
        for _ in range(n):
            idx = [rng.randrange(N) for _ in range(N)]
            try:
                vals.append(jiwer.wer([refs[i] for i in idx], [hyps[i] for i in idx]))
            except Exception:
                pass
    else:
        uniq = sorted(set(groups))
        buckets = {g: [i for i in range(N) if groups[i] == g] for g in uniq}
        for _ in range(n):
            pick = [rng.choice(uniq) for _ in uniq]
            idx = [i for g in pick for i in buckets[g]]
            try:
                vals.append(jiwer.wer([refs[i] for i in idx], [hyps[i] for i in idx]))
            except Exception:
                pass
    if not vals:
        return None
    vals.sort()
    return [round(100 * vals[int(0.025 * len(vals))], 2),
            round(100 * vals[int(0.975 * len(vals))], 2)]


@torch.no_grad()
def generate_eval(model, items, fe, tok, beams=1, language=None, bs=8, show=0, tag=""):
    model.eval()
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.language = language
    hyps, refs = [], []
    t0 = time.time()
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        enc = fe([as_float(b["array"]) for b in batch], sampling_rate=16000,
                 return_tensors="pt", return_attention_mask=True)
        f = enc.input_features.to(model.device, dtype=model.dtype)
        attn = enc.get("attention_mask")
        attn = (torch.ones(f.shape[:2], dtype=torch.long, device=model.device)
                if attn is None else attn.to(model.device))
        kw = dict(max_new_tokens=200, attention_mask=attn)
        if beams > 1:
            kw.update(num_beams=beams, no_repeat_ngram_size=3)
        ids = model.generate(f, **kw)
        hyps += [norm(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
        refs += [b["text"] for b in batch]
    wer = 100 * jiwer.wer(refs, hyps)
    cer = 100 * jiwer.cer(refs, hyps)
    groups = [b.get("speaker") for b in items]
    ci = bootstrap_ci(refs, hyps, groups if len(set(groups)) > 1 else None)
    print(f"{tag}: WER {wer:.2f} CER {cer:.2f} CI {ci} ({len(refs)} clips, "
          f"{time.time()-t0:.0f}s)", flush=True)
    for r, h in list(zip(refs, hyps))[:show]:
        print("REF:", r, flush=True)
        print("HYP:", h, flush=True)
    return {"wer": round(wer, 2), "cer": round(cer, 2), "ci95": ci, "n": len(refs),
            "beams": beams, "language": language,
            "utt": [{"ref": r, "hyp": h, "speaker": g}
                    for r, h, g in zip(refs, hyps, groups)]}


def main():
    t0 = time.time()
    anchor = build_anv("dev", N_DEV, DEV_BUFFER, "anchor")
    if anchor["fingerprint"] != DEV_FP:
        raise SystemExit(f"ANCHOR MISMATCH {anchor['fingerprint']} != {DEV_FP}")
    nchlt = build_nchlt()

    print("loading teacher processor", flush=True)
    try:
        processor = WhisperProcessor.from_pretrained(
            TEACHER, language=PLACEHOLDER_LANG, task="transcribe")
    except Exception as e:
        print(f"teacher processor missing ({e}); using base repo", flush=True)
        processor = WhisperProcessor.from_pretrained(
            "openai/whisper-large-v3-turbo", language=PLACEHOLDER_LANG,
            task="transcribe")
    fe, tok = processor.feature_extractor, processor.tokenizer
    print("loading teacher", flush=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        TEACHER, torch_dtype=torch.float16).to("cuda")
    print(f"teacher loaded: {sum(p.numel() for p in model.parameters())/1e6:.0f}M params",
          flush=True)

    a_items = load_split(anchor)
    n_items = load_split(nchlt)
    out = {"dataset": DATASET_TAG, "teacher": TEACHER,
           "anchor_n": len(a_items), "anchor_hours": round(anchor["hours"], 2),
           "anchor_speakers": anchor["speakers"], "anchor_fp": anchor["fingerprint"],
           "nchlt_n": len(n_items), "nchlt_hours": round(nchlt["hours"], 2),
           "evals": {}}

    out["evals"]["anchor_greedy_auto"] = generate_eval(
        model, a_items, fe, tok, beams=1, language=None, show=3, tag="anchor greedy auto")
    out["evals"]["anchor_greedy_placeholder"] = generate_eval(
        model, a_items, fe, tok, beams=1, language=PLACEHOLDER_LANG, show=0,
        tag="anchor greedy placeholder")
    out["evals"]["nchlt_greedy_auto"] = generate_eval(
        model, n_items, fe, tok, beams=1, language=None, show=3, tag="nchlt greedy auto")
    out["wall_hours"] = round((time.time() - t0) / 3600, 2)

    for k, v in out["evals"].items():
        json.dump(v.pop("utt"), open(os.path.join(WORK, f"utt_teacher_{k}.json"), "w"))
    json.dump(out, open(os.path.join(WORK, "teacher_results.json"), "w"), indent=2)
    print("wrote teacher_results.json", flush=True)


main()
'''

KERNELS = [
    {
        "dir": "08-ladder-7-20",
        "id": "desireechingwaru/tsn-ladder-7-20",
        "title": "tsn ladder 7 20",
        "tag": "ladder-7-20",
        "runs": [
            {"tag": "h7", "model_id": "openai/whisper-small", "lr": 3e-5,
             "batch": 8, "accum": 2, "optim": "adamw_torch", "max_hours": 4.0,
             "hours": 7.64, "first": True},
            {"tag": "h20", "model_id": "openai/whisper-small", "lr": 3e-5,
             "batch": 8, "accum": 2, "optim": "adamw_torch", "max_hours": 4.0,
             "hours": 20.0},
        ],
        "eval_nchlt": True,
        "teacher": False,
    },
    {
        "dir": "09-ladder-40",
        "id": "desireechingwaru/tsn-ladder-40",
        "title": "tsn ladder 40",
        "tag": "ladder-40",
        "runs": [
            {"tag": "h40", "model_id": "openai/whisper-small", "lr": 3e-5,
             "batch": 8, "accum": 2, "optim": "adamw_torch", "max_hours": 4.0,
             "hours": 40.0},
            {"tag": "h40-base", "model_id": "openai/whisper-base", "lr": 5e-5,
             "batch": 8, "accum": 2, "optim": "adamw_torch", "max_hours": 2.0,
             "hours": 40.0},
        ],
        "eval_nchlt": True,
        "teacher": False,
    },
    {
        "dir": "10-teacher-audit",
        "id": "desireechingwaru/tsn-teacher-audit",
        "title": "tsn teacher audit",
        "tag": "teacher-audit",
        "runs": [],
        "eval_nchlt": True,
        "teacher": True,
        "steps": 1000,
        "schedule": "linear",
    },
    {
        "dir": "11-release-40",
        "id": "desireechingwaru/tsn-release-40",
        "title": "tsn release 40",
        "tag": "release-40",
        "runs": [
            {"tag": "rel40", "model_id": "openai/whisper-small", "lr": 3e-5,
             "batch": 8, "accum": 2, "optim": "adamw_torch", "max_hours": 8.0,
             "hours": 40.0},
        ],
        "eval_nchlt": True,
        "teacher": False,
        "steps": 2000,
        "schedule": "cosine",
    },
    {
        "dir": "12-base-epochs",
        "id": "desireechingwaru/tsn-base-epochs",
        "title": "tsn base epochs",
        "tag": "base-epochs",
        "runs": [
            {"tag": "b40-e2", "model_id": "openai/whisper-base", "lr": 5e-5,
             "batch": 8, "accum": 2, "optim": "adamw_torch", "max_hours": 2.6,
             "hours": 40.0, "steps": 2000},
            {"tag": "b40-e4", "model_id": "openai/whisper-base", "lr": 5e-5,
             "batch": 8, "accum": 2, "optim": "adamw_torch", "max_hours": 4.6,
             "hours": 40.0, "steps": 4000},
        ],
        "eval_nchlt": True,
        "teacher": False,
        "steps": 2000,
        "schedule": "linear",
    },
    {
        "dir": "13-medium-20",
        "id": "desireechingwaru/tsn-medium-20",
        "title": "tsn medium 20",
        "tag": "medium-20",
        "runs": [
            {"tag": "m20", "model_id": "openai/whisper-medium", "lr": 2e-5,
             "batch": 4, "accum": 4, "optim": "adafactor", "max_hours": 8.5,
             "hours": 20.0, "steps": 900},
        ],
        "eval_nchlt": True,
        "teacher": False,
        "steps": 900,
        "schedule": "linear",
    },
]


def main():
    for k in KERNELS:
        d = os.path.join(HERE, k["dir"])
        os.makedirs(d, exist_ok=True)
        if k["teacher"]:
            src = (TEACHER_TPL
                   .replace("__TITLE__", k["title"])
                   .replace("__TAG__", k["tag"]))
        else:
            src = (TPL
                   .replace("__RUNGS__", pprint.pformat(k["runs"], indent=1,
                                                        width=88, sort_dicts=False))
                   .replace("__EVAL_NCHLT__", "True" if k["eval_nchlt"] else "False")
                   .replace("__STEPS__", str(k.get("steps", 1000)))
                   .replace("__SCHEDULE__", k.get("schedule", "linear"))
                   .replace("__TITLE__", k["title"])
                   .replace("__TAG__", k["tag"]))
        p = os.path.join(d, "script.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(src)
        py_compile.compile(p, doraise=True, cfile=os.path.join(d, "__pycache__", "script.pyc"))
        # json.dumps emits true/false/null, which are valid Python names but undefined.
        # Fail here instead of on Kaggle after a two-hour queue wait.
        import ast
        tree = ast.parse(src)
        bad_names = {"true", "false", "null", "True_"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in bad_names:
                raise SystemExit(
                    f"{p}:{node.lineno}: JSON literal leak {node.id!r} in Python source")
        meta = {
            "id": k["id"], "title": k["title"], "code_file": "script.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [], "model_sources": [],
        }
        with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print("wrote", d)


if __name__ == "__main__":
    main()
