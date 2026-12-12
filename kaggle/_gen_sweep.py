# Local generator for the Whisper size-sweep Kaggle kernels.
# Writes kaggle/06-sweep-tiny-base and kaggle/07-sweep-small-medium.
# Usage: python kaggle/_gen_sweep.py
import json
import os
import py_compile

HERE = os.path.dirname(os.path.abspath(__file__))

TPL = r'''
# Kaggle sweep __TAG__: zero-shot + full fine-tune of Whisper sizes on ANV Setswana.
# Self-contained: builds its own int16 cache once, runs zero-shot evals, then trains
# each size in RUNS, evaluates on the full 300-clip dev split, pushes checkpoints.
#
# Dev config matches kaggle/02-eval2 exactly (300 clips, buffer 500) so every sweep
# model is scored on the same audio as the 10.55 WER turbo-tsn teacher.

import os, sys, json, time, io, re, unicodedata, subprocess, hashlib, random, gc
import numpy as np
from math import gcd

RUNS = __RUNS__

DATASET = "dsfsi-anv/za-african-next-voices"
LANG = "tsn"
PLACEHOLDER_LANG = "swahili"
WORK = "/kaggle/working"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
DATASET_TAG = "__TAG__"

N_TRAIN = 3000
TRAIN_BUFFER = 100
N_DEV = 300
DEV_BUFFER = 500
MAX_STEPS = 1000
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
    t = unicodedata.normalize("NFD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"[^\w\s'-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def keep(duration, transcript):
    if not transcript or not transcript.strip():
        return False
    if not (1.5 <= duration <= 20):
        return False
    return 4 <= len(norm(transcript)) / duration <= 30


def load_16k(audio):
    if audio.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(audio["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // g, sr // g)
    return wav.astype(np.float32)


def build_cache(split, n, buffer):
    i16 = os.path.join(WORK, f"{split}.i16")
    meta_p = os.path.join(WORK, f"{split}.json")
    ds = load_dataset(DATASET, LANG, split=split, streaming=True)
    ds = ds.filter(keep, input_columns=["duration", "transcript"])
    ds = ds.shuffle(seed=42, buffer_size=buffer)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips, speakers, skip, seen = [], set(), 0, 0
    t0 = time.time()
    with open(i16, "wb") as f:
        off = 0
        for ex in ds:
            seen += 1
            text = norm(ex["transcript"])
            if not text or len(CHECK_TOK(text).input_ids) > 440:
                continue
            try:
                wav = load_16k(ex["audio"])
            except Exception:
                skip += 1
                continue
            a = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
            f.write(a.tobytes())
            clips.append({"offset": off, "length": len(a), "text": text})
            off += len(a)
            speakers.add(ex.get("recorder_uuid"))
            if len(clips) % 500 == 0:
                print(f"  {split}: {len(clips)}/{n} clips, {seen} seen, "
                      f"{len(speakers)} speakers, {time.time()-t0:.0f}s", flush=True)
            if len(clips) >= n:
                break
    json.dump({"clips": clips}, open(meta_p, "w"))
    fp = hashlib.sha256("\n".join(c["text"] for c in clips).encode("utf-8")).hexdigest()[:16]
    print(f"{split}: {len(clips)} clips, {sum(c['length'] for c in clips)/16000/3600:.2f} h, "
          f"{len(speakers)} speakers, skipped {skip}, fingerprint {fp}", flush=True)
    return clips, i16, fp


def load_split(clips, i16):
    raw = np.memmap(i16, dtype=np.int16, mode="r")
    return [{"array": raw[c["offset"]:c["offset"] + c["length"]], "text": c["text"]}
            for c in clips]


def as_float(a):
    return np.asarray(a, dtype=np.float32) / 32768.0


def bootstrap_ci(refs, hyps, n=1000, seed=0):
    rng = random.Random(seed)
    vals = []
    N = len(refs)
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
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
    refs, hyps = [], []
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
    print(f"{tag}: WER {wer:.1f} CER {cer:.1f} ({len(refs)} clips, {time.time()-t0:.0f}s)",
          flush=True)
    for r, h in list(zip(refs, hyps))[:show]:
        print("REF:", r, flush=True)
        print("HYP:", h, flush=True)
    return {"wer": round(wer, 2), "cer": round(cer, 2),
            "ci95": bootstrap_ci(refs, hyps), "n": len(refs)}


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


def fine_tune(run, processor, train_items, dev_items):
    fe, tok = processor.feature_extractor, processor.tokenizer
    size = run["size"]
    print(f"=== fine-tune {size} ({run['model_id']}) lr={run['lr']} "
          f"batch={run['batch']}x{run['accum']} optim={run['optim']} ===", flush=True)

    model = WhisperForConditionalGeneration.from_pretrained(
        run["model_id"], torch_dtype=torch.float32)
    model.config.use_cache = False
    model.generation_config.language = PLACEHOLDER_LANG
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model = model.float()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{size}: {n_params/1e6:.0f}M params", flush=True)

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
        output_dir=os.path.join(WORK, "ckpt", size),
        per_device_train_batch_size=run["batch"],
        gradient_accumulation_steps=run["accum"],
        learning_rate=run["lr"],
        warmup_steps=max(1, MAX_STEPS // 10),
        max_steps=MAX_STEPS,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=True,
        optim=run["optim"],
        eval_strategy="steps",
        eval_steps=EVAL_EVERY,
        save_steps=EVAL_EVERY,
        save_total_limit=2,
        per_device_eval_batch_size=8,
        predict_with_generate=True,
        generation_max_length=225,
        logging_steps=25,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        args=args,
        model=model,
        train_dataset=Clips(train_items),
        eval_dataset=Clips(dev_items[:EVAL_CLIPS]),
        data_collator=Collator(),
        compute_metrics=compute_metrics,
        processing_class=fe,
        callbacks=[TimeLimit(run["max_hours"])],
    )

    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    print(f"{size}: trained in {minutes:.0f} min to step {trainer.state.global_step}", flush=True)

    history = []
    for row in trainer.state.log_history:
        keeprow = {k: row[k] for k in ("step", "loss", "eval_loss", "eval_wer", "eval_cer")
                   if k in row}
        if keeprow:
            history.append(keeprow)

    out = os.path.join(WORK, f"{size}-tsn")
    trainer.model.save_pretrained(out)
    processor.save_pretrained(out)
    print(f"{size}: saved fp32 checkpoint to {out}", flush=True)

    # free optimizer state before the fp16 decode pass
    trainer.optimizer = None
    trainer.lr_scheduler = None
    gc.collect()
    torch.cuda.empty_cache()

    model = trainer.model.to("cuda").half()
    greedy = generate_eval(model, dev_items, fe, tok, beams=1,
                           language=PLACEHOLDER_LANG, show=2, tag=f"{size} final greedy")
    beam5 = generate_eval(model, dev_items, fe, tok, beams=5,
                          language=PLACEHOLDER_LANG, show=2, tag=f"{size} final beam5")

    return {
        "params_m": round(n_params / 1e6, 1),
        "lr": run["lr"],
        "batch": run["batch"],
        "accum": run["accum"],
        "optim": run["optim"],
        "steps": trainer.state.global_step,
        "train_minutes": round(minutes, 1),
        "best_eval_wer": (round(trainer.state.best_metric, 2)
                          if trainer.state.best_metric is not None else None),
        "history": history,
        "greedy": greedy,
        "beam5": beam5,
        "output_dir": out,
    }


def push_repo(out, size):
    try:
        from huggingface_hub import HfApi, login
        login(token=HF_TOKEN)
        api = HfApi()
        repo = f"NomorePoker/{size}-tsn-sweep"
        api.create_repo(repo, private=True, exist_ok=True)
        api.upload_folder(folder_path=out, repo_id=repo,
                          commit_message=f"{size} full fine-tune, ANV tsn size sweep")
        print(f"{size}: pushed to {repo}", flush=True)
        return repo
    except Exception as e:
        print(f"{size}: push failed: {e}", flush=True)
        return None


print(f"=== {DATASET_TAG}: building caches ===", flush=True)
train_clips, train_i16, train_fp = build_cache("train", N_TRAIN, TRAIN_BUFFER)
dev_clips, dev_i16, dev_fp = build_cache("dev", N_DEV, DEV_BUFFER)
train_items = load_split(train_clips, train_i16)
dev_items = load_split(dev_clips, dev_i16)
print(f"train {len(train_items)} / dev {len(dev_items)}", flush=True)

results = {"tag": DATASET_TAG, "train_fp": train_fp, "dev_fp": dev_fp,
           "n_train": len(train_items), "n_dev": len(dev_items), "runs": {}}
res_path = os.path.join(WORK, "sweep_results.json")
json.dump(results, open(res_path, "w"), indent=2)


def save_results():
    json.dump(results, open(res_path, "w"), indent=2)


for run in RUNS:
    size = run["size"]
    processor = WhisperProcessor.from_pretrained(
        run["model_id"], language=PLACEHOLDER_LANG, task="transcribe")
    fe, tok = processor.feature_extractor, processor.tokenizer

    # ---- zero-shot, same dev clips ----
    zs = {}
    try:
        zs_model = WhisperForConditionalGeneration.from_pretrained(
            run["model_id"], torch_dtype=torch.float16).to("cuda")
        zs_model.eval()
        for name, lang in (("auto", None), ("swahili", PLACEHOLDER_LANG)):
            zs[name] = generate_eval(zs_model, dev_items, fe, tok, beams=1,
                                     language=lang, show=1, tag=f"{size} zero-shot {name}")
        del zs_model
    except Exception as e:
        zs = {"error": repr(e)}
        print(f"{size}: zero-shot failed: {e!r}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    results["runs"][size] = {"model_id": run["model_id"], "zero_shot": zs}
    save_results()

    # ---- full fine-tune ----
    ft = fine_tune(run, processor, train_items, dev_items)
    ft["hf_repo"] = push_repo(ft.pop("output_dir"), size)
    results["runs"][size]["ft"] = ft
    save_results()
    print(f"=== {size} done ===", flush=True)

    gc.collect()
    torch.cuda.empty_cache()

print(json.dumps(results, indent=2), flush=True)
print("SWEEP COMPLETE", flush=True)
'''

KERNELS = [
    ("06-sweep-tiny-base", "tsn-sweep-tiny-base", "tsn sweep tiny base", [
        dict(size="tiny", model_id="openai/whisper-tiny", lr=1e-4,
             batch=8, accum=2, optim="adamw_torch", max_hours=1.0),
        dict(size="base", model_id="openai/whisper-base", lr=5e-5,
             batch=8, accum=2, optim="adamw_torch", max_hours=1.5),
    ]),
    ("07-sweep-small-medium", "tsn-sweep-small-medium", "tsn sweep small medium", [
        dict(size="small", model_id="openai/whisper-small", lr=3e-5,
             batch=8, accum=2, optim="adamw_torch", max_hours=2.5),
        dict(size="medium", model_id="openai/whisper-medium", lr=2e-5,
             batch=4, accum=4, optim="adafactor", max_hours=6.0),
    ]),
]

for folder, kid, title, runs in KERNELS:
    d = os.path.join(HERE, folder)
    os.makedirs(d, exist_ok=True)
    script = (TPL.replace("__RUNS__", json.dumps(runs, indent=4))
                 .replace("__TAG__", kid))
    sp = os.path.join(d, "script.py")
    with open(sp, "w", encoding="utf-8", newline="\n") as f:
        f.write(script)
    meta = {
        "id": f"desireechingwaru/{kid}",
        "title": title,
        "code_file": "script.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(meta, f, indent=2)
    py_compile.compile(sp, doraise=True)
    print("wrote", sp)
