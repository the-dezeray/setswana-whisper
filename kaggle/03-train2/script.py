# Kaggle kernel 03: LoRA fine-tune of dsfsi-anv/whisper-large-v3-turbo-anv-tsn on Setswana.
# Self-contained: builds its own train/dev cache in-run, then trains and evaluates.
#
# Dev config MUST match 02-eval so both models are scored on identical clips.

import os, sys, json, time, io, re, unicodedata, subprocess
import numpy as np
from math import gcd

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "datasets[audio]==3.6.0", "transformers==4.52.4", "peft==0.17.1",
                "jiwer", "soundfile", "scipy", "accelerate"], check=False)

import soundfile as sf
import torch
import jiwer
from datasets import load_dataset, Audio
from transformers import (WhisperForConditionalGeneration, WhisperProcessor,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperTokenizer)
from peft import LoraConfig, get_peft_model, TaskType
from scipy.signal import resample_poly

DATASET = "dsfsi-anv/za-african-next-voices"
LANG = "tsn"
BASE_MODEL = "dsfsi-anv/whisper-large-v3-turbo-anv-tsn"
PLACEHOLDER_LANG = "swahili"
WORK = "/kaggle/working"
HF_TOKEN = os.environ.get("HF_TOKEN", "")
PUSH_TO = "NomorePoker/whisper-large-v3-turbo-tsn-lora"

N_TRAIN = 3000
TRAIN_BUFFER = 100
N_DEV = 300
DEV_BUFFER = 500

MAX_STEPS = 1000
EVAL_EVERY = 200
LR = 5e-4
BATCH = 8
ACCUM = 2
EVAL_CLIPS = 150        # in-training eval; final eval uses the full dev split
TRAIN_ONLY = os.environ.get("TRAIN_ONLY") == "1"

os.environ["HF_TOKEN"] = HF_TOKEN
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"

tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-small", language=PLACEHOLDER_LANG, task="transcribe")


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
            if not text or len(tokenizer(text).input_ids) > 440:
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
            if len(clips) % 250 == 0:
                print(f"  {split}: {len(clips)}/{n} clips, {seen} seen, {len(speakers)} speakers, {time.time()-t0:.0f}s", flush=True)
            if len(clips) >= n:
                break
    json.dump({"clips": clips}, open(meta_p, "w"))
    print(f"{split}: {len(clips)} clips, {sum(c['length'] for c in clips)/16000/3600:.2f} h, "
          f"{len(speakers)} speakers, skipped {skip}", flush=True)
    return clips, i16


def load_split(clips, i16):
    raw = np.memmap(i16, dtype=np.int16, mode="r")
    return [{"array": raw[c["offset"]:c["offset"] + c["length"]], "text": c["text"]} for c in clips]


def as_float(a):
    return np.asarray(a, dtype=np.float32) / 32768.0


train_clips, train_i16 = build_cache("train", N_TRAIN, TRAIN_BUFFER)
dev_clips, dev_i16 = build_cache("dev", N_DEV, DEV_BUFFER)
train_items = load_split(train_clips, train_i16)
dev_items = load_split(dev_clips, dev_i16)
print(f"train {len(train_items)} / dev {len(dev_items)}", flush=True)

processor = WhisperProcessor.from_pretrained(BASE_MODEL, language=PLACEHOLDER_LANG, task="transcribe")
fe, tok = processor.feature_extractor, processor.tokenizer

model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
model.config.use_cache = False
model.generation_config.language = PLACEHOLDER_LANG
model.generation_config.task = "transcribe"
model.generation_config.forced_decoder_ids = None

model = get_peft_model(model, LoraConfig(
    # Whisper is speech-seq2seq: peft's SEQ_2_SEQ_LM wrapper assumes a text encoder
    # and passes input_ids, which crashes. The generic wrapper forwards fine.
    task_type=None,
    r=32, lora_alpha=64, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
))
model.print_trainable_parameters()
model.enable_input_require_grads()


class Clips(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        it = self.items[i]
        return {
            "input_features": fe(as_float(it["array"]), sampling_rate=16000).input_features[0],
            "labels": tok(it["text"]).input_ids,
        }


class Collator:
    def __call__(self, features):
        batch = fe.pad([{"input_features": f["input_features"]} for f in features], return_tensors="pt")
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
    output_dir=os.path.join(WORK, "ckpt"),
    per_device_train_batch_size=BATCH,
    gradient_accumulation_steps=ACCUM,
    learning_rate=LR,
    warmup_steps=max(1, MAX_STEPS // 10),
    max_steps=MAX_STEPS,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    fp16=True,
    eval_strategy="steps",
    eval_steps=EVAL_EVERY,
    save_steps=EVAL_EVERY,
    save_total_limit=1,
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
)

t0 = time.time()
trainer.train()
minutes = (time.time() - t0) / 60
print(f"trained in {minutes:.0f} min", flush=True)

out = os.path.join(WORK, "lora-adapter")
trainer.model.save_pretrained(out)
processor.save_pretrained(out)
print("saved adapter to", out, flush=True)


@torch.no_grad()
def final_eval(beams=5):
    model.eval()
    feats_refs, hyps = [], []
    bs = 8
    for i in range(0, len(dev_items), bs):
        batch = dev_items[i:i + bs]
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
        feats_refs += [b["text"] for b in batch]
    wer, cer = 100 * jiwer.wer(feats_refs, hyps), 100 * jiwer.cer(feats_refs, hyps)
    print(f"FINAL beams={beams}: WER {wer:.1f} CER {cer:.1f} ({len(feats_refs)} clips)", flush=True)
    for r, h in list(zip(feats_refs, hyps))[:4]:
        print("REF:", r)
        print("HYP:", h)
    return {"wer": round(wer, 2), "cer": round(cer, 2)}


results = {"greedy": final_eval(1), "beam5": final_eval(5), "minutes": round(minutes, 1)}
json.dump(results, open(os.path.join(WORK, "lora_eval.json"), "w"), indent=2)
print(json.dumps(results, indent=2))

try:
    from huggingface_hub import HfApi, login
    login(token=HF_TOKEN)
    api = HfApi()
    api.create_repo(PUSH_TO, private=True, exist_ok=True)
    api.upload_folder(folder_path=out, repo_id=PUSH_TO, commit_message="tsn LoRA adapter")
    print("pushed to", PUSH_TO, flush=True)
except Exception as e:
    print("push failed:", e, flush=True)
