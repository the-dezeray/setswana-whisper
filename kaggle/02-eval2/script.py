# Kaggle kernel 02: score dsfsi-anv/whisper-large-v3-turbo-anv-tsn on the Setswana dev split.
# Self-contained: builds the dev cache in-run (no cross-kernel data transfer), then evaluates.
#
# Dev config (buffer 2000, 400 clips) is IDENTICAL to the one in 03-train, so both models
# are scored on exactly the same clips.
#
# Model card reference: final WER 16.88, best validation 10.15 at step 800.

import os, sys, json, time, io, re, unicodedata, subprocess
import numpy as np
from math import gcd

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "datasets[audio]==3.6.0", "transformers==4.52.4", "jiwer",
                "soundfile", "scipy", "accelerate"], check=False)

import soundfile as sf
import torch
import jiwer
from datasets import load_dataset, Audio
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, WhisperTokenizer
from scipy.signal import resample_poly

DATASET = "dsfsi-anv/za-african-next-voices"
LANG = "tsn"
MODEL = "dsfsi-anv/whisper-large-v3-turbo-anv-tsn"
PLACEHOLDER_LANG = "swahili"
WORK = "/kaggle/working"
N_DEV = 300
DEV_BUFFER = 500

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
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
            if len(clips) % 100 == 0:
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


clips, i16 = build_cache("dev", N_DEV, DEV_BUFFER)
dev = load_split(clips, i16)
print(f"dev ready: {len(dev)} clips", flush=True)

processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
model.eval()
model.generation_config.forced_decoder_ids = None
fe, tok = processor.feature_extractor, processor.tokenizer


def as_float(a):
    return np.asarray(a, dtype=np.float32) / 32768.0


@torch.no_grad()
def run(items, beams=5, language=None, bs=8, show=3):
    if language:
        model.generation_config.language = language
    model.generation_config.task = "transcribe"
    hyps, refs = [], []
    for i in range(0, len(items), bs):
        batch = items[i:i + bs]
        enc = fe([as_float(b["array"]) for b in batch], sampling_rate=16000,
                 return_tensors="pt", return_attention_mask=True)
        feats = enc.input_features.to(model.device, dtype=model.dtype)
        attn = enc.get("attention_mask")
        attn = (torch.ones(feats.shape[:2], dtype=torch.long, device=model.device)
                if attn is None else attn.to(model.device))
        kw = dict(max_new_tokens=200, attention_mask=attn)
        if beams > 1:
            kw.update(num_beams=beams, no_repeat_ngram_size=3)
        ids = model.generate(feats, **kw)
        hyps += [norm(t) for t in tok.batch_decode(ids, skip_special_tokens=True)]
        refs += [b["text"] for b in batch]
    wer, cer = 100 * jiwer.wer(refs, hyps), 100 * jiwer.cer(refs, hyps)
    print(f"lang={language or 'auto'} beams={beams}: WER {wer:.1f}   CER {cer:.1f}", flush=True)
    for r, h in list(zip(refs, hyps))[:show]:
        print("REF:", r)
        print("HYP:", h)
    return {"wer": round(wer, 2), "cer": round(cer, 2)}


t0 = time.time()
results = {
    "auto_beams1": run(dev, beams=1),
    "auto_beams5": run(dev, beams=5),
    "placeholder_beams5": run(dev, beams=5, language=PLACEHOLDER_LANG),
}
print(f"eval took {(time.time()-t0)/60:.1f} min", flush=True)
json.dump(results, open(os.path.join(WORK, "dsfsi_eval.json"), "w"), indent=2)
print(json.dumps(results, indent=2))
