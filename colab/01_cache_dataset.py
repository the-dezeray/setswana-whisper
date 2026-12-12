# Run once. Materialises a 16 kHz int16 copy of the Setswana splits to Google Drive,
# so every later run loads in seconds instead of streaming/downloading for 15-30 min.
#
# Prereqs: Runtime > T4, google.colab.drive mounted, HF login done.
# Output: $CACHE_DIR/{train,dev}.i16 + meta.json
#
# RAM: audio lives on disk and is read by offset; only metadata is held in memory.

import os, json, time, io, re, unicodedata
import numpy as np
from math import gcd
from scipy.signal import resample_poly
import soundfile as sf
from datasets import load_dataset, Audio
from transformers import WhisperTokenizer
from google.colab import drive

drive.mount("/content/drive")

CACHE_DIR = "/content/drive/MyDrive/tsn-cache"
DATASET = "dsfsi-anv/za-african-next-voices"
LANG = "tsn"
MODEL_ID = "openai/whisper-small"
N_TRAIN = 3000
N_EVAL = 300

os.makedirs(CACHE_DIR, exist_ok=True)
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
os.environ["HF_HUB_ETAG_TIMEOUT"] = "30"

tokenizer = WhisperTokenizer.from_pretrained(MODEL_ID, language="swahili", task="transcribe")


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
    cps = len(norm(transcript)) / duration
    return 4 <= cps <= 30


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


def build(split, n, seed=42):
    i16_path = os.path.join(CACHE_DIR, f"{split}.i16")
    meta_path = os.path.join(CACHE_DIR, f"{split}.json")
    if os.path.exists(i16_path) and os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if len(meta["clips"]) >= n:
            print(f"{split}: cache hit, {len(meta['clips'])} clips", flush=True)
            return

    ds = load_dataset(DATASET, LANG, split=split, streaming=True)
    ds = ds.filter(keep, input_columns=["duration", "transcript"])
    ds = ds.shuffle(seed=seed, buffer_size=100)
    ds = ds.cast_column("audio", Audio(decode=False))

    clips, speakers, skipped, seen = [], set(), 0, 0
    t0 = time.time()
    with open(i16_path + ".part", "wb") as f:
        offset = 0
        for ex in ds:
            seen += 1
            text = norm(ex["transcript"])
            if not text or len(tokenizer(text).input_ids) > 440:
                continue
            try:
                wav = load_16k(ex["audio"])
            except Exception:
                skipped += 1
                continue
            a = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
            f.write(a.tobytes())
            clips.append({"offset": offset, "length": len(a), "text": text,
                          "speaker": ex.get("recorder_uuid"), "split": split})
            offset += len(a)
            speakers.add(ex.get("recorder_uuid"))
            if len(clips) % 250 == 0:
                print(f"  {split}: {len(clips)} clips / {seen} seen / {time.time()-t0:.0f}s", flush=True)
            if len(clips) >= n:
                break
    os.replace(i16_path + ".part", i16_path)
    json.dump({"clips": clips, "speakers": len(speakers), "skipped": skipped}, open(meta_path, "w"))
    hours = sum(c["length"] for c in clips) / 16000 / 3600
    print(f"{split}: wrote {len(clips)} clips, {hours:.2f} h, {len(speakers)} speakers, skipped {skipped}", flush=True)


build("train", N_TRAIN)
build("dev", N_EVAL)
print("cache ready at", CACHE_DIR)
