# Kaggle kernel 04: rebuild the dev split with a wide shuffle buffer.
# The first cache pass used buffer_size=100, which clustered speakers (300 clips, 3 speakers).
# buffer_size=2000 draws from much further into the dev shards, giving real speaker coverage.
# Output: dev2.i16 / dev2.json -> added to the tsn-cache dataset.

import os, sys, json, time, io, re, unicodedata, subprocess
import numpy as np
from math import gcd

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "datasets[audio]==3.6.0", "soundfile", "scipy"], check=False)

import soundfile as sf
from datasets import load_dataset, Audio
from transformers import WhisperTokenizer
from scipy.signal import resample_poly

WORK = "/kaggle/working"
DATASET = "dsfsi-anv/za-african-next-voices"
LANG = "tsn"
MODEL_ID = "openai/whisper-small"
N_DEV = 400
BUFFER = 2000

os.environ["HF_TOKEN"] = os.environ.get("HF_TOKEN", "")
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


ds = load_dataset(DATASET, LANG, split="dev", streaming=True)
ds = ds.filter(keep, input_columns=["duration", "transcript"])
ds = ds.shuffle(seed=42, buffer_size=BUFFER)
ds = ds.cast_column("audio", Audio(decode=False))

clips, speakers, skip, seen = [], set(), 0, 0
t0 = time.time()
with open(os.path.join(WORK, "dev2.i16"), "wb") as f:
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
        clips.append({"offset": off, "length": len(a), "text": text,
                      "speaker": ex.get("recorder_uuid"), "split": "dev"})
        off += len(a)
        speakers.add(ex.get("recorder_uuid"))
        if len(clips) % 100 == 0:
            print(f"  dev2: {len(clips)} clips / {seen} seen / {time.time()-t0:.0f}s", flush=True)
        if len(clips) >= N_DEV:
            break

json.dump({"clips": clips, "speakers": len(speakers), "skipped": skip}, open(os.path.join(WORK, "dev2.json"), "w"))
hours = sum(c["length"] for c in clips) / 16000 / 3600
print(f"dev2: {len(clips)} clips, {hours:.2f} h, {len(speakers)} speakers, skipped {skip}", flush=True)
print("files:", sorted(os.listdir(WORK)), flush=True)
