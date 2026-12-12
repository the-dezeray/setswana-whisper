"""Offline test of the kernel audio loader against the real NCHLT test parquet.

Mirrors the kernel exactly: Audio(decode=False) so datasets never needs librosa,
then soundfile decodes the raw bytes and we resample to 16 kHz mono.
"""
import io
from math import gcd

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from scipy.signal import resample_poly

PARQUET = (r"C:\Users\HP\Downloads\dev\research\yapper\preflight\nchlt_parquet"
           r"\data\test-00000-of-00001.parquet")


def load_16k(audio):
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


ds = load_dataset("parquet", data_files=PARQUET, split="train")
ds = ds.cast_column("audio", Audio(decode=False))
print("rows", len(ds))

ex = ds[0]
a = ex["audio"]
print("audio keys:", sorted(a.keys()), "bytes:", len(a["bytes"] or b""))
assert a.get("bytes"), "expected raw bytes with decode=False"

wav = load_16k(a)
expected = float(ex["duration"]) * 16000
print(f"wav samples={len(wav)} expected~{expected:.0f} "
      f"delta={abs(len(wav) - expected) / expected:.3%} dtype={wav.dtype}")
assert abs(len(wav) - expected) / expected < 0.05, "resample/duration mismatch"
assert wav.dtype == np.float32 and wav.ndim == 1

ok, fails = 0, 0
for row in ds.select(range(50)):
    try:
        w = load_16k(row["audio"])
        assert len(w) > 0
        ok += 1
    except Exception as e:
        fails += 1
        print("FAILED", row["utterance_id"], repr(e))
print(f"ok={ok}/50 fails={fails}")
assert ok == 50
print("PASS: NCHLT loader works without librosa")
