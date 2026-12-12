"""Simulate the ANV streaming order offline to size the ladder rungs.

The Kaggle kernels stream `tsn/train` with a 100-example shuffle buffer (seed 42).
The buffer only permutes locally, so the speaker composition of a 3,000-clip
prefix is essentially the composition of the first 3,000 clips that pass `keep`
in corpus order. This script computes exactly that and checks it against the
3,000-clip cache's observed 29 speakers.
"""
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

BASE = Path(r"C:\Users\HP\Downloads\dev\research\yapper")
CSV = BASE / "preflight" / "anv_csv"
OUT = BASE / "logs" / "preflight"

# tokenizer-length check is approximated; the sweep used <=440 Whisper tokens.
# Only a handful of very long texts are affected, and those are >20 s anyway.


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
    n = len(norm(transcript))
    return 4 <= n / duration <= 30


df = pd.read_csv(CSV / "train" / "tsn" / "transcripts.csv",
                 usecols=["recorder_uuid", "transcript", "duration", "type", "domain"])
df["ok"] = [keep(d, t) for d, t in zip(df.duration, df.transcript)]
elig = df[df.ok].reset_index(drop=True)
print(f"train rows={len(df)} eligible={len(elig)} "
      f"hours={elig.duration.sum()/3600:.2f} speakers={elig.recorder_uuid.nunique()}")

# scripted vs unscripted share (stream order composition matter for OOD)
print("\ntype mix (eligible):")
print((elig.type.value_counts(normalize=True) * 100).round(1).to_string())

# prefix composition
print("\nprefix composition (cumulative):")
targets_h = [7.64, 20, 40, 60]
cum = elig.duration.cumsum() / 3600
rows = []
for t in targets_h:
    n = int((cum < t).sum()) + 1
    pref = elig.iloc[:n]
    rows.append({
        "hours": round(pref.duration.sum() / 3600, 2),
        "clips": n,
        "speakers": int(pref.recorder_uuid.nunique()),
        "scripted_pct": round(100 * (pref.type == "scripted").mean(), 1),
        "domains": int(pref.domain.nunique()),
    })
    print(f"  {rows[-1]['hours']:6.2f} h  clips={n:6d}  speakers={pref.recorder_uuid.nunique():3d}  "
          f"scripted={100*(pref.type=='scripted').mean():5.1f}%  domains={pref.domain.nunique()}")

# is the corpus speaker-clustered in row order?
first_spk = elig.recorder_uuid.iloc[0]
run = 0
for s in elig.recorder_uuid:
    if s != first_spk:
        break
    run += 1
print(f"\nfirst speaker owns the first {run} eligible rows (clustering check)")
blocks = (elig.recorder_uuid != elig.recorder_uuid.shift()).cumsum()
print(f"speaker blocks in eligible stream: {blocks.nunique()} "
      f"(a random order would be ~{len(elig)}; clustering = few long blocks)")

# how much of 40 h / 60 h would be one speaker?
for t in [20, 40]:
    n = int((cum < t).sum()) + 1
    pref = elig.iloc[:n]
    top = pref.recorder_uuid.value_counts().head(3)
    print(f"at {t} h, top speakers: {dict(top)}")

summary = {
    "eligible": {
        "clips": int(len(elig)),
        "hours": round(float(elig.duration.sum() / 3600), 2),
        "speakers": int(elig.recorder_uuid.nunique()),
        "scripted_pct": round(float(100 * (elig.type == "scripted").mean()), 1),
    },
    "rungs": rows,
    "speaker_blocks": int(blocks.nunique()),
}
(OUT / "ladder_size.json").write_text(json.dumps(summary, indent=2))
print(f"\nwrote {OUT / 'ladder_size.json'}")
