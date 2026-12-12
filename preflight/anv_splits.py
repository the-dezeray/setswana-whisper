"""CPU pre-flight: ANV tsn split integrity + recovery of the 300-clip anchor speakers."""
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

BASE = Path(r"C:\Users\HP\Downloads\dev\research\yapper")
CSV = BASE / "preflight" / "anv_csv"
OUT = BASE / "logs" / "preflight"
OUT.mkdir(parents=True, exist_ok=True)


def norm(t):
    t = unicodedata.normalize("NFD", str(t))
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = unicodedata.normalize("NFC", t).lower()
    t = re.sub(r"[^\w\s'-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


splits = {}
print("=== split stats ===")
for s in ["train", "dev", "dev_test"]:
    df = pd.read_csv(
        CSV / s / "tsn" / "transcripts.csv",
        usecols=["recorder_uuid", "transcript", "duration"],
    )
    df["norm"] = df["transcript"].map(norm)
    df["split"] = s
    splits[s] = df
    print(
        f"{s:9s} clips={len(df):6d} speakers={df.recorder_uuid.nunique():4d} "
        f"hours={df.duration.sum() / 3600:7.2f} "
        f"dur_med={df.duration.median():5.1f}s "
        f"p90={df.duration.quantile(0.9):5.1f}s p99={df.duration.quantile(0.99):6.1f}s "
        f"max={df.duration.max():6.1f}s"
    )
    elig = df[(df.duration >= 1.5) & (df.duration <= 20)]
    print(
        f"          filter-eligible (1.5-20s): clips={len(elig):6d} "
        f"hours={elig.duration.sum() / 3600:7.2f} speakers={elig.recorder_uuid.nunique():4d}"
    )

print("\n=== speaker overlap (full splits) ===")
sets = {s: set(df.recorder_uuid) for s, df in splits.items()}
for a, b in [("train", "dev"), ("train", "dev_test"), ("dev", "dev_test")]:
    inter = sets[a] & sets[b]
    print(f"{a:8s} and {b:8s} = {len(inter):3d} speakers")
    if inter:
        print("   ", sorted(inter)[:10])

print("\n=== anchor manifest recovery ===")
anchor = {}
for name, path in [
    ("train", BASE / "preflight" / "sweep_out" / "train.json"),
    ("dev", BASE / "preflight" / "sweep_out" / "dev.json"),
]:
    clips = json.load(open(path))["clips"]
    df = splits[name]
    # lookup: (normalised text, duration to 10 ms) -> speaker set
    lut = {}
    for row in df.itertuples(index=False):
        lut.setdefault((row.norm, round(row.duration, 2)), set()).add(row.recorder_uuid)
    matched, missing, speakers = 0, [], set()
    for c in clips:
        key = (c["text"], round(c["length"] / 16000, 2))
        hit = lut.get(key)
        if hit:
            matched += 1
            speakers |= hit
        else:
            missing.append(c["text"][:60])
    hours = sum(c["length"] for c in clips) / 16000 / 3600
    anchor[name] = {
        "clips": len(clips),
        "hours": round(hours, 2),
        "matched": matched,
        "match_rate": round(matched / len(clips), 4),
        "speakers": sorted(speakers),
        "n_speakers": len(speakers),
        "unmatched_examples": missing[:5],
    }
    print(
        f"{name:5s} clips={len(clips):5d} hours={hours:5.2f} "
        f"matched={matched:5d} ({matched / len(clips):.2%}) speakers={len(speakers)}"
    )
    if missing:
        print("   unmatched examples:", missing[:3])

anchor_train = set(anchor["train"]["speakers"])
anchor_dev = set(anchor["dev"]["speakers"])
print(
    "\nnote: anchor speaker counts are candidate sets; scripted prompts are read "
    "by many speakers, so text matching over-counts. The full-split overlap of 0 "
    "is the authoritative leakage result."
)
print(
    f"anchor train candidates={len(anchor_train)} "
    f"anchor dev candidates={len(anchor_dev)} "
    f"intersection={len(anchor_train & anchor_dev)}"
)
print(f"anchor dev candidates in full train: {len(anchor_dev & sets['train'])} / {len(anchor_dev)}")

summary = {
    "splits": {
        s: {
            "clips": int(len(df)),
            "speakers": int(df.recorder_uuid.nunique()),
            "hours": round(float(df.duration.sum() / 3600), 2),
        }
        for s, df in splits.items()
    },
    "speaker_overlap": {
        f"{a}_{b}": len(sets[a] & sets[b])
        for a, b in [("train", "dev"), ("train", "dev_test"), ("dev", "dev_test")]
    },
    "anchor": anchor,
    "anchor_overlap": {
        "train_dev_speakers": len(anchor_train & anchor_dev),
        "dev_speakers_in_full_train": len(anchor_dev & sets["train"]),
        "dev_speaker_total": len(anchor_dev),
    },
}
(OUT / "anv_splits.json").write_text(json.dumps(summary, indent=2))
print(f"\nwrote {OUT / 'anv_splits.json'}")

# persist the usable metadata (no raw audio paths) for later manifest work
meta = pd.concat(
    [df[["split", "recorder_uuid", "duration", "norm"]] for df in splits.values()],
    ignore_index=True,
)
meta.to_parquet(BASE / "preflight" / "anv_meta.parquet", index=False)
print("wrote preflight/anv_meta.parquet", meta.shape)
