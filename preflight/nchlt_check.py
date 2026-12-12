"""CPU pre-flight: verify NCHLT Setswana test split is the official held-out suite."""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

BASE = Path(r"C:\Users\HP\Downloads\dev\research\yapper")
OUT = BASE / "logs" / "preflight"
OUT.mkdir(parents=True, exist_ok=True)
REPO = "danielshaps/nchlt_speech_tsn"

files = {
    "test": ["data/test-00000-of-00001.parquet"],
    "train": [f"data/train-{i:05d}-of-00008.parquet" for i in range(8)],
}

frames = {}
for split, paths in files.items():
    cols = ["speaker_id", "duration", "utterance_id", "text"]
    parts = []
    for p in paths:
        local = hf_hub_download(REPO, p, repo_type="dataset",
                                local_dir=BASE / "preflight" / "nchlt_parquet")
        parts.append(pq.read_table(local, columns=cols).to_pandas())
    frames[split] = pd.concat(parts, ignore_index=True)

for split, df in frames.items():
    df["duration_s"] = pd.to_numeric(df["duration"], errors="coerce")
    print(
        f"{split:5s} rows={len(df):6d} speakers={df.speaker_id.nunique():4d} "
        f"hours={df.duration_s.sum() / 3600:7.2f} "
        f"dur_med={df.duration_s.median():5.2f}s max={df.duration_s.max():6.1f}s"
    )

test = frames["test"]
train = frames["train"]
test_spk = sorted(test.speaker_id.unique(), key=lambda x: int(x) if str(x).isdigit() else 10**9)
train_spk = set(train.speaker_id.unique())
overlap = sorted(set(test_spk) & train_spk, key=lambda x: int(x) if str(x).isdigit() else 10**9)

print("\ntest speakers:", test_spk)
print("test per-speaker clips:")
print(test.groupby("speaker_id").size().sort_index().to_string())
print(f"\ntrain unique speakers: {len(train_spk)}")
print(f"test ∩ train speakers: {len(overlap)} {overlap[:20]}")
print(f"test rows with empty text: {(test.text.fillna('').str.strip() == '').sum()}")
print(f"test duration range: {test.duration_s.min():.2f} - {test.duration_s.max():.2f}s")
print(f"test clips <= 30s: {(test.duration_s <= 30).sum()} / {len(test)}")

summary = {
    "repo": REPO,
    "test_rows": int(len(test)),
    "test_speakers": [str(s) for s in test_spk],
    "test_speaker_count": len(test_spk),
    "test_hours": round(float(test.duration_s.sum() / 3600), 2),
    "train_rows": int(len(train)),
    "train_speaker_count": int(len(train_spk)),
    "train_hours": round(float(train.duration_s.sum() / 3600), 2),
    "overlap_speakers": [str(s) for s in overlap],
    "overlap_count": len(overlap),
    "test_per_speaker": {str(k): int(v) for k, v in test.groupby("speaker_id").size().items()},
    "test_empty_text": int((test.text.fillna("").str.strip() == "").sum()),
    "test_duration_max": float(test.duration_s.max()),
    "test_clips_le_30s": int((test.duration_s <= 30).sum()),
}
(OUT / "nchlt.json").write_text(json.dumps(summary, indent=2))
print(f"\nwrote {OUT / 'nchlt.json'}")
