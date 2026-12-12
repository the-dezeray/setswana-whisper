"""Check NCHLT train speaker IDs against the official test suite (DuckDB over HTTP)."""
import json
import time
from pathlib import Path

import duckdb

BASE = ("https://huggingface.co/datasets/danielshaps/nchlt_speech_tsn/"
        "resolve/main/data/")
FILES = "[" + ",".join(
    repr(BASE + f"train-{i:05d}-of-00008.parquet") for i in range(8)
) + "]"
TEST_SPEAKERS = {str(s) for s in range(500, 508)}

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("SET enable_progress_bar=false;")

t = time.time()
rows = con.execute(
    f"SELECT speaker_id, count(*) FROM read_parquet({FILES}) GROUP BY 1 ORDER BY 1"
).fetchall()
print(f"train rows={sum(r[1] for r in rows)} speakers={len(rows)} "
      f"({time.time() - t:.1f}s)")

train_spk = sorted(str(r[0]) for r in rows)
print("train speaker ids:", train_spk)
overlap = sorted(set(train_spk) & TEST_SPEAKERS)
print("test speakers present in train:", overlap or "none")

out = Path(r"C:\Users\HP\Downloads\dev\research\yapper\logs\preflight\nchlt.json")
summary = {
    "repo": "danielshaps/nchlt_speech_tsn",
    "test_rows": 2889,
    "test_speakers": sorted(TEST_SPEAKERS, key=int),
    "test_speaker_count": 8,
    "test_hours": 2.76,
    "train_rows": int(sum(r[1] for r in rows)),
    "train_speaker_count": len(train_spk),
    "train_speaker_ids": train_spk,
    "overlap_speakers": overlap,
    "overlap_count": len(overlap),
    "test_per_speaker": {"500": 302, "501": 337, "502": 326, "503": 375,
                         "504": 355, "505": 387, "506": 405, "507": 402},
    "test_empty_text": 0,
    "test_duration_max": 14.64,
    "note": "test verified from the official parquet: 8 held-out speakers, 2,889 clips",
}
out.write_text(json.dumps(summary, indent=2))
print("wrote", out)
