"""Turn ladder + teacher kernel outputs into paper tables and a figure.

Reads the JSON that the Kaggle kernels write:
  logs/ladder/*/ladder_results.json
  logs/ladder/*/teacher_results.json
  logs/ladder/*/utt_*.json          (per-utterance hypotheses)

Writes:
  logs/ladder_tables.md
  report/figures/ladder_curve.png

Rung-to-rung comparisons are PAIRED: every rung saw the same clips in the same order.
Per-utterance edit distances are precomputed once, so the bootstrap is a numpy
operation instead of thousands of jiwer calls.
"""
import json
import random
from pathlib import Path

import jiwer
import numpy as np
from rapidfuzz.distance import Levenshtein

BASE = Path(r"C:\Users\HP\Downloads\dev\research\yapper")
LADDER = BASE / "logs" / "ladder"
OUT_MD = BASE / "logs" / "ladder_tables.md"
FIG = BASE / "report" / "figures" / "ladder_curve.png"

RUNGS = [("h7", "7.64 h"), ("h20", "20 h"), ("h40", "40 h"),
         ("h40-base", "40 h base"), ("rel40", "release 40 h"),
         ("b40-e2", "40 h base 2 ep"), ("b40-e4", "40 h base 4 ep"),
         ("m20", "20 h medium")]


def load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def wer(refs, hyps):
    return 100.0 * jiwer.wer(refs, hyps)


def precompute(rows, key="hyp"):
    """Per-utterance ref length and edit distance to the given hypothesis field."""
    n = np.array([len(r["ref"].split()) for r in rows], dtype=np.float64)
    d = np.array([Levenshtein.distance(r["ref"].split(), r[key].split())
                  for r in rows], dtype=np.float64)
    return n, d


def paired_ci(rows_a, rows_b, clusters=None, n_boot=2000, seed=0):
    """95% CI for WER(a) - WER(b) on paired rows, resampling utterances or clusters."""
    n, da = precompute(rows_a)
    _, db = precompute(rows_b)
    rng = np.random.default_rng(seed)
    N = len(n)
    if clusters is not None:
        uniq = sorted(set(clusters))
        buckets = {g: np.array([i for i in range(N) if clusters[i] == g])
                   for g in uniq}
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        if clusters is not None:
            pick = [uniq[rng.integers(len(uniq))] for _ in range(len(uniq))]
            idx = np.concatenate([buckets[g] for g in pick])
        else:
            idx = rng.integers(0, N, N)
        num = da[idx].sum() - db[idx].sum()
        den = n[idx].sum()
        diffs[b] = 100.0 * num / max(den, 1.0)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = 100.0 * (da.sum() - db.sum()) / max(n.sum(), 1.0)
    return float(point), [round(float(lo), 2), round(float(hi), 2)]


def fmt_ci(ci):
    return f"{ci[0]:+.2f} to {ci[1]:+.2f}" if ci else "n/a"


def main():
    lines = []
    add = lines.append

    teacher = None
    for p in sorted(LADDER.glob("*/teacher_results.json")):
        teacher = load_json(p)
        if teacher:
            add(f"_teacher source: `{p.relative_to(BASE)}`_\n")
            break

    if teacher:
        add("## Teacher audit (frozen turbo-tsn, no training)\n")
        add("| test | clips | decode | WER | CER | 95% CI |")
        add("|---|---|---|---|---|---|")
        for k, e in teacher["evals"].items():
            add(f"| {k} | {e['n']} | greedy/{e.get('language') or 'auto'} | "
                f"{e['wer']:.2f} | {e['cer']:.2f} | "
                f"{e['ci95'][0]:.2f}-{e['ci95'][1]:.2f} |")
        add("")

        for k in teacher["evals"]:
            if not k.startswith("nchlt"):
                continue
            u = load_json(LADDER / "teacher" / f"utt_teacher_{k}.json")
            if not u:
                continue
            add(f"### NCHLT by speaker ({k})\n")
            add("| speaker | clips | WER | CER |")
            add("|---|---|---|---|")
            groups = {}
            for row in u:
                groups.setdefault(row["speaker"], []).append(row)
            for spk in sorted(groups):
                g = groups[spk]
                add(f"| {spk} | {len(g)} | "
                    f"{wer([r['ref'] for r in g], [r['hyp'] for r in g]):.2f} | "
                    f"{100 * jiwer.cer([r['ref'] for r in g], [r['hyp'] for r in g]):.2f} |")
            add("")

    runs = {}
    for p in sorted(LADDER.glob("*/ladder_results.json")):
        r = load_json(p)
        if not r:
            continue
        for tag, v in r.get("runs", {}).items():
            runs[tag] = (v, p.parent)
    if not runs:
        add("_No ladder results yet._")
        OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {OUT_MD} (teacher only)")
        return

    add("## Data ladder and epoch probes (greedy decode; anchor 300 clips, NCHLT 2,889 clips)\n")
    add("| rung | model | clips | hours | speakers | scripted | epochs | anchor WER | CER | anchor 95% CI | NCHLT WER | NCHLT 95% CI |")
    add("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for tag, label in RUNGS:
        if tag not in runs:
            continue
        v = runs[tag][0]
        a = v["anchor_placeholder"]
        nn = v.get("nchlt", {})
        nchlt_ci = f"{nn['ci95'][0]}-{nn['ci95'][1]}" if nn else "n/a"
        add(f"| {label} | {v['model_id'].split('/')[-1]} | {v['clips']} | {v['hours']:.2f} | "
            f"{v['speakers']} | {v['scripted_pct']:.1f}% | {v['epochs']:.2f} | {a['wer']:.2f} | "
            f"{a['cer']:.2f} | {a['ci95'][0]:.2f}-{a['ci95'][1]:.2f} | "
            f"{nn.get('wer', float('nan')):.2f} | {nchlt_ci} |")
    add("")

    def utt_of(tag, key):
        v, d = runs[tag]
        f = v.get(key, {}).get("utt_file")
        return load_json(d / f) if f else None

    add("## Paired rung deltas (same clips, same order, 2,000 resamples)\n")
    add("| A vs B | test | delta WER (A - B) | 95% CI | reading |")
    add("|---|---|---|---|---|")
    for a_tag, b_tag in [("h7", "h20"), ("h20", "h40"), ("h7", "h40"),
                         ("h40", "h40-base"), ("h40", "b40-e2"), ("h40", "b40-e4"),
                         ("h40-base", "b40-e2"), ("h40-base", "b40-e4"),
                         ("b40-e2", "b40-e4"), ("h20", "m20"), ("h40", "m20")]:
        if a_tag not in runs or b_tag not in runs:
            continue
        for key, label, clustered in [("anchor_placeholder", "anchor", False),
                                      ("nchlt", "nchlt", True)]:
            ua, ub = utt_of(a_tag, key), utt_of(b_tag, key)
            if not ua or not ub:
                continue
            clusters = [u["speaker"] for u in ua] if clustered else None
            d, ci = paired_ci(ua, ub, clusters=clusters)
            sig = "clear" if (ci[0] > 0 or ci[1] < 0) else "not distinguishable"
            add(f"| {a_tag} vs {b_tag} | {label} | {d:+.2f} | {fmt_ci(ci)} | {sig} |")
    add("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"no matplotlib ({e}); skipping figure")
        return

    pts = []
    for tag, label in RUNGS:
        # fixed-compute ladder rungs only: epoch probes and the 4,000-step
        # base run are separate comparisons, not points on the hours curve.
        if tag in runs and tag in ("h7", "h20", "h40", "rel40"):
            v = runs[tag][0]
            pts.append((v["hours"], v["anchor_placeholder"]["wer"], label))
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="#1f4e79", lw=1.8, ms=6)
    for x, y, label in pts:
        ax.annotate(f"{label}\n{y:.1f}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=7.5)
    if teacher and "anchor_greedy_auto" in teacher["evals"]:
        t = teacher["evals"]["anchor_greedy_auto"]["wer"]
        ax.axhline(t, color="#b5651d", ls="--", lw=1.2)
        ax.annotate(f"teacher {t:.1f}", (pts[-1][0], t), textcoords="offset points",
                    xytext=(-4, 5), ha="right", fontsize=8, color="#b5651d")
    ax.set_xlabel("unique training hours")
    ax.set_ylabel("anchor dev WER (%)")
    ax.set_title("WER vs unique hours at fixed compute", loc="left", fontsize=10)
    ax.grid(color="#e6ebf0", lw=0.7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG, dpi=160)
    print(f"wrote {FIG}")


if __name__ == "__main__":
    random.seed(0)
    main()
