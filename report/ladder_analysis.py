"""Turn ladder + teacher kernel outputs into paper tables and a figure.

Reads the JSON that the Kaggle kernels write:
  logs/ladder/*/ladder_results.json
  logs/ladder/*/teacher_results.json
  logs/ladder/*/utt_*.json          (per-utterance hypotheses)

Writes:
  logs/ladder_tables.md
  report/figures/ladder_curve.png   (if matplotlib is available)

Every rung is scored on the same anchor clips in the same order, so rung-to-rung
comparisons use a PAIRED bootstrap over utterances. NCHLT is additionally clustered
by speaker, because its 2,889 clips come from only 8 speakers.
"""
import json
import random
import sys
from pathlib import Path

import jiwer

BASE = Path(r"C:\Users\HP\Downloads\dev\research\yapper")
LADDER = BASE / "logs" / "ladder"
OUT_MD = BASE / "logs" / "ladder_tables.md"
FIG = BASE / "report" / "figures" / "ladder_curve.png"

RUNGS = [("h7", 7.64), ("h20", 20.0), ("h40", 40.0), ("rel40", 40.0),
         ("h40-base", 40.0)]


def load_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception as e:
        print(f"  skip {p}: {e}")
        return None


def utt(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def wer(refs, hyps):
    return 100.0 * jiwer.wer(refs, hyps)


def paired_bootstrap(a, b, n=2000, seed=0, clusters=None):
    """95% CI for WER(a) - WER(b), resampling utterances (optionally by cluster)."""
    assert len(a) == len(b), "paired comparison needs aligned hypotheses"
    rng = random.Random(seed)
    idx_all = list(range(len(a)))
    if clusters:
        uniq = sorted(set(clusters))
        buckets = {g: [i for i in idx_all if clusters[i] == g] for g in uniq}
    else:
        uniq = None
    diffs = []
    for _ in range(n):
        if clusters:
            pick = [rng.choice(uniq) for _ in uniq]
            idx = [i for g in pick for i in buckets[g]]
        else:
            idx = [rng.randrange(len(a)) for _ in range(len(a))]
        ra = [a[i]["ref"] for i in idx]
        ha = [a[i]["hyp"] for i in idx]
        hb = [b[i]["hyp"] for i in idx]
        try:
            diffs.append(wer(ra, ha) - wer(ra, hb))
        except Exception:
            pass
    if not diffs:
        return None
    diffs.sort()
    return [round(diffs[int(0.025 * len(diffs))], 2),
            round(diffs[int(0.975 * len(diffs))], 2)]


def fmt_ci(ci):
    return f"{ci[0]:+.2f} to {ci[1]:+.2f}" if ci else "n/a"


def main():
    lines = []
    add = lines.append

    # ---------- teacher ----------
    teacher = None
    for p in sorted(LADDER.glob("*/teacher_results.json")):
        teacher = load_json(p)
        if teacher:
            add(f"_teacher source: {p.relative_to(BASE)}_\n")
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
        # per-speaker breakdown of the external test
        for k, e in teacher["evals"].items():
            if not k.startswith("nchlt"):
                continue
            f = LADDER / "teacher" / f"utt_teacher_{k}.json"
            u = utt(f)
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

    # ---------- ladder ----------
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

    add("## Data ladder (whisper-small, 1,000 steps, effective batch 16)\n")
    add("| rung | clips | hours | speakers | scripted | epochs | anchor WER | CER | anchor 95% CI | NCHLT WER | NCHLT 95% CI |")
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    meta = {}
    for tag, t in RUNGS:
        if tag not in runs:
            continue
        v, d = runs[tag]
        a, n = v["anchor_placeholder"], v.get("nchlt", {})
        meta[tag] = (v, d)
        add(f"| {tag} | {v['clips']} | {v['hours']:.2f} | {v['speakers']} | "
            f"{v['scripted_pct']:.1f}% | {v['epochs']:.2f} | {a['wer']:.2f} | "
            f"{a['cer']:.2f} | {a['ci95'][0]:.2f}-{a['ci95'][1]:.2f} | "
            f"{n.get('wer', float('nan')):.2f} | "
            f"{(str(n.get('ci95')[0]) + '-' + str(n.get('ci95')[1])) if n else 'n/a'} |")
    add("")

    # ---------- paired deltas ----------
    def get_utt(tag, key):
        v, d = meta[tag]
        f = v.get(key, {}).get("utt_file")
        return utt(d / f) if f else None

    pairs = [("h7", "h20"), ("h20", "h40"), ("h7", "h40")]
    add("## Paired rung deltas (same clips, same order)\n")
    add("| comparison | test | delta WER (A - B) | 95% CI | reading |")
    add("|---|---|---|---|---|")
    for a_tag, b_tag in pairs:
        if a_tag not in meta or b_tag not in meta:
            continue
        for key, label, clustered in [("anchor_placeholder", "anchor", False),
                                      ("nchlt", "nchlt", True)]:
            ua = get_utt(a_tag, key)
            ub = get_utt(b_tag, key)
            if not ua or not ub:
                continue
            clusters = [u["speaker"] for u in ua] if clustered else None
            d = wer([u["ref"] for u in ua], [u["hyp"] for u in ua]) - \
                wer([u["ref"] for u in ub], [u["hyp"] for u in ub])
            ci = paired_bootstrap(ua, ub, clusters=clusters)
            sig = "clear" if ci and (ci[0] > 0 or ci[1] < 0) else "not distinguishable"
            add(f"| {a_tag} vs {b_tag} | {label} | {d:+.2f} | {fmt_ci(ci)} | {sig} |")
    add("")

    # ---------- base probe ----------
    if "h40-base" in meta and "h40" in meta:
        a = meta["h40-base"][0]["anchor_placeholder"]
        s = meta["h40"][0]["anchor_placeholder"]
        add("## Capacity probe at 40 h\n")
        add(f"| model | anchor WER | NCHLT WER | params |")
        add("|---|---|---|---|")
        for tag in ("h40", "h40-base"):
            v = meta[tag][0]
            add(f"| {v['model_id']} | {v['anchor_placeholder']['wer']:.2f} | "
                f"{v.get('nchlt', {}).get('wer', float('nan')):.2f} | "
                f"{v['params_m']:.1f} M |")
        add("")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")

    # ---------- figure ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"no matplotlib ({e}); skipping figure")
        return
    pts = []
    for tag, t in RUNGS:
        if tag in meta and tag != "h40-base":
            v = meta[tag][0]
            pts.append((v["hours"], v["anchor_placeholder"]["wer"], tag))
    if len(pts) >= 2:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, "o-", color="#1f4e79", lw=1.8, ms=6)
        for x, y, t in pts:
            ax.annotate(t, (x, y), textcoords="offset points", xytext=(0, 8),
                        ha="center", fontsize=8)
        if teacher:
            for k in ("anchor_greedy_auto", "anchor_greedy_placeholder"):
                if k in teacher["evals"]:
                    ax.axhline(teacher["evals"][k]["wer"], color="#b5651d",
                               ls="--", lw=1.2)
                    ax.annotate("teacher", (xs[0], teacher["evals"][k]["wer"]),
                                textcoords="offset points", xytext=(2, 4),
                                fontsize=8, color="#b5651d")
                    break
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
    main()
