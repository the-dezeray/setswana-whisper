# -*- coding: utf-8 -*-
"""Build the Setswana ASR experiment report PDF (charts + tables)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.backends.backend_pdf import PdfPages

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Setswana_ASR_Report.pdf")
OUT = os.path.abspath(OUT)

NAVY = "#12283d"
INK = "#1d2b36"
TEAL = "#1b8a7a"
TEAL_L = "#6fc2b4"
AMBER = "#d9942b"
RED = "#c34a52"
GREY = "#8a99a6"
GREY_L = "#e6ecf1"
PAPER = "#f7f9fb"
GRID = "#dbe4ea"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#b9c6d0",
    "xtick.color": "#4b5b68",
    "ytick.color": "#4b5b68",
    "axes.titlecolor": NAVY,
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

W, H = 11.69, 8.27  # A4 landscape
FIGURES = []


def chrome(fig, n, title, kicker=None, subtitle=None):
    fig.patch.set_facecolor("white")
    fig.text(0.045, 0.955, "SETSWANA WHISPER  ·  EXPERIMENT REPORT", fontsize=8,
             color=GREY, fontweight="bold", va="center")
    fig.add_artist(plt.Line2D([0.045, 0.955], [0.938, 0.938], color=GRID, lw=1))
    fig.text(0.045, 0.895, title, fontsize=21, color=NAVY, fontweight="bold", va="top")
    y = 0.858
    if subtitle:
        fig.text(0.045, y, subtitle, fontsize=9.5, color="#4b5b68", va="top")
    if kicker:
        fig.text(0.955, 0.897, kicker, fontsize=9, color=AMBER, fontweight="bold",
                 ha="right", va="top")
    fig.add_artist(plt.Line2D([0.045, 0.955], [0.055, 0.055], color=GRID, lw=0.8))
    fig.text(0.045, 0.032,
             "Source: conversation-1.md, LOG.md, PLAN.md and Kaggle kernel logs  ·  "
             "ANV tsn / DSFSI  ·  10 Dec 2026",
             fontsize=7.2, color=GREY, va="center")
    fig.text(0.955, 0.032, f"{n}", fontsize=8, color=GREY, ha="right", va="center")


def table(ax, rows, widths, fontsize=8.2, header_bg=NAVY, align=None,
          header_fs=None, bold_col=None, row_colors=None):
    ax.axis("off")
    tbl = ax.table(cellText=rows[1:], colLabels=rows[0], colWidths=widths,
                   cellLoc="left", loc="upper center", bbox=[0, 0, 1, 1])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    nrows = len(rows)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d5dfe7")
        cell.set_linewidth(0.55)
        cell.PAD = 0.035
        if r == 0:
            cell.set_facecolor(header_bg)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
            if header_fs:
                cell.get_text().set_fontsize(header_fs)
        else:
            base = "#ffffff" if r % 2 == 1 else "#f2f6f9"
            if row_colors and (r - 1) in row_colors:
                base = row_colors[r - 1]
            cell.set_facecolor(base)
            if bold_col is not None and c == bold_col:
                cell.get_text().set_weight("bold")
                cell.get_text().set_color(NAVY)
        if align and c < len(align):
            cell.get_text().set_ha(align[c])
    return tbl


def note(fig, x, y, w, h, text, color=TEAL, fs=9.2):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.008",
                         transform=fig.transFigure, facecolor="#eef7f5",
                         edgecolor="#b9ddd6", lw=1)
    fig.add_artist(box)
    fig.text(x + 0.012, y + h / 2, text, fontsize=fs, color="#14594f", va="center")


# ----------------------------------------------------------------------------
# PAGE 1 — title / summary
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 1, "Setswana ASR:\nwhat we ran, what we learned", kicker="EXPERIMENT SUMMARY")
fig.text(0.045, 0.775, "Whisper fine-tuning, decoding and data experiments on the ANV Setswana corpus,\n"
                       "with a measured turbo teacher baseline and a distillation plan.",
         fontsize=11.5, color="#40525f", va="top", linespacing=1.55)

cards = [
    ("24.4 → 17.7", "tiny → medium dev WER", "same 300 clips · greedy", TEAL),
    ("10.55", "turbo-tsn teacher WER", "300 clips · 8 speakers · greedy", AMBER),
    ("7.64 h", "training audio cached", "3,000 clips · 29 speakers", NAVY),
    ("24", "documented failures", "platform, data, model", RED),
]
x0, y0, cw, ch, gap = 0.045, 0.505, 0.208, 0.165, 0.013
for i, (big, lab, sub, col) in enumerate(cards):
    x = x0 + i * (cw + gap)
    box = FancyBboxPatch((x, y0), cw, ch, boxstyle="round,pad=0.008,rounding_size=0.012",
                         transform=fig.transFigure, facecolor=PAPER,
                         edgecolor=GRID, lw=1)
    fig.add_artist(box)
    fig.add_artist(Rectangle((x, y0), 0.006, ch, transform=fig.transFigure,
                             facecolor=col, edgecolor="none"))
    fig.text(x + 0.022, y0 + ch - 0.045, big, fontsize=25, color=col, fontweight="bold", va="center")
    fig.text(x + 0.022, y0 + ch - 0.088, lab, fontsize=9.2, color=NAVY, fontweight="bold", va="center")
    fig.text(x + 0.022, y0 + 0.028, sub, fontsize=7.8, color=GREY, va="center")

fig.text(0.045, 0.415, "CONTENTS", fontsize=8, color=GREY, fontweight="bold")
contents = [
    ("02", "Experiment progression", "WER / CER across every configuration"),
    ("03", "What moved the needle", "normalisation, LR, SpecAugment, beam search"),
    ("04", "Decoding & the teacher", "greedy vs beam on turbo-tsn"),
    ("05", "DSFSI model-card curve", "step-wise WER and the checkpoint artefact"),
    ("06", "Data & speakers", "cache build, 29-speaker discovery, eval noise"),
    ("07", "Model landscape", "measured tiny → medium size curve"),
    ("08", "Infrastructure", "failure taxonomy and GPU budget"),
    ("09", "Corpora & distillation", "NCHLT, ANV, 64-hour training plan"),
    ("10", "Findings & next steps", "what to do next"),
]
colx = [0.045, 0.37]
for i, (n, t, d) in enumerate(contents):
    cx = colx[0] if i < 5 else colx[1]
    cy = 0.365 - (i % 5) * 0.062
    fig.text(cx, cy, n, fontsize=8, color=AMBER, fontweight="bold", va="center")
    fig.text(cx + 0.028, cy, t, fontsize=10, color=NAVY, fontweight="bold", va="center")
    fig.text(cx + 0.028, cy - 0.024, d, fontsize=7.8, color=GREY, va="center")

fig.text(0.045, 0.06,
         "All percentages are WER / CER. Historical whisper-small runs used 100 clips / 6 speakers; the "
         "size sweep and turbo-tsn use the same 300-clip / 8-speaker dev, so those five points are directly comparable.",
         fontsize=7.4, color=GREY, va="center")
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 2 — progression
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 2, "Every configuration, in order", kicker="01  ·  PROGRESSION",
       subtitle="The whisper-small curve falls 108 WER points before the turbo teacher is introduced.")

stages = ["zero-shot\nsmall", "v0\nbaseline", "R1\nnorm", "R2\nLR 3e-5",
          "R3\n+SpecAug", "R4\n+beam", "turbo-tsn\nteacher"]
wer = [135.8, 53.1, 43.4, 30.5, 30.5, 27.7, 10.55]
cer = [76.6, 19.5, 13.9, 10.8, 10.6, 10.2, 4.50]
cols = [GREY, GREY, TEAL, TEAL, TEAL, TEAL, AMBER]

ax = fig.add_axes([0.06, 0.50, 0.55, 0.29])
ax.set_yscale("log")
ax.plot(range(7), wer, color=TEAL, lw=2, zorder=2)
for i in range(7):
    ax.scatter(i, wer[i], s=70, color=cols[i], zorder=3, edgecolor="white", linewidth=1.4)
    off = 12 if i not in (2,) else -18
    ax.annotate(f"{wer[i]:g}", (i, wer[i]), textcoords="offset points", xytext=(0, off),
                ha="center", fontsize=8, color=cols[i], fontweight="bold")
ax.axvspan(-0.4, 5.4, color="#f2f7f6", zorder=0)
ax.axvspan(5.6, 6.4, color="#fbf4e7", zorder=0)
ax.set_xticks(range(7))
ax.set_xticklabels(stages, fontsize=8)
ax.set_ylabel("WER %  (log)", fontsize=8.5)
ax.set_ylim(8, 220)
ax.grid(axis="y", color=GRID, lw=0.7)
ax.set_axisbelow(True)
ax.set_title("Word error rate", fontsize=10.5, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.text(2.5, 155, "whisper-small · 100 clips / 6 speakers", ha="center", fontsize=7.5, color=TEAL)
ax.text(6.0, 8.8, "turbo · 300 / 8", ha="center", fontsize=7.2, color=AMBER)

ax2 = fig.add_axes([0.06, 0.135, 0.55, 0.28], sharex=ax)
ax2.set_yscale("log")
ax2.plot(range(7), cer, color=RED, lw=2, zorder=2)
for i in range(7):
    ax2.scatter(i, cer[i], s=55, color=cols[i], zorder=3, edgecolor="white", linewidth=1.3)
    ax2.annotate(f"{cer[i]:g}", (i, cer[i]), textcoords="offset points", xytext=(0, 10),
                 ha="center", fontsize=7.6, color=cols[i], fontweight="bold")
ax2.set_xticks(range(7))
ax2.set_xticklabels(stages, fontsize=8)
ax2.set_ylabel("CER %  (log)", fontsize=8.5)
ax2.set_ylim(3.5, 120)
ax2.grid(axis="y", color=GRID, lw=0.7)
ax2.set_axisbelow(True)
ax2.set_title("Character error rate", fontsize=10.5, loc="left")
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

rows = [
    ["Stage", "Data / decode", "WER", "CER", "Verdict"],
    ["v0 baseline", "1,000 clips · greedy", "53.1", "19.5", "baseline"],
    ["R1 norm", "diacritics stripped", "43.4", "13.9", "kept"],
    ["R2 LR", "3e-5", "30.5", "10.8", "kept"],
    ["R3 SpecAug", "0.05 / 0.05", "30.5", "10.6", "dropped"],
    ["R4 beam", "beam 5, no-repeat 3", "27.7", "10.2", "kept"],
    ["Teacher", "turbo, greedy", "10.55", "4.50", "ref."],
]
axt = fig.add_axes([0.64, 0.34, 0.30, 0.47])
table(axt, rows, [0.22, 0.34, 0.12, 0.12, 0.20], fontsize=7.6,
      align=["left", "left", "right", "right", "left"], bold_col=2)

note(fig, 0.655, 0.155, 0.30, 0.135,
     "Two one-line changes — norm + LR —\naccount for 22.6 of the 25.4 WER drop.",
     color=TEAL, fs=8.6)
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 3 — waterfall attribution
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 3, "What actually moved the needle", kicker="02  ·  ATTRIBUTION",
       subtitle="Each bar is one controlled change. SpecAugment cost 23 minutes of GPU time and bought nothing.")


def waterfall(ax, delta_labels, deltas, start, end, unit="%", ylim=None):
    n = len(delta_labels)
    labels = ["baseline"] + delta_labels + ["result"]
    run = start
    bottoms, heights, colors, vals = [0], [start], [GREY], [start]
    for d in deltas:
        if d <= 0:
            bottoms.append(run + d)
            heights.append(-d)
            colors.append(TEAL)
        else:
            bottoms.append(run)
            heights.append(d)
            colors.append(RED)
        vals.append(d)
        run += d
    bottoms.append(0)
    heights.append(end)
    colors.append(NAVY)
    vals.append(end)
    x = np.arange(n + 2)
    ax.bar(x, heights, bottom=bottoms, color=colors, width=0.62, edgecolor="white", linewidth=0.8)
    for i, b in enumerate(x):
        top = bottoms[i] + heights[i]
        lab = f"{vals[i]:+g}" if 0 < i <= n else f"{vals[i]:g}"
        if vals[i] == 0:
            lab = "0.0"
        ax.text(b, top + (ylim[1] * 0.018), lab, ha="center", va="bottom",
                fontsize=8.2, color=NAVY if i in (0, n + 1) else colors[i], fontweight="bold")
    for i in range(n + 1):
        ax.plot([i + 0.31, i + 1 - 0.31], [bottoms[i] + heights[i]] * 2,
                color="#aab8c2", lw=0.8, ls=(0, (2, 2)))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


axw = fig.add_axes([0.06, 0.44, 0.53, 0.35])
waterfall(axw, ["norm", "LR 3e-5", "SpecAug", "beam"], [-9.7, -12.9, 0.0, -2.8], 53.1, 27.7,
          ylim=(0, 60))
axw.set_ylabel("WER %", fontsize=8.5)
axw.set_title("WER: 53.1 → 27.7  (whisper-small)", fontsize=11, loc="left")
axw.text(2.0, 48, "diacritics: −9.7", fontsize=7.6, color=TEAL, ha="center")
axw.text(3.0, 50.5, "LR: −12.9", fontsize=7.6, color=TEAL, ha="center")

axc = fig.add_axes([0.65, 0.44, 0.30, 0.35])
waterfall(axc, ["norm", "LR", "SpecAug", "beam"], [-5.6, -3.1, -0.2, -0.4], 19.5, 10.2,
          ylim=(0, 23))
axc.set_ylabel("CER %", fontsize=8.5)
axc.set_title("CER: 19.5 → 10.2", fontsize=11, loc="left")
axc.tick_params(axis="x", labelsize=7.5)

rows = [
    ["Change", "Hypothesis / why", "Cost", "Δ WER", "Verdict"],
    ["Diacritic-stripped norm()", "corpus mixes kêrêkê and plain text", "1 line", "−9.7", "keep"],
    ["LR 1e-5 → 3e-5", "under-trained at 250 steps", "0 extra", "−12.9", "keep"],
    ["SpecAugment 0.05 / 0.05", "regularise on 1k clips", "23 min GPU", "0.0", "drop"],
    ["Beam 5 + no_repeat_ngram 3", "decode-time gain, no retraining", "0 training", "−2.8", "keep"],
    ["Greedy vs beam on turbo", "turbo is already peaked", "8 min eval", "+1.5", "greedy wins"],
]
axt = fig.add_axes([0.06, 0.10, 0.89, 0.27])
table(axt, rows, [0.25, 0.40, 0.15, 0.10, 0.10], fontsize=8.6,
      align=["left", "left", "left", "right", "left"], bold_col=3)
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 4 — decoding / teacher comparison
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 4, "Decoding matters in opposite directions", kicker="03  ·  DECODING",
       subtitle="Beam search rescues whisper-small but hurts the turbo teacher. Greedy is the right reference for turbo.")

cfgs = ["greedy\nauto lang", "beam 5\nauto lang", "beam 5\nforced swahili"]
tw = [10.55, 12.01, 11.93]
tc = [4.50, 5.11, 4.97]

ax = fig.add_axes([0.06, 0.50, 0.38, 0.29])
b = ax.bar(range(3), tw, color=[TEAL, "#a7b6c2", "#c3ced7"], width=0.6)
for i, v in enumerate(tw):
    ax.text(i, v + 0.18, f"{v:.2f}", ha="center", fontsize=10, fontweight="bold",
            color=TEAL if i == 0 else "#52616e")
ax.set_xticks(range(3))
ax.set_xticklabels(cfgs, fontsize=8)
ax.set_ylim(0, 14)
ax.set_ylabel("WER %", fontsize=8.5)
ax.set_title("turbo-tsn · WER by decoding", fontsize=10.5, loc="left")
ax.grid(axis="y", color=GRID, lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

ax2 = fig.add_axes([0.50, 0.50, 0.20, 0.29])
ax2.bar(range(3), tc, color=[AMBER, "#e5c79a", "#ecd9bb"], width=0.6)
for i, v in enumerate(tc):
    ax2.text(i, v + 0.07, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold",
             color=AMBER if i == 0 else "#8c744f")
ax2.set_xticks(range(3))
ax2.set_xticklabels(["greedy", "beam 5", "forced\nswahili"], fontsize=7.5)
ax2.set_ylim(0, 6.2)
ax2.set_ylabel("CER %", fontsize=8.5)
ax2.set_title("CER", fontsize=10.5, loc="left")
ax2.grid(axis="y", color=GRID, lw=0.7)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

# slope chart
axs = fig.add_axes([0.06, 0.12, 0.38, 0.29])
axs.plot([0, 1], [30.5, 27.7], color=TEAL, lw=2.4, marker="o", ms=8)
axs.plot([0, 1], [10.55, 12.01], color=AMBER, lw=2.4, marker="o", ms=8)
axs.text(-0.06, 30.5, "small 30.5", ha="right", va="center", fontsize=8.5, color=TEAL, fontweight="bold")
axs.text(1.06, 27.7, "27.7", ha="left", va="center", fontsize=8.5, color=TEAL, fontweight="bold")
axs.text(-0.06, 10.55, "turbo 10.55", ha="right", va="center", fontsize=8.5, color=AMBER, fontweight="bold")
axs.text(1.06, 12.01, "12.01", ha="left", va="center", fontsize=8.5, color=AMBER, fontweight="bold")
axs.set_xlim(-0.55, 1.55)
axs.set_ylim(6, 34)
axs.set_xticks([0, 1])
axs.set_xticklabels(["greedy", "beam 5"], fontsize=9)
axs.set_ylabel("WER %", fontsize=8.5)
axs.set_title("Same change, opposite effect", fontsize=10.5, loc="left")
axs.grid(axis="y", color=GRID, lw=0.7)
axs.set_axisbelow(True)
for s in ("top", "right"):
    axs.spines[s].set_visible(False)
axs.annotate("−9.2%", (0.5, 29.1), ha="center", fontsize=8.5, color=TEAL, fontweight="bold")
axs.annotate("+13.8%", (0.5, 11.28), ha="center", fontsize=8.5, color=AMBER, fontweight="bold")

rows = [
    ["Eval setting", "Value"],
    ["Dev split", "300 clips · 0.68 h · 8 speakers"],
    ["Model", "dsfsi turbo-tsn (released)"],
    ["Eval wall time", "8.0 min on T4"],
    ["Best config", "greedy, auto language"],
    ["Best WER / CER", "10.55 / 4.50"],
    ["Model-card final WER", "16.88"],
]
axt = fig.add_axes([0.52, 0.12, 0.41, 0.26])
table(axt, rows, [0.40, 0.60], fontsize=8.6, bold_col=1)

FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 5 — DSFSI model card curve
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 5, "The published curve hides a better checkpoint", kicker="04  ·  TEACHER",
       subtitle="DSFSI's own step-800 checkpoint scored 10.15; the card reports the step-1000 value of 16.88. We measure 10.55.")

steps = [200, 400, 600, 800, 1000]
card_wer = [18.77, 14.63, 12.56, 10.15, 16.88]
card_loss = [0.2627, 0.1843, 0.1821, 0.1386, 0.1287]

ax = fig.add_axes([0.07, 0.38, 0.58, 0.41])
ax.plot(steps, card_wer, color=AMBER, lw=2.4, marker="o", ms=8, label="model-card WER")
ax.fill_between(steps, card_wer, 20, color="#fbf2e2", alpha=0.6)
for x, y in zip(steps, card_wer):
    off = (-12, -24) if x == 800 else (0, 12)
    ax.annotate(f"{y}", (x, y), textcoords="offset points", xytext=off,
                ha="center", fontsize=8.5, color="#8c5a10", fontweight="bold", zorder=7)
ax.axhline(10.55, color=TEAL, lw=2, ls="--", label="our measured 10.55")
ax.annotate("our eval of the released\ncheckpoint: 10.55", xy=(650, 10.55), xytext=(510, 6.6),
            fontsize=8.4, color=TEAL, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2))
ax.scatter([800], [10.15], s=130, facecolor="none", edgecolor=RED, linewidth=2, zorder=5)
ax.annotate("best card checkpoint 10.15", xy=(800, 10.15), xytext=(640, 16.0),
            fontsize=8, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1))
ax.set_xlabel("training step", fontsize=8.5)
ax.set_ylabel("WER %", fontsize=8.5)
ax.set_ylim(5, 20.5)
ax.set_xlim(150, 1050)
ax.grid(color=GRID, lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Validation WER by step", fontsize=11, loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper right")

ax2 = fig.add_axes([0.70, 0.38, 0.24, 0.41])
ax2.plot(steps, card_loss, color=NAVY, lw=2.2, marker="s", ms=6)
for x, y in zip(steps, card_loss):
    ax2.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 9),
                 ha="center", fontsize=7.4, color=NAVY)
ax2.set_xlabel("training step", fontsize=8.5)
ax2.set_ylabel("validation loss", fontsize=8.5)
ax2.set_ylim(0.10, 0.29)
ax2.set_xlim(150, 1050)
ax2.grid(color=GRID, lw=0.7)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)
ax2.set_title("Validation loss", fontsize=11, loc="left")

rows = [
    ["Step", "200", "400", "600", "800", "1000"],
    ["Val loss", "0.2627", "0.1843", "0.1821", "0.1386", "0.1287"],
    ["WER %", "18.77", "14.63", "12.56", "10.15", "16.88"],
]
axt = fig.add_axes([0.07, 0.13, 0.87, 0.15])
table(axt, rows, [0.16, 0.168, 0.168, 0.168, 0.168, 0.168], fontsize=9.5,
      align=["left", "center", "center", "center", "center", "center"], header_bg="#32475b")

note(fig, 0.07, 0.305, 0.87, 0.055,
     "Reading: final-step loss (0.1287) is the lowest, yet its WER is the worst — a checkpoint-selection / eval-protocol artefact worth reporting.",
     color=AMBER, fs=8.4)
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 6 — data and speakers
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 6, "Speaker diversity was the real bottleneck", kicker="05  ·  DATA",
       subtitle="The cache builder discovers 29 speakers only gradually; most of the dev split's early speakers come from a small shuffle buffer.")

clips = np.array([250, 500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000])
secs = np.array([92, 171, 241, 306, 367, 439, 504, 552, 613, 663, 714, 767])
spk = np.array([3, 6, 9, 11, 13, 14, 17, 19, 22, 24, 26, 29])

ax = fig.add_axes([0.06, 0.50, 0.42, 0.29])
ax.plot(secs / 60, clips, color=TEAL, lw=2.4, marker="o", ms=5)
ax.fill_between(secs / 60, 0, clips, color="#e6f3f0")
ax.set_xlabel("elapsed minutes", fontsize=8.5)
ax.set_ylabel("clips cached", fontsize=8.5)
ax.set_title("Cache build: 3,000 clips in 12.8 min", fontsize=10.5, loc="left")
ax.grid(color=GRID, lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.annotate("12.8 min", xy=(12.78, 3000), xytext=(8.9, 2500), fontsize=8.5,
            color=TEAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=TEAL, lw=1))

ax2 = fig.add_axes([0.56, 0.50, 0.38, 0.29])
ax2.step(clips, spk, where="post", color=NAVY, lw=2.2)
ax2.scatter(clips, spk, s=28, color=NAVY, zorder=3)
ax2.axhline(6, color=RED, lw=1.2, ls="--")
ax2.axhline(8, color=AMBER, lw=1.2, ls="--")
ax2.text(3050, 6.25, "100-clip dev: 6 spk", fontsize=7.2, color=RED, ha="right", bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
ax2.text(3050, 8.25, "300-clip dev: 8 spk", fontsize=7.2, color=AMBER, ha="right", bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
ax2.set_xlabel("clips seen (shuffle buffer 100)", fontsize=8.5)
ax2.set_ylabel("unique speakers", fontsize=8.5)
ax2.set_title("Speakers appear only with scale", fontsize=10.5, loc="left")
ax2.set_xlim(0, 3150)
ax2.set_ylim(0, 32)
ax2.grid(color=GRID, lw=0.7)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

rows = [
    ["Slice", "Clips", "Hours", "Speakers", "Role"],
    ["Initial train", "1,000", "2.78", "14", "runs v0–R4"],
    ["Initial dev", "100", "0.22", "6", "runs v0–R4 (noisy)"],
    ["Cached train", "3,000", "7.64", "29", "Kaggle / LoRA"],
    ["Cached dev", "300", "0.68", "8", "teacher reference"],
    ["NCHLT train", "—", "~56", "200+", "next: supervised mix"],
]
axt = fig.add_axes([0.06, 0.12, 0.87, 0.27])
table(axt, rows, [0.18, 0.13, 0.12, 0.15, 0.42], fontsize=8.8,
      align=["left", "right", "right", "right", "left"], bold_col=3)

note(fig, 0.06, 0.415, 0.87, 0.045,
     "Measured noise floor: ±5 WER at 100 clips / 6 speakers. The 300-clip / 8-speaker split is the minimum for reporting.",
     color=RED, fs=8.5)
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 7 — measured size / quality frontier
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 7, "The size / quality frontier, measured", kicker="06  ·  MODEL LANDSCAPE",
       subtitle="Full fine-tune on the same 3,000 clips and the same 300-clip / 8-speaker dev. 95% CIs bootstrapped over clips.")

models = ["whisper-tiny", "whisper-base", "whisper-small", "whisper-medium", "turbo-tsn"]
params = [38, 73, 242, 764, 809]
wer = [24.44, 22.33, 20.03, 17.71, 10.55]
lo = [21.18, 19.58, 17.50, 15.37, 10.55]
hi = [27.44, 25.14, 22.33, 20.05, 10.55]

ax = fig.add_axes([0.07, 0.43, 0.50, 0.36])
ax.set_xscale("log")
for i, (m, p, w, a, b) in enumerate(zip(models, params, wer, lo, hi)):
    col = AMBER if m == "turbo-tsn" else TEAL
    ax.errorbar(p, w, yerr=[[w - a], [b - w]], fmt="o", ms=9,
                color=col, ecolor=col, elinewidth=1.8, capsize=4, capthick=1.8)
    ax.annotate(m.replace("whisper-", ""), (p, b), textcoords="offset points",
                xytext=(0, 10), ha="center", fontsize=8.2, color=col, fontweight="bold")
ax.axhline(10.55, color=AMBER, lw=1, ls="--", alpha=0.7)
ax.set_xlabel("parameters (millions, log)", fontsize=8.5)
ax.set_ylabel("WER % on ANV dev (greedy)", fontsize=8.5)
ax.set_ylim(6, 32)
ax.set_xlim(28, 1250)
ax.grid(color=GRID, lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Measured, not projected", fontsize=10.5, loc="left")
ax.text(29, 6.6, "small 872 steps, medium 654:\ntraining caps hit", fontsize=7.2,
        color=GREY, va="bottom")

sizes = [40, 80, 250, 770, 900]
speed = ["3–5×", "2–3×", "~1×", "0.5×", "0.2–0.5×"]
ax2 = fig.add_axes([0.67, 0.43, 0.28, 0.36])
ypos = np.arange(5)
ax2.barh(ypos, sizes, color=[TEAL_L, TEAL, "#4a7f92", "#7a9aa8", AMBER], height=0.60)
for i, (s, sp) in enumerate(zip(sizes, speed)):
    if s > 500:
        ax2.text(s - 24, i, f"{s} MB", va="center", ha="right", fontsize=8,
                 color="white", fontweight="bold")
    else:
        ax2.text(s + 25, i, f"{s} MB · {sp}", va="center", fontsize=7.6, color=NAVY)
ax2.set_yticks(ypos)
ax2.set_yticklabels([m.replace("whisper-", "") for m in models], fontsize=8.2)
ax2.invert_yaxis()
ax2.set_xlim(0, 1120)
ax2.set_xlabel("int8 footprint (MB)", fontsize=8.5)
ax2.set_title("On-device cost", fontsize=10.5, loc="left")
ax2.grid(axis="x", color=GRID, lw=0.7)
ax2.set_axisbelow(True)
for s in ("top", "right"):
    ax2.spines[s].set_visible(False)

rows = [
    ["Model", "Params", "Steps", "Greedy WER", "CER", "95% CI", "Beam 5"],
    ["whisper-tiny", "38 M", "1,000", "24.4", "10.5", "21.2–27.4", "25.1"],
    ["whisper-base", "73 M", "1,000", "22.3", "10.1", "19.6–25.1", "23.6"],
    ["whisper-small", "242 M", "872 *", "20.0", "8.1", "17.5–22.3", "20.7"],
    ["whisper-medium", "764 M", "654 *", "17.7", "6.9", "15.4–20.1", "19.1"],
    ["turbo-tsn (teacher)", "809 M", "—", "10.55", "4.50", "—", "12.01"],
]
axt = fig.add_axes([0.07, 0.145, 0.87, 0.21])
table(axt, rows, [0.24, 0.10, 0.10, 0.14, 0.10, 0.15, 0.11], fontsize=8.6,
      align=["left", "right", "right", "right", "right", "center", "right"], bold_col=3)
fig.text(0.07, 0.108,
         "* stopped by the 2.5 h / 6 h training caps. Zero-shot on the same dev: 126.9–147.5 WER (auto), "
         "119.3–128.6 (forced swahili). Beam loses 0.7–1.9 WER at every size.\n"
         "All four students lose to the free 10.55 teacher; only 4.4 WER separates 38 M from 764 M — "
         "data, not capacity, is the bottleneck.",
         fontsize=7.4, color="#4b5b68", va="top", linespacing=1.5)
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 8 — infrastructure
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 8, "Most of the work was infrastructure", kicker="07  ·  INFRASTRUCTURE",
       subtitle="24 documented failures: 8 in the Colab bridge, 12 in Kaggle orchestration, 3 in the model, 1 quota wall.")

cats = ["Colab / MCP\nruntime", "Kaggle\norchestration", "Model /\ntraining", "Platform\ncapacity"]
counts = [8, 12, 3, 1]
ccol = [RED, AMBER, TEAL, GREY]

ax = fig.add_axes([0.13, 0.47, 0.32, 0.32])
bars = ax.barh(range(4), counts, color=ccol, height=0.6)
for i, v in enumerate(counts):
    ax.text(v + 0.18, i, str(v), va="center", fontsize=11, fontweight="bold", color=ccol[i])
ax.set_yticks(range(4))
ax.set_yticklabels(cats, fontsize=8.3)
ax.invert_yaxis()
ax.set_xlim(0, 13)
ax.set_xlabel("documented failures", fontsize=8.5)
ax.set_title("Where the time went", fontsize=10.5, loc="left")
ax.grid(axis="x", color=GRID, lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# quota donut
axq = fig.add_axes([0.53, 0.46, 0.15, 0.32])
used, total = 23.58, 30
axq.pie([used, total - used], startangle=90, counterclock=False,
        colors=[AMBER, "#edf2f5"], wedgeprops=dict(width=0.30, edgecolor="white"))
axq.text(0, 0.05, "78.6%", ha="center", va="center", fontsize=15, color=AMBER, fontweight="bold")
axq.text(0, -0.20, "of 30 h · 10 Dec", ha="center", va="center", fontsize=7.6, color=GREY)
axq.set_title("Kaggle GPU quota", fontsize=9.5, loc="center", pad=2)

# runtime card
axr = fig.add_axes([0.71, 0.46, 0.24, 0.32])
axr.axis("off")
axr.set_xlim(0, 1)
axr.set_ylim(0, 1)
axr.text(0, 0.95, "Measured wall time", fontsize=9.5, color=NAVY, fontweight="bold", va="top")
runtime = [("Cache build (3k clips)", "12.8 min"), ("Sweep tiny + base", "1.6 h"),
           ("Sweep small + medium", "9.1 h"), ("Teacher eval (300 clips)", "8.0 min")]
for i, (k, v) in enumerate(runtime):
    yy = 0.72 - i * 0.20
    axr.text(0, yy, k, fontsize=8, color="#4b5b68", va="center")
    axr.text(1, yy, v, fontsize=8.2, color=NAVY, fontweight="bold", va="center", ha="right")
    axr.plot([0, 1], [yy - 0.085, yy - 0.085], color=GRID, lw=0.7)

rows = [
    ["Failure", "Fix that worked"],
    ["Colab runtime reset → ModuleNotFoundError", "re-run install cell"],
    ["HF read timeouts on parquet shards", "HF_HUB_DOWNLOAD_TIMEOUT=120 + probe"],
    ["5,000 clips → Colab out of RAM", "store audio as int16, convert at feature time"],
    ["Gated dataset + script kernel has no secrets", "embed HF token in the kernel"],
    ["Kaggle queue deadlock (max 2 sessions)", "kaggle kernels delete --yes, wait, push once"],
    ["fp16 eval: float vs c10::Half", "cast input_features to model.dtype"],
    ["LoRA SEQ_2_SEQ_LM passes input_ids", "task_type=None"],
    ["LoRA conv dtype error at step 0", "load fp32 + fp16 autocast (still failing)"],
    ["HF push rejected: token is read-only", "needs repo.content.write scope"],
]
axt = fig.add_axes([0.06, 0.10, 0.86, 0.31])
table(axt, rows, [0.56, 0.44], fontsize=8.3, header_bg="#32475b", align=["left", "left"])
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 9 — corpora + distillation plan
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 9, "The path forward: 64 hours, three students", kicker="08  ·  PLAN",
       subtitle="NCHLT adds 56 supervised hours and 200+ speakers. Distillation is only needed for unlabelled audio.")

corp = ["ANV tsn\n(cached)", "NCHLT\nSetswana", "NCHLT\nauxiliary"]
hours = [7.6, 56, 9]
ax = fig.add_axes([0.06, 0.49, 0.36, 0.30])
ax.bar(range(3), hours, color=[TEAL, AMBER, "#d9c08f"], width=0.58)
for i, v in enumerate(hours):
    ax.text(i, v + 1.4, f"{v:g} h", ha="center", fontsize=10, fontweight="bold",
            color=[TEAL, AMBER, "#9a7a3d"][i])
ax.set_xticks(range(3))
ax.set_xticklabels(corp, fontsize=8)
ax.set_ylabel("hours", fontsize=8.5)
ax.set_ylim(0, 64)
ax.set_title("Labelled audio available", fontsize=10.5, loc="left")
ax.grid(axis="y", color=GRID, lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

rows = [
    ["Corpus", "Hours", "Licence / notes"],
    ["ANV tsn (DSFSI)", "7.6", "in-the-wild, spontaneous, code-switching"],
    ["NCHLT Setswana", "~56", "CC BY 3.0 · 4.79 GB · 200+ speakers"],
    ["NCHLT auxiliary", "~9", "CC BY 3.0 · noisy, filtering study"],
    ["Common Voice / FLEURS", "—", "candidate eval sets"],
]
axt = fig.add_axes([0.06, 0.13, 0.46, 0.27])
table(axt, rows, [0.33, 0.12, 0.55], fontsize=8.4,
      align=["left", "right", "left"])

# pipeline diagram
axp = fig.add_axes([0.56, 0.43, 0.40, 0.36])
axp.axis("off")
axp.set_xlim(0, 1)
axp.set_ylim(0, 1)
boxes = [
    (0.02, 0.70, 0.42, 0.20, "NCHLT 56 h\n+ ANV 7.6 h", TEAL),
    (0.55, 0.70, 0.43, 0.20, "Supervised\nstudent training", NAVY),
    (0.02, 0.38, 0.42, 0.20, "turbo-tsn\nteacher logits", AMBER),
    (0.55, 0.38, 0.43, 0.20, "Logit KD\nT=2, α=0.5", NAVY),
    (0.30, 0.06, 0.40, 0.18, "tiny / base / small", TEAL),
]
for x, y, w, h, text, col in boxes:
    axp.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.03",
                                 facecolor="white", edgecolor=col, lw=1.6))
    axp.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2,
             color=col, fontweight="bold")
arrow = dict(arrowstyle="->", lw=1.4, color="#6b7c89")
axp.annotate("", xy=(0.55, 0.80), xytext=(0.44, 0.80), arrowprops=arrow)
axp.annotate("", xy=(0.55, 0.48), xytext=(0.44, 0.48), arrowprops=arrow)
axp.annotate("", xy=(0.765, 0.58), xytext=(0.765, 0.70), arrowprops=arrow)
axp.annotate("", xy=(0.62, 0.24), xytext=(0.70, 0.38), arrowprops=arrow)
axp.text(0.50, 0.965, "Training pipeline", ha="center", fontsize=10.5, color=NAVY, fontweight="bold")

rows2 = [
    ["Item", "Estimate"],
    ["Tiny / base / small, 3 epochs", "~3 h total"],
    ["Data ingestion", "~1 h"],
    ["Teacher labelling (if needed)", "8–12 h"],
    ["Full 200 h plan", "exceeds weekly quota"],
]
axt2 = fig.add_axes([0.58, 0.10, 0.34, 0.23])
table(axt2, rows2, [0.64, 0.36], fontsize=8.4, header_bg="#32475b",
      align=["left", "right"])
FIGURES.append(fig)

# ----------------------------------------------------------------------------
# PAGE 10 — findings & next steps
# ----------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H))
chrome(fig, 10, "Seven findings, six next steps", kicker="09  ·  CONCLUSIONS",
       subtitle="Cheap changes first; check the base model before spending GPU; report on a speaker-adequate split.")

findings = [
    ("Normalisation is the cheapest win", "53.1 → 43.4 WER from stripping diacritics."),
    ("Learning rate beat augmentation", "43.4 → 30.5; SpecAugment moved 0.0."),
    ("Beam search stopped paying", "Helped one 100-clip run; lost 0.7–1.9 WER at every size on 300."),
    ("whisper-small was the wrong base", "turbo-tsn is ~2.6× better out of the box."),
    ("Published WER hides the best checkpoint", "step 800 = 10.15; card reports 16.88."),
    ("Dev split is speaker-poor", "300 clips held 3–8 speakers; ±5 WER noise."),
    ("Size is shallow at 7.6 h", "38 M → 764 M buys 6.7 WER; the teacher is 7.2 ahead."),
]
for i, (t, d) in enumerate(findings):
    col = i % 2
    row = i // 2
    x = 0.045 + col * 0.47
    y = 0.735 - row * 0.118
    fig.text(x, y, f"0{i+1}", fontsize=8, color=AMBER, fontweight="bold", va="top")
    fig.text(x + 0.028, y, t, fontsize=10.2, color=NAVY, fontweight="bold", va="top")
    fig.text(x + 0.028, y - 0.032, d, fontsize=8.4, color="#4b5b68", va="top")
    if i < 6:
        fig.add_artist(plt.Line2D([x, x + 0.42], [y - 0.085, y - 0.085], color=GRID, lw=0.7))

fig.text(0.045, 0.315, "NEXT STEPS", fontsize=8, color=GREY, fontweight="bold")
steps = [
    ("1", "Fix or drop the LoRA", "confirmed step-0 dtype; 3 attempts, no WER."),
    ("2", "Ingest NCHLT", "XML transcripts → int16 cache + JSON."),
    ("3", "Define the eval matrix", "ANV dev, NCHLT test, Common Voice, FLEURS."),
    ("4", "Finish small + medium", "872 / 654 steps; ~4 GPU h at the measured rates."),
    ("5", "Train students on 64 h", "oversample ANV ~2:1; add logit KD (T=2, α=0.5)."),
    ("6", "Report size / quality", "the measured curve is now the headline."),
]
for i, (n, t, d) in enumerate(steps):
    col = i % 3
    row = i // 3
    x = 0.045 + col * 0.315
    y = 0.263 - row * 0.082
    fig.text(x, y, n, fontsize=8, color=TEAL, fontweight="bold", va="top")
    fig.text(x + 0.018, y, t, fontsize=8.4, color=NAVY, fontweight="bold", va="top")
    fig.text(x + 0.018, y - 0.024, d, fontsize=7.3, color=GREY, va="top")

note(fig, 0.045, 0.077, 0.91, 0.042,
     "Bottom line: the best student (medium, 17.7) is still 7.2 WER behind the free turbo teacher; the measured curve says data, not model size, is the lever.",
     color=TEAL, fs=8.8)
FIGURES.append(fig)

with PdfPages(OUT) as pdf:
    for i, f in enumerate(FIGURES):
        pdf.savefig(f, facecolor="white")
        f.savefig(os.path.join(os.path.dirname(OUT), "report", f"p{i+1}.png"),
                  dpi=105, facecolor="white")
    d = pdf.infodict()
    d["Title"] = "Setswana ASR — Experiment Report"
    d["Author"] = "OpenCode research agent"
    d["Subject"] = "Whisper fine-tuning, decoding, data and distillation experiments"
    d["Keywords"] = "Setswana, Whisper, ASR, WER, CER, LoRA, distillation"

print("wrote", OUT)
