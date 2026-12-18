"""Figure 3: the comparison a reader should be able to take in at a glance.

Panel (a) puts every model and ablation on one macro-F1 axis together with the
training-free persistence rule, so the paper's central point -- that the free rule sits
above every sequence model -- is visible rather than inferred from a table.
Panel (b) shows where that ordering survives: the Random Forest's margin over persistence
across the eleven robustness evaluations.

Reads only artifacts/. Run with root .venv (numpy + matplotlib, no pandas).
"""
import csv
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PERSISTENCE, MAJORITY = 0.7122, 0.1695
INK, GRID = "#111111", "#D8DCE3"
RF_DARK, RF_MID, SEQ = "#0D366B", "#2A78D6", "#8A94A6"
WIN, LOSS = "#0D366B", "#C2410C"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 7, "axes.linewidth": 0.7,
    "xtick.major.width": 0.7, "ytick.major.width": 0.0,
    "xtick.major.size": 2.5, "text.color": INK,
    "axes.edgecolor": "#555555", "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def read(name):
    with open(f"artifacts/{name}", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


seeds = defaultdict(list)
for r in read("phase6_multiseed_results.csv"):
    seeds[r["model"]].append(float(r["macro_f1"]))
for r in read("rf_ablation_multiseed.csv"):
    seeds[r["arm"]].append(float(r["macro_f1"]))

ROWS = [
    ("Random Forest\n46 features", "Random Forest", RF_DARK),
    ("RF, full window\n276 features", "RF-6", RF_MID),
    ("RF, no lag/rolling\n33 features", "RF-nolag", RF_MID),
    ("CNN+BiLSTM\n6 x 46 window", "CNN+BiLSTM", SEQ),
    ("CNN+LSTM\n6 x 46 window", "CNN+LSTM", SEQ),
    ("CNN-1D\n6 x 46 window", "CNN", SEQ),
]

gen = read("deep_generalisation.csv")
LABEL = {"horizon t+2": "t+2", "horizon t+3": "t+3", "horizon t+6": "t+6",
         "LOLO Mapuche": "held out Mapuche",
         "LOLO Roja - Autoosta": "held out Roja-Autoosta",
         "LOLO Roja - Maxima": "held out Roja-Maxima"}
for i in range(1, 6):
    LABEL[f"CV lipatan {i}"] = f"CV fold {i}"

fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(6.30, 2.62), gridspec_kw=dict(width_ratios=[1.18, 1.0], wspace=0.44))

# ---------------------------------------------------------------- panel (a)
ys = np.arange(len(ROWS))[::-1]
for y, (label, key, colour) in zip(ys, ROWS):
    v = np.array(seeds[key])
    assert len(v) == 5, (key, len(v))
    ax.hlines(y, v.min(), v.max(), color=colour, lw=1.0, alpha=0.45, zorder=2)
    ax.plot(v, np.full_like(v, y), "o", ms=2.6, mfc="white", mec=colour,
            mew=0.8, zorder=3)
    ax.plot(v.mean(), y, "D", ms=4.4, color=colour, zorder=4)
    ax.text(v.mean(), y + 0.30, f"{v.mean():.4f}", ha="center", va="bottom",
            fontsize=6.2, color=colour, fontweight="bold")

ax.axvline(PERSISTENCE, color=LOSS, lw=1.1, ls="--", zorder=1)
ax.text(PERSISTENCE + 0.005, 1.15, f"persistence {PERSISTENCE:.4f}\n(no training,\nno parameters)",
        ha="left", va="center", fontsize=6.2, color=LOSS, fontweight="bold",
        linespacing=1.3)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in ROWS], fontsize=6.4, linespacing=1.25)
ax.set_xlim(0.515, 0.762)
ax.set_ylim(-0.75, len(ROWS) - 0.25)
ax.set_xlabel("test macro-F1  (5 seeds, 267 sequences)", fontsize=6.8)
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.set_title("(a)  every model against the free baseline", fontsize=7.2,
             fontweight="bold", loc="left", pad=6)
ax.text(0.517, -0.66, f"majority class {MAJORITY:.4f} lies off scale to the left",
        fontsize=6.0, color="#666666", style="italic")

# ---------------------------------------------------------------- panel (b)
diff = [(LABEL[r["evaluation"]], float(r["RF"]) - float(r["persistence"])) for r in gen]
names = [d[0] for d in diff][::-1]
vals = np.array([d[1] for d in diff])[::-1]
yb = np.arange(len(vals))
bx.barh(yb, vals, height=0.62, color=[WIN if v > 0 else LOSS for v in vals],
        edgecolor="none", zorder=3)
for y, v in zip(yb, vals):
    bx.text(v + (0.006 if v > 0 else -0.006), y, f"{v:+.3f}", va="center",
            ha="left" if v > 0 else "right", fontsize=6.0,
            color=WIN if v > 0 else LOSS)
bx.axvline(0, color=INK, lw=0.9, zorder=4)
bx.set_yticks(yb)
bx.set_yticklabels(names, fontsize=6.4)
bx.set_xlim(-0.20, 0.17)
bx.set_ylim(-0.7, len(vals) - 0.3)
bx.set_xlabel("Random Forest macro-F1 minus persistence", fontsize=6.8)
bx.xaxis.grid(True, color=GRID, lw=0.6)
bx.set_axisbelow(True)
for side in ("top", "right", "left"):
    bx.spines[side].set_visible(False)
bx.set_title("(b)  where that margin survives", fontsize=7.2,
             fontweight="bold", loc="left", pad=6)
wins = int((vals > 0).sum())
bx.text(0.168, -0.62, f"Random Forest ahead in {wins} of {len(vals)}",
        ha="right", fontsize=6.0, color="#666666", style="italic")

fig.savefig("figure3_model_comparison.png", dpi=600, bbox_inches="tight",
            facecolor="white", pad_inches=0.02)
fig.savefig("figure3_model_comparison.pdf", bbox_inches="tight",
            facecolor="white", pad_inches=0.02)
print(f"figure3_model_comparison: RF ahead in {wins} of {len(vals)} evaluations; "
      f"means " + ", ".join(f"{k}={np.mean(seeds[k]):.4f}" for _, k, _ in ROWS))
