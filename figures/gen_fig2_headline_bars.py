"""Fig 2: headline bar chart — balanced accuracy of all 10 detectors with Wilson CIs.
Color-coded by family. Dashed line at TF-IDF baseline (88.8% balanced)."""
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_plot_style import COLORS, save_fig

ROOT = Path(__file__).resolve().parent.parent
STATS = json.load(open(ROOT / "figures/stats_table1.json"))


PRETTY = {
    "tfidf_linearsvc_balanced": "TF-IDF + LinearSVC\n(+ feat. tokens)",
    "tfidf_linearsvc_raw": "TF-IDF + LinearSVC\n(raw text)",
    "Qwen-3.5-0.8B SFT + label-score (prior=1.62)": "Qwen-3.5-0.8B SFT\n(label-score)",
    "Qwen/Qwen3.5-9B": "Qwen-3.5-9B",
    "Qwen/Qwen3.6-27B": "Qwen-3.6-27B",
    "Qwen/Qwen3.6-35B-A3B": "Qwen-3.6-35B-A3B",
    "MiniMaxAI/MiniMax-M2.5": "MiniMax-M2.5",
    "deepseek-ai/DeepSeek-V4-Flash": "DeepSeek-V4-Flash",
}


def wilson_halfwidth(p, n, z=1.96):
    if n == 0:
        return 0.0
    denom = 1 + z * z / n
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return rad


# Order: classical ML descending balanced, then ours, then API descending balanced
classical = sorted([r for r in STATS if r["family"] == "classical_ml"], key=lambda r: -r["balanced_accuracy"])
ours = [r for r in STATS if r["family"] == "our_sft"]
api = sorted([r for r in STATS if r["family"] == "prompted_api"], key=lambda r: -r["balanced_accuracy"])
ordered = classical + ours + api

labels = [PRETTY[r["name"]] for r in ordered]
balanced = [r["balanced_accuracy"] * 100 for r in ordered]
# Wilson half-width on balanced accuracy is an approximation; we report bars without error bars on balanced to avoid misleading per-class CI mixing, and put accuracy CIs on the secondary panel
accuracy = [r["accuracy"] * 100 for r in ordered]
acc_hw = [r["wilson_halfwidth"] * 100 for r in ordered]
family_color = {
    "classical_ml": COLORS["classical_ml"],
    "our_sft": COLORS["our_sft"],
    "prompted_api": COLORS["prompted_api"],
}
colors = [family_color[r["family"]] for r in ordered]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

x = np.arange(len(labels))

ax = axes[0]
ax.bar(x, balanced, color=colors, edgecolor='black', linewidth=0.4)
ref_bacc = next(r for r in ordered if r["name"] == "tfidf_linearsvc_balanced")["balanced_accuracy"] * 100
ax.axhline(ref_bacc, color="black", linestyle="--", linewidth=0.8, alpha=0.55)
ax.text(len(labels) - 0.6, ref_bacc + 0.5, f"TF-IDF baseline ({ref_bacc:.1f}%)",
        fontsize=8, ha="right", va="bottom", color="black", alpha=0.75)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Balanced accuracy (\\%)" if False else "Balanced accuracy (%)")
ax.set_ylim(60, 95)
ax.set_title("(a) Balanced accuracy (primary metric)")
for xi, v in zip(x, balanced):
    ax.text(xi, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7)

ax = axes[1]
ax.bar(x, accuracy, color=colors, yerr=acc_hw, capsize=2.5, error_kw={"linewidth": 0.7, "ecolor": "black"}, edgecolor="black", linewidth=0.4)
ref_acc = next(r for r in ordered if r["name"] == "tfidf_linearsvc_balanced")["accuracy"] * 100
ax.axhline(ref_acc, color="black", linestyle="--", linewidth=0.8, alpha=0.55)
ax.text(len(labels) - 0.6, ref_acc + 0.5, f"TF-IDF baseline ({ref_acc:.1f}%)",
        fontsize=8, ha="right", va="bottom", color="black", alpha=0.75)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
ax.set_ylabel("Accuracy (%) with Wilson 95% CI")
ax.set_ylim(60, 98)
ax.set_title("(b) Raw accuracy (n=316; wide CIs)")
for xi, v in zip(x, accuracy):
    ax.text(xi, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=7)

# Legend (proxy patches)
from matplotlib.patches import Patch
handles = [
    Patch(facecolor=family_color["classical_ml"], edgecolor="black", linewidth=0.4, label="Classical ML"),
    Patch(facecolor=family_color["our_sft"], edgecolor="black", linewidth=0.4, label="Ours (0.8B SFT)"),
    Patch(facecolor=family_color["prompted_api"], edgecolor="black", linewidth=0.4, label="Prompted API (0-shot)"),
]
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06), fontsize=9)

fig.tight_layout()
save_fig(fig, "fig2_headline_bars")
