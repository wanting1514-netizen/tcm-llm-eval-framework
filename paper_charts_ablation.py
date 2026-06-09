"""Ablation visualization — dimension weighting comparison."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output/ablation")
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIX", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

with open(os.path.join(OUTPUT_DIR, "dimension_ablation.json")) as f:
    data = json.load(f)

models = sorted(set(r["model"] for r in data), key=lambda m: -max(r["score"] for r in data if r["model"] == m and r["scheme"] == "equal_all"))

schemes = ["equal_all", "d2_weighted", "d2_only", "no_d2", "d1_d2_only"]
scheme_labels = ["Equal (All)", "D2 Weighted", "D2 Only", "No D2", "D1 + D2 Only"]
colors = ["#2166AC", "#4393C3", "#92C5DE", "#D6604D", "#B2182B"]

n_models = len(models)
n_schemes = len(schemes)
x = np.arange(n_models)
bar_w = 0.15

fig, ax = plt.subplots(figsize=(10, 5))
for si, (sc, sl) in enumerate(zip(schemes, scheme_labels)):
    scores = [next(r["score"] for r in data if r["model"] == m and r["scheme"] == sc) for m in models]
    ax.bar(x + si * bar_w, scores, bar_w, label=sl, color=colors[si], edgecolor="white", lw=0.3)

# Rank delta labels
for mi, m in enumerate(models):
    eq = next(r["score"] for r in data if r["model"] == m and r["scheme"] == "equal_all")
    d2 = next(r["score"] for r in data if r["model"] == m and r["scheme"] == "d2_only")
    delta = d2 - eq
    if abs(delta) > 0.02:
        ax.annotate(f"{delta:+.2f}", (mi + 2 * bar_w, d2 + 0.015),
                    fontsize=6, ha="center", color="#B2182B", fontweight="bold")

short = [m.replace("Baichuan-", "B.").replace("DeepSeek-", "DS-").replace("MiniMax-", "MM-")
         for m in models]
ax.set_xticks(x + bar_w * (n_schemes - 1) / 2)
ax.set_xticklabels(short, rotation=45, ha="right", fontsize=7)
ax.set_ylabel("Overall Score", fontsize=10)
ax.set_title("Dimension Weighting Ablation", fontsize=12, fontweight="bold", loc="left")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=7.5, ncol=3, loc="lower left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", color="#E0E0E0", lw=0.3)
fig.tight_layout()

path = os.path.join(CHART_DIR, "ablation_dimension.pdf")
fig.savefig(path)
plt.close(fig)
print(f"  ✓ ablation_dimension.pdf")

# ── Heatmap: rank change across schemes ──
rank_matrix = np.zeros((n_models, n_schemes))
for si, sc in enumerate(schemes):
    sorted_models = sorted(models, key=lambda m: -next(r["score"] for r in data if r["model"] == m and r["scheme"] == sc))
    for mi, m in enumerate(sorted_models):
        orig_mi = models.index(m)
        rank_matrix[orig_mi, si] = mi + 1

fig2, ax2 = plt.subplots(figsize=(7, 6))
cmap = plt.cm.RdYlGn_r
im = ax2.imshow(rank_matrix, cmap=cmap, aspect="equal")

for i in range(n_models):
    for j in range(n_schemes):
        rank = int(rank_matrix[i, j])
        delta = int(rank_matrix[i, 0] - rank_matrix[i, j])
        delta_str = f"{delta:+d}" if delta != 0 else ""
        ax2.text(j, i, f"#{rank}{delta_str}", ha="center", va="center",
                fontsize=7, color="white" if rank > 6 else "#333",
                fontweight="bold" if delta != 0 else "normal")

short2 = [m.replace("Baichuan-", "B.").replace("DeepSeek-", "DS-").replace("MiniMax-", "MM-")
          for m in models]
ax2.set_xticks(range(n_schemes))
ax2.set_yticks(range(n_models))
ax2.set_xticklabels(scheme_labels, rotation=30, ha="right", fontsize=7.5)
ax2.set_yticklabels(short2, fontsize=7)
ax2.set_title("Ranking Stability Across Weighting Schemes", fontsize=11, fontweight="bold", loc="left")

cbar = fig2.colorbar(im, ax=ax2, shrink=0.7)
cbar.set_label("Rank", fontsize=8)
fig2.tight_layout()

path2 = os.path.join(CHART_DIR, "ablation_rank_heatmap.pdf")
fig2.savefig(path2)
plt.close(fig2)
print(f"  ✓ ablation_rank_heatmap.pdf")

print(f"\nOutput: {CHART_DIR}")
