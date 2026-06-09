"""Paper-grade charts for enhanced D1-D6 + CoT evaluation framework.

Charts:
  1. radar_enhanced.pdf        — 8-dimension radar (D1-D6 + CoT-F + CoT-C)
  2. old_vs_new_bar.pdf        — Old D1-D4 vs New D1-D6 bar comparison
  3. know_do_gap.pdf           — D5 vs D6 scatter (知行差距)
  4. cot_analysis.pdf          — CoT-F vs CoT-C scatter
  5. dimension_heatmap.pdf     — Full dimension heatmap across models
  6. model_ranking.pdf         — Old vs New model ranking comparison
"""
import json, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch

import warnings
warnings.filterwarnings("ignore", category=UserWarning)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Heiti SC", "PingFang SC", "WenQuanYi Micro Hei", "Noto Sans CJK SC", "Arial Unicode MS"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output/enhanced_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load enhanced results
with open(os.path.join(OUTPUT_DIR, "all_models_enhanced.json"), encoding="utf-8") as f:
    all_results = json.load(f)

# Sort models by new overall score descending
valid_results = [r for r in all_results if r["old"].get("overall_score", 0) > 0.2]
valid_results.sort(key=lambda r: r["new"].get("overall_score", 0), reverse=True)

models = [r["label"] for r in valid_results]
n_models = len(models)

# Extract dimension scores
dim_keys = ["d1_mean", "d2_mean", "d3_mean", "d4_mean", "d5_mean", "d6_mean",
            "cot_faithfulness_mean", "cot_completeness_mean"]
dim_labels = ["D1\nStructure", "D2\nFormula", "D3\nReasoning", "D4\nSymptom",
              "D5★\nPathway", "D6★\nCorresp.", "CoT-F\nFaithful", "CoT-C\nComplete"]

scores = {k: [] for k in dim_keys}
for r in valid_results:
    n = r["new"]
    for k in dim_keys:
        scores[k].append(n.get(k, 0))

# Color scheme
TOP3_COLORS = ["#E74C3C", "#E67E22", "#F1C40F"]
BLUE_PALETTE = plt.cm.Blues(np.linspace(0.3, 0.9, n_models))


# ═══════════════════════════════════════════
# Chart 1: 8-Dimension Radar
# ═══════════════════════════════════════════
def plot_radar():
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"})
    n_dim = len(dim_labels)
    angles = np.linspace(0, 2 * np.pi, n_dim, endpoint=False).tolist()
    angles += angles[:1]  # close

    # Draw top 6 models
    top6 = valid_results[:6]
    colors = plt.cm.Spectral(np.linspace(0, 0.85, len(top6)))

    for i, r in enumerate(top6):
        vals = [r["new"].get(k, 0) for k in dim_keys]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", color=colors[i], linewidth=1.5, label=r["label"], alpha=0.8)
        ax.fill(angles, vals, color=colors[i], alpha=0.05)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=7)
    ax.set_title("Enhanced 8-Dimension Evaluation: D1-D6 + CoT", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.0), fontsize=8)

    # Annotate the new TCM dimensions
    for j in [4, 5]:  # D5, D6 positions
        ax.annotate("TCM\nNew", xy=(angles[j], 1.0), fontsize=6,
                    color="#C0392B", fontweight="bold", ha="center")

    path = os.path.join(OUTPUT_DIR, "radar_enhanced.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Chart 2: Old vs New Bar Comparison
# ═══════════════════════════════════════════
def plot_old_vs_new():
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(n_models)
    width = 0.35

    old_vals = [r["old"].get("overall_score", 0) for r in valid_results]
    new_vals = [r["new"].get("overall_score", 0) for r in valid_results]

    bars1 = ax.bar(x - width/2, old_vals, width, label="Original D1-D4",
                   color="#3498DB", alpha=0.8, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width/2, new_vals, width, label="Enhanced D1-D6+CoT",
                   color="#E74C3C", alpha=0.8, edgecolor="white", linewidth=0.5)

    # Delta labels
    for i, (o, n_) in enumerate(zip(old_vals, new_vals)):
        delta = o - n_
        ax.annotate(f"Δ={delta:.2f}", xy=(i, max(o, n_) + 0.02),
                    fontsize=6, ha="center", color="#7F8C8D",
                    fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Overall Score", fontsize=10)
    ax.set_title("Original D1-D4 vs Enhanced D1-D6+CoT Framework", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)
    ax.grid(axis="y", alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "old_vs_new_bar.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Chart 3: D5 vs D6 Scatter (知行差距)
# ═══════════════════════════════════════════
def plot_know_do_gap():
    fig, ax = plt.subplots(figsize=(7, 7))
    d5_vals = scores["d5_mean"]
    d6_vals = scores["d6_mean"]

    scatter = ax.scatter(d5_vals, d6_vals, c=range(n_models),
                         cmap="Spectral", s=120, alpha=0.8,
                         edgecolors="white", linewidth=0.5, zorder=5)

    # Label each point
    for i, model in enumerate(models):
        ax.annotate(model, (d5_vals[i] + 0.01, d6_vals[i] + 0.01),
                    fontsize=7, alpha=0.9)

    # Diagonal reference line (D5 == D6)
    lim_max = max(max(d5_vals), max(d6_vals)) + 0.1
    ax.plot([0, lim_max], [0, lim_max], "--", color="gray", alpha=0.4,
            label="D5 = D6")

    # Annotate the gap regions
    ax.annotate("D5 > D6\n(knows pathway\nbut weak formula\nmatching)",
                xy=(0.5, 0.25), fontsize=9, color="#E74C3C",
                fontweight="bold", ha="center",
                bbox=dict(boxstyle="round", fc="white", ec="#E74C3C", alpha=0.8))
    ax.annotate("D6 > D5\n(good formula\nmatching but\nincomplete pathway)",
                xy=(0.2, 0.5), fontsize=9, color="#27AE60",
                fontweight="bold", ha="center",
                bbox=dict(boxstyle="round", fc="white", ec="#27AE60", alpha=0.8))

    ax.set_xlabel("D5 — Diagnostic Pathway Completeness", fontsize=11)
    ax.set_ylabel("D6 — Formula-Syndrome Correspondence", fontsize=11)
    ax.set_title("The Knowing-Doing Gap in LLM TCM Diagnosis", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.2)
    ax.set_aspect("equal")

    path = os.path.join(OUTPUT_DIR, "know_do_gap.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Chart 4: CoT-F vs CoT-C Scatter
# ═══════════════════════════════════════════
def plot_cot_analysis():
    fig, ax = plt.subplots(figsize=(7, 7))
    cf = scores["cot_faithfulness_mean"]
    cc = scores["cot_completeness_mean"]

    # Size proportional to overall score
    sizes = [120 + r["new"].get("overall_score", 0) * 150 for r in valid_results]

    scatter = ax.scatter(cf, cc, c=range(n_models), cmap="viridis",
                         s=sizes, alpha=0.7, edgecolors="white",
                         linewidth=0.5, zorder=5)

    for i, model in enumerate(models):
        ax.annotate(model, (cf[i] + 0.01, cc[i] + 0.01),
                    fontsize=7, alpha=0.9)

    ax.plot([0, 1], [0, 1], "--", color="gray", alpha=0.4, label="Equal")

    # Region annotations
    ax.annotate("High CoT\n(Detailed reasoning)",
                xy=(0.75, 0.75), fontsize=9, color="darkgreen",
                fontweight="bold", ha="center")
    ax.annotate("Brief output\n(Weak reasoning)",
                xy=(0.3, 0.3), fontsize=9, color="darkred",
                fontweight="bold", ha="center")

    ax.set_xlabel("CoT Faithfulness", fontsize=11)
    ax.set_ylabel("CoT Completeness", fontsize=11)
    ax.set_title("Chain-of-Thought Analysis Across Models\n(Bubble size = overall score)",
                 fontsize=12, fontweight="bold")
    ax.set_xlim(0.2, 1.05)
    ax.set_ylim(0.2, 1.05)
    ax.grid(alpha=0.2)

    path = os.path.join(OUTPUT_DIR, "cot_analysis.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Chart 5: Full Dimension Heatmap
# ═══════════════════════════════════════════
def plot_dimension_heatmap():
    fig, ax = plt.subplots(figsize=(10, 8))

    # Build data matrix: models × dimensions
    data = np.array([[r["new"].get(k, 0) for k in dim_keys] for r in valid_results])

    # Add old overall as extra row
    old_overalls = np.array([[r["old"].get("overall_score", 0)] + [np.nan] * 7 for r in valid_results])

    im = ax.imshow(data, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    # Text annotations
    for i in range(n_models):
        for j in range(len(dim_keys)):
            val = data[i, j]
            color = "white" if val < 0.4 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color=color, fontweight="bold")

    ax.set_xticks(range(len(dim_keys)))
    ax.set_xticklabels(dim_labels, fontsize=8)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels(models, fontsize=8)
    ax.set_title("Enhanced Evaluation Heatmap: 8-Dimension Scores", fontsize=12, fontweight="bold")

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("Score", fontsize=9)

    path = os.path.join(OUTPUT_DIR, "dimension_heatmap.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Chart 6: Model Ranking Comparison
# ═══════════════════════════════════════════
def plot_model_ranking():
    fig, ax = plt.subplots(figsize=(10, 6))

    # Sort by old overall descending for order
    by_old = sorted(valid_results, key=lambda r: r["old"].get("overall_score", 0), reverse=True)
    old_models = [r["label"] for r in by_old]
    old_vals = [r["old"].get("overall_score", 0) for r in by_old]
    new_vals_by_old = [r["new"].get("overall_score", 0) for r in by_old]

    x = np.arange(len(old_models))
    width = 0.35

    bars1 = ax.bar(x - width/2, old_vals, width, label="Old D1-D4 Ranking",
                   color="#3498DB", alpha=0.7)
    bars2 = ax.bar(x + width/2, new_vals_by_old, width, label="New D1-D6+CoT Score",
                   color="#E74C3C", alpha=0.7)

    # Rank change annotations
    for i, (ov, nv) in enumerate(zip(old_vals, new_vals_by_old)):
        rank_old = sum(1 for v in old_vals if v > ov)
        rank_new_by_old = sum(1 for v in new_vals_by_old if v > nv)  # relative to same order
        delta_rank = rank_new_by_old - rank_old
        if delta_rank != 0:
            arrow = "↑" if delta_rank > 0 else "↓"
            color = "#27AE60" if delta_rank > 0 else "#E74C3C"
            ax.annotate(f"{arrow}{abs(delta_rank)}", xy=(i, max(ov, nv) + 0.03),
                        fontsize=8, ha="center", color=color, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(old_models, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Score", fontsize=10)
    ax.set_title("Model Ranking: Old D1-D4 vs New D1-D6+CoT Framework", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "model_ranking.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Main
# ═══════════════════════════════════════════
def main():
    print("Generating enhanced evaluation charts...")
    plot_radar()
    plot_old_vs_new()
    plot_know_do_gap()
    plot_cot_analysis()
    plot_dimension_heatmap()
    plot_model_ranking()
    print(f"\nAll charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
