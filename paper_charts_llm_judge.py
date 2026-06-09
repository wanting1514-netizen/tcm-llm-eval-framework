"""Paper charts: LLM Judge vs Rule-based validation.

Charts:
  1. llm_vs_rule_scatter.pdf    — 8-panel scatter: LLM Judge vs Rule-based per dimension
  2. llm_vs_rule_bland_altman.pdf — Bland-Altman plots per dimension
  3. llm_judge_comparison.pdf    — Bar chart comparing LLM vs Rule overall scores
"""
import json, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
})

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output/enhanced_eval")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load LLM judge detail
path = os.path.join(OUTPUT_DIR, "llm_judge_detail.json")
with open(path, encoding="utf-8") as f:
    all_data = json.load(f)

DIMS = ["d1", "d2", "d3", "d4", "d5", "d6", "cot_faithfulness", "cot_completeness"]
DIM_LABELS = {
    "d1": "D1 结构完整性\n(Structure)",
    "d2": "D2 方证准确性\n(Formula-Syndrome)",
    "d3": "D3 推理连贯性\n(Coherence)",
    "d4": "D4 症状利用度\n(Symptom Use)",
    "d5": "D5 辨证路径\n(Pathway)",
    "d6": "D6 方证对应\n(Correspondence)",
    "cot_faithfulness": "CoT-F 忠实度\n(Faithfulness)",
    "cot_completeness": "CoT-C 完整性\n(Completeness)",
}

# Collect all case-level scores
pooled = {d: {"llm": [], "rule": []} for d in DIMS}
for model_label, model_data in all_data.items():
    detail = model_data.get("detail", {})
    llm_list = detail.get("llm_scores", [])
    rule_list = detail.get("rule_scores", [])
    for i in range(min(len(llm_list), len(rule_list))):
        if not llm_list[i]:
            continue
        for d in DIMS:
            if d in llm_list[i] and d in rule_list[i]:
                pooled[d]["llm"].append(llm_list[i][d])
                pooled[d]["rule"].append(rule_list[i][d])

n_total = len(pooled["d1"]["llm"])
print(f"Total paired cases: {n_total}")


# ═══════════════════════════════════════════
# Chart 1: 8-panel Scatter (LLM Judge vs Rule)
# ═══════════════════════════════════════════
def plot_scatter_panels():
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    for idx, d in enumerate(DIMS):
        ax = axes[idx]
        llm_vals = np.array(pooled[d]["llm"])
        rule_vals = np.array(pooled[d]["rule"])

        # Add jitter for discrete scores
        jitter = np.random.normal(0, 0.01, len(llm_vals))
        ax.scatter(rule_vals + jitter, llm_vals + jitter, s=8, alpha=0.3,
                   c="#3498DB", edgecolors="none", zorder=3)

        # Diagonal reference
        lim_max = 1.05
        ax.plot([0, lim_max], [0, lim_max], "--", color="gray", alpha=0.4,
                linewidth=1, label="y=x")

        # Stats
        corr = np.corrcoef(llm_vals, rule_vals)[0, 1]
        mean_diff = np.mean(llm_vals - rule_vals)
        ax.text(0.05, 0.88, f"r={corr:.3f}\nΔ={mean_diff:+.3f}",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

        ax.set_xlim(0, lim_max)
        ax.set_ylim(0, lim_max)
        ax.set_xlabel("Rule-Based Score", fontsize=8)
        ax.set_ylabel("LLM Judge Score", fontsize=8)
        ax.set_title(DIM_LABELS[d], fontsize=10, fontweight="bold")
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

    fig.suptitle("LLM-as-Judge vs Rule-Based Evaluation: Dimension-Level Agreement\n"
                 f"(n={n_total} paired cases across 8 models)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "llm_vs_rule_scatter.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Chart 2: Bland-Altman plots
# ═══════════════════════════════════════════
def plot_bland_altman():
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    axes = axes.flatten()

    for idx, d in enumerate(DIMS):
        ax = axes[idx]
        llm_vals = np.array(pooled[d]["llm"])
        rule_vals = np.array(pooled[d]["rule"])

        means = (llm_vals + rule_vals) / 2
        diffs = llm_vals - rule_vals
        mean_diff = np.mean(diffs)
        std_diff = np.std(diffs, ddof=1)

        jitter = np.random.normal(0, 0.005, len(means))
        ax.scatter(means + jitter, diffs, s=8, alpha=0.3,
                   c="#E74C3C", edgecolors="none", zorder=3)

        ax.axhline(mean_diff, color="blue", linestyle="-", linewidth=1,
                   label=f"Mean Δ={mean_diff:+.3f}")
        ax.axhline(mean_diff + 1.96 * std_diff, color="red", linestyle="--",
                   linewidth=0.8, label=f"+1.96 SD={mean_diff+1.96*std_diff:+.3f}")
        ax.axhline(mean_diff - 1.96 * std_diff, color="red", linestyle="--",
                   linewidth=0.8, label=f"-1.96 SD={mean_diff-1.96*std_diff:+.3f}")

        ax.set_xlabel("Mean of LLM & Rule", fontsize=8)
        ax.set_ylabel("LLM - Rule Difference", fontsize=8)
        ax.set_title(DIM_LABELS[d], fontsize=10, fontweight="bold")
        ax.set_ylim(-0.8, 0.8)
        ax.legend(fontsize=6, loc="upper right")
        ax.grid(alpha=0.2)

    fig.suptitle("Bland-Altman Plots: LLM Judge vs Rule-Based Agreement\n"
                 f"(n={n_total} paired cases)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "llm_vs_rule_bland_altman.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


# ═══════════════════════════════════════════
# Chart 3: Overall comparison bar
# ═══════════════════════════════════════════
def plot_overall_comparison():
    fig, ax = plt.subplots(figsize=(10, 5))

    models = []
    llm_overalls = []
    rule_overalls = []
    for model_label, model_data in all_data.items():
        models.append(model_label)
        llm_overalls.append(model_data.get("llm_summary", {}).get("overall_score", 0))
        rule_overalls.append(model_data.get("rule_summary", {}).get("overall_score", 0))

    x = np.arange(len(models))
    width = 0.35

    ax.bar(x - width/2, llm_overalls, width, label="LLM Judge",
           color="#E74C3C", alpha=0.8, edgecolor="white", linewidth=0.5)
    ax.bar(x + width/2, rule_overalls, width, label="Rule-Based",
           color="#3498DB", alpha=0.8, edgecolor="white", linewidth=0.5)

    # LLM > Rule annotations
    for i, (lo, ro) in enumerate(zip(llm_overalls, rule_overalls)):
        delta = lo - ro
        ax.annotate(f"+{delta:.2f}", xy=(i, max(lo, ro) + 0.01),
                    fontsize=7, ha="center", color="#27AE60", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Overall Score", fontsize=10)
    ax.set_title("LLM-as-Judge vs Rule-Based: Overall Score Comparison\n"
                 "(50 sampled cases per model)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "llm_judge_comparison.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ {path}")


def main():
    print("Generating LLM Judge validation charts...")
    plot_scatter_panels()
    plot_bland_altman()
    plot_overall_comparison()
    print(f"\nAll charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
