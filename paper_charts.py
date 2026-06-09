"""Publication-quality charts for TCM LLM evaluation — SCI journal standard."""
import json, os, glob
import numpy as np
from collections import OrderedDict
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import FancyBboxPatch
import matplotlib.patches as mpatches

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")
CHART_DIR = os.path.join(OUTPUT_DIR, "paper_charts")
os.makedirs(CHART_DIR, exist_ok=True)

# ── Journal style ──
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIX", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.unicode_minus": False,
})

MODEL_LABELS = OrderedDict([
    ("Baichuan_M3", "Baichuan-M3"),
    ("Baichuan_M2", "Baichuan-M2"),
    ("Baichuan_M3_Plus", "Baichuan-M3-Plus"),
    ("Baichuan4_Turbo", "Baichuan4-Turbo"),
    ("deepseek_v3_2", "DeepSeek-V3.2"),
    ("deepseek_v4_flash", "DeepSeek-V4-Flash"),
    ("glm_5", "GLM-5"),
    ("glm_5_1", "GLM-5.1"),
    ("kimi_k2_5", "Kimi-K2.5"),
    ("kimi_k2_6", "Kimi-K2.6"),
    ("minimax_m2_7", "MiniMax-M2.7"),
    ("qwen3_5_plus", "Qwen3.5-Plus"),
    ("hy3_preview", "Hy3-Preview"),
])

DIM_LABELS = ["D1 Structure", "D2 Formula", "D3 Reasoning", "D4 Symptom"]
DIM_SHORT = ["D1", "D2", "D3", "D4"]

# Academic color palette (ColorBrewer-inspired, colorblind-friendly)
COLORS = {
    "T1": "#2166AC",    # top tier - blue
    "T2": "#4393C3",    # mid-high - light blue
    "T3": "#D6604D",    # mid-low - red
    "T4": "#B2182B",    # bottom - dark red
    "grid": "#E0E0E0",
    "sig": "#2C7BB6",
    "ns": "#F7F7F7",
}
TIER_COLORS = [COLORS["T1"], COLORS["T1"], COLORS["T1"], COLORS["T1"],
               COLORS["T1"], COLORS["T2"], COLORS["T2"], COLORS["T2"],
               COLORS["T2"], COLORS["T2"], COLORS["T2"], COLORS["T3"], COLORS["T4"]]

MODEL_ORDER = list(MODEL_LABELS.keys())
SHORT_LABELS = {k: v.replace("Baichuan-", "B.").replace("DeepSeek-", "DS-")
                    .replace("MiniMax-", "MM-").replace("Hy3-Preview", "Hy3")
                for k, v in MODEL_LABELS.items()}


def load_scores(source="200"):
    """Load per-case scores. source = "200" (expanded) or "50" or "auto"."""
    models = {}
    score_files = glob.glob(os.path.join(OUTPUT_DIR, f"scores_{source}_*.json"))
    if not score_files:
        score_files = glob.glob(os.path.join(OUTPUT_DIR, "scores_*.json"))
        score_files = [f for f in score_files if "supp_" not in os.path.basename(f)
                       and "200_" not in os.path.basename(f)]
        supp_files = glob.glob(os.path.join(OUTPUT_DIR, "scores_supp_*.json"))
        score_files.extend(supp_files)

    for fpath in sorted(score_files):
        fname = os.path.basename(fpath)
        key = fname.replace(f"scores_{source}_", "").replace("supp_", "").replace(".json", "")
        label = MODEL_LABELS.get(key, key)
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        models[key] = {"label": label, "per_case": data["per_case"]}
    return models


def load_all():
    """Load data into matrices for plotting."""
    # Use 50-case clean data for paper primary results
    models = load_scores("50")
    if len(models) < 5:
        models = load_scores("50")

    model_keys = list(models.keys())
    n_models = len(model_keys)
    n_cases = len(next(iter(models.values()))["per_case"])
    labels = [MODEL_LABELS.get(k, k) for k in model_keys]

    overall = np.zeros((n_cases, n_models))
    dims = np.zeros((n_models, 4))
    d2_raw = np.zeros((n_cases, n_models))

    for j, mk in enumerate(model_keys):
        pc = models[mk]["per_case"]
        for i, c in enumerate(pc):
            overall[i, j] = (c["d1_structure"] + c["d2_formula_accuracy"] +
                             c["d3_reasoning"] + c["d4_symptom_use"]) / 4
            d2_raw[i, j] = c["d2_formula_accuracy"]
        dims[j] = [
            np.mean([c["d1_structure"] for c in pc]),
            np.mean([c["d2_formula_accuracy"] for c in pc]),
            np.mean([c["d3_reasoning"] for c in pc]),
            np.mean([c["d4_symptom_use"] for c in pc]),
        ]

    # Rank by overall score
    means = np.mean(overall, axis=0)
    order = np.argsort(means)[::-1]
    return models, model_keys, labels, overall, dims, d2_raw, order


# ═══════════════════════════════════════════════
# FIGURE 1: Overall Ranking with Error Bars
# ═══════════════════════════════════════════════
def fig1_ranking(models, model_keys, labels, overall, order):
    means = np.mean(overall, axis=0)[order]
    sems = np.std(overall, axis=0, ddof=1)[order] / np.sqrt(overall.shape[0])
    ordered_labels = [labels[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(ordered_labels))
    bars = ax.barh(y, means, xerr=sems, height=0.6, capsize=3,
                   color=[TIER_COLORS[i] for i in order], edgecolor="white", linewidth=0.5)

    for bar, v in zip(bars, means):
        ax.text(v + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}", va="center", fontsize=7.5, fontfamily="serif")

    ax.set_yticks(y)
    ax.set_yticklabels(ordered_labels, fontsize=8)
    ax.set_xlabel("Overall Score", fontsize=10)
    ax.set_title("A  Overall Performance Ranking", fontsize=12, loc="left", fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.axvline(0.95, color="#666666", ls="--", lw=0.7, alpha=0.5)
    ax.axvline(0.90, color="#666666", ls=":", lw=0.7, alpha=0.3)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=COLORS["grid"], lw=0.4)

    # Tier annotations
    ax.annotate("T1", xy=(0.96, 6.5), fontsize=8, color=COLORS["T1"], fontweight="bold")
    ax.annotate("T2", xy=(0.91, 3.5), fontsize=8, color=COLORS["T2"], fontweight="bold")
    ax.annotate("T3", xy=(0.83, 0.7), fontsize=8, color=COLORS["T3"], fontweight="bold")

    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig1_ranking.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig1_ranking.pdf")
    return fig


# ═══════════════════════════════════════════════
# FIGURE 2: Dimension Radar
# ═══════════════════════════════════════════════
def fig2_radar(models, model_keys, labels, dims):
    n_models = len(model_keys)
    n_show = min(n_models, 7)
    top_idx = np.argsort(np.mean(dims, axis=1))[::-1][:n_show]
    n_angles = 4

    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": "polar"},
                             figsize=(10, 5))
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False).tolist()
    angles += angles[:1]

    palette = plt.cm.Blues(np.linspace(0.4, 0.9, n_show))
    for panel_idx, start in enumerate([0, 3]):
        ax = axes[panel_idx]
        for idx_in_panel, abs_idx in enumerate(top_idx[start:start + 4]):
            if abs_idx >= n_models:
                continue
            values = dims[abs_idx].tolist()
            values += values[:1]
            color = palette[start + idx_in_panel]
            ax.plot(angles, values, "o-", color=color, lw=1.5,
                    label=labels[abs_idx], markersize=3)
            ax.fill(angles, values, alpha=0.05, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(DIM_LABELS, fontsize=8)
        ax.set_ylim(0.3, 1.05)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(["0.4", "0.6", "0.8", "1.0"], fontsize=6)
        ax.set_rlabel_position(30)
        ax.grid(True, color=COLORS["grid"], lw=0.3)
        ax.set_title(f"Top {start + 1}–{min(start + 4, n_show)}",
                     fontsize=10, pad=10, fontweight="bold")
        ax.legend(loc="lower right", fontsize=7, framealpha=0.8)

    fig.suptitle("B  Multi-Dimensional Performance Profiles", fontsize=12,
                 fontweight="bold", x=0.05, ha="left")
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig2_radar.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig2_radar.pdf")
    return fig


# ═══════════════════════════════════════════════
# FIGURE 3: Pairwise Significance Heatmap
# ═══════════════════════════════════════════════
def fig3_significance(models, model_keys, labels, d2_raw):
    n_models = len(model_keys)
    n_cases = d2_raw.shape[0]

    p_matrix = np.ones((n_models, n_models))
    w_matrix = np.zeros((n_models, n_models))
    for i in range(n_models):
        for j in range(i + 1, n_models):
            try:
                w, p = stats.wilcoxon(d2_raw[:, i], d2_raw[:, j])
            except ValueError:
                w, p = 0, 1.0
            w_matrix[i, j] = w
            p_matrix[i, j] = p
            p_matrix[j, i] = p

    # Sort by overall score
    means = np.mean(d2_raw, axis=0)
    order = np.argsort(means)[::-1]
    p_sorted = p_matrix[order][:, order]
    labels_sorted = [labels[i] for i in order]

    fig, ax = plt.subplots(figsize=(7, 6))
    sig = p_sorted < 0.05
    im = ax.imshow(p_sorted, cmap="RdBu_r", vmin=0, vmax=1, aspect="equal")

    for i in range(n_models):
        for j in range(n_models):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=5, color="#999")
            elif sig[i, j]:
                pv = p_sorted[i, j]
                sym = "***" if pv < 0.001 else "**" if pv < 0.01 else "*"
                ax.text(j, i, sym, ha="center", va="center", fontsize=5, color="white" if pv < 0.01 else "#333")
            else:
                ax.text(j, i, "n.s.", ha="center", va="center", fontsize=4, color="#999")

    short = [SHORT_LABELS.get(k, k[:10]) for k in labels_sorted]
    ax.set_xticks(range(n_models))
    ax.set_yticks(range(n_models))
    ax.set_xticklabels(short, rotation=45, ha="right", fontsize=6.5)
    ax.set_yticklabels(short, fontsize=6.5)
    ax.set_title("C  Pairwise Significance (Wilcoxon Signed-Rank, D2)",
                 fontsize=10, fontweight="bold", loc="left")

    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("p-value", fontsize=8)
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig3_significance.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig3_significance.pdf")
    return fig


# ═══════════════════════════════════════════════
# FIGURE 4: Nemenyi CD Diagram
# ═══════════════════════════════════════════════
def fig4_nemenyi(models, model_keys, labels, overall):
    n_models = len(model_keys)
    n_cases = overall.shape[0]

    ranked = np.zeros((n_cases, n_models))
    for i in range(n_cases):
        ranked[i] = stats.rankdata(-overall[i])
    avg_ranks = np.mean(ranked, axis=0)

    q_alpha = {5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
               10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354}[n_models]
    cd = q_alpha * np.sqrt(n_models * (n_models + 1) / (6 * n_cases))

    sorted_idx = np.argsort(avg_ranks)
    sorted_ranks = avg_ranks[sorted_idx]
    sorted_labels = [labels[i] for i in sorted_idx]
    short_sorted = [SHORT_LABELS.get(MODEL_ORDER[i] if i < len(MODEL_ORDER) else i, l[:12])
                    for i, l in zip(sorted_idx, sorted_labels)]

    # Determine CD clusters
    clusters = []
    used = set()
    for i in range(n_models):
        if i in used:
            continue
        cluster = [i]
        used.add(i)
        for j in range(i + 1, n_models):
            if j not in used and abs(sorted_ranks[i] - sorted_ranks[j]) <= cd:
                cluster.append(j)
                used.add(j)
        clusters.append(cluster)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(min(avg_ranks) - cd * 0.5, max(avg_ranks) + cd * 0.5)
    ax.set_ylim(-0.5, n_models)

    # Axis
    ax.set_xlabel("Average Rank", fontsize=10)
    ax.set_title("D  Nemenyi Post-Hoc Test (CD = {:.3f}, α = 0.05)".format(cd),
                 fontsize=10, fontweight="bold", loc="left")

    # Draw rank axis
    ax.axvline(cd / 2, color="#DDD", lw=0.5, zorder=0)
    ax.axvline(0, color="black", lw=0.8, zorder=1)
    ax.yaxis.set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # Draw CD bar
    cd_y = n_models + 0.3
    ax.plot([0, cd], [cd_y, cd_y], "k-", lw=2)
    ax.plot([0, 0], [cd_y - 0.1, cd_y + 0.1], "k-", lw=1)
    ax.plot([cd, cd], [cd_y - 0.1, cd_y + 0.1], "k-", lw=1)
    ax.text(cd / 2, cd_y + 0.2, f"CD = {cd:.3f}", ha="center", fontsize=7)

    # Draw models
    tier_type = {1: "T1", 0: "T4"}
    cluster_colors = ["#2166AC", "#4393C3", "#92C5DE", "#D6604D", "#B2182B"]

    for i, (r, lbl) in enumerate(zip(sorted_ranks, short_sorted)):
        # Determine color from original tier
        orig_idx = sorted_idx[i]
        color = TIER_COLORS[orig_idx] if orig_idx < len(TIER_COLORS) else "#666"

        ax.plot(r, i, "o", color=color, markersize=8, zorder=3)
        ax.text(r - cd * 0.02, i, f"  {lbl}", va="center",
                ha="right", fontsize=7.5, fontfamily="serif")

    # Draw cluster bars
    for ci, cluster in enumerate(clusters):
        if len(cluster) > 1:
            y_min = min(cluster) - 0.15
            y_max = max(cluster) + 0.15
            ax.plot([0, cd * 1.5], [y_min, y_min], "-", color=cluster_colors[ci % len(cluster_colors)],
                    lw=2.5, alpha=0.7)
            ax.plot([0, cd * 1.5], [y_max, y_max], "-", color=cluster_colors[ci % len(cluster_colors)],
                    lw=2.5, alpha=0.7)

    ax.set_xlim(-cd * 0.3, max(sorted_ranks) + cd * 0.3)
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig4_nemenyi.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig4_nemenyi.pdf")
    return fig


# ═══════════════════════════════════════════════
# FIGURE 5: D2 Distribution Boxplot
# ═══════════════════════════════════════════════
def fig5_boxplot(models, model_keys, labels, d2_raw, order):
    ordered_labels = [labels[i] for i in order]
    ordered_data = [d2_raw[:, i] for i in order]
    colors = [TIER_COLORS[i] for i in order]

    fig, ax = plt.subplots(figsize=(8, 4))
    bp = ax.boxplot(ordered_data, patch_artist=True, widths=0.5,
                    medianprops={"color": "black", "lw": 1.2},
                    flierprops={"marker": ".", "markersize": 3, "alpha": 0.3})

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Overlay individual model means
    means = [np.mean(d) for d in ordered_data]
    ax.scatter(range(1, len(means) + 1), means, color="darkred",
               marker="D", s=20, zorder=3, label="Mean")

    ax.set_xticklabels(ordered_labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_ylabel("D2 Formula Accuracy", fontsize=10)
    ax.set_title("E  D2 Accuracy Distribution", fontsize=12,
                 fontweight="bold", loc="left")
    ax.set_ylim(-0.05, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=COLORS["grid"], lw=0.3)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig5_boxplot.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig5_boxplot.pdf")
    return fig


# ═══════════════════════════════════════════════
# FIGURE 6: Dimension Correlation Heatmap
# ═══════════════════════════════════════════════
def fig6_correlation(models, model_keys, labels, dims):
    n_dim = 4
    rho_mat = np.zeros((n_dim, n_dim))
    p_mat = np.ones((n_dim, n_dim))
    for i in range(n_dim):
        for j in range(n_dim):
            if i != j:
                rho, p = stats.spearmanr(dims[:, i], dims[:, j])
                rho_mat[i, j] = rho
                p_mat[i, j] = p

    fig, ax = plt.subplots(figsize=(5, 4))
    mask = np.zeros_like(rho_mat, dtype=bool)
    np.fill_diagonal(mask, True)
    masked = np.ma.masked_where(mask, rho_mat)

    cmap = plt.cm.RdBu_r
    im = ax.imshow(masked, cmap=cmap, vmin=-1, vmax=1, aspect="equal")

    for i in range(n_dim):
        for j in range(n_dim):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", fontsize=14, color="#999")
            else:
                r = rho_mat[i, j]
                sig_str = "**" if p_mat[i, j] < 0.01 else "*" if p_mat[i, j] < 0.05 else ""
                ax.text(j, i, f"{r:.3f}{sig_str}", ha="center", va="center",
                        fontsize=11, color="white" if abs(r) > 0.5 else "#333")

    ax.set_xticks(range(n_dim))
    ax.set_yticks(range(n_dim))
    ax.set_xticklabels(DIM_SHORT, fontsize=10)
    ax.set_yticklabels(DIM_SHORT, fontsize=10)
    ax.set_title("F  Dimension Inter-Correlation (Spearman ρ)",
                 fontsize=10, fontweight="bold", loc="left")
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Spearman ρ", fontsize=8)
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig6_correlation.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig6_correlation.pdf")
    return fig


# ═══════════════════════════════════════════════
# FIGURE 7: Difficulty Stratification
# ═══════════════════════════════════════════════
def fig7_difficulty(models, model_keys, labels, overall):
    """Compare performance by difficulty level from test set metadata."""
    # Load difficulty from test_set_expanded.json (not from per_case data)
    test_path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    if not os.path.exists(test_path):
        print("  ⚠ No test_set_expanded.json, skipping fig7")
        return None
    with open(test_path, encoding="utf-8") as f:
        test_cases = json.load(f)
    diff_map = {c["case_id"]: c.get("difficulty", "medium") for c in test_cases}
    if not diff_map:
        print("  ⚠ No difficulty metadata, skipping fig7")
        return None
    diff_labels = {"easy": "Easy", "medium": "Medium", "hard": "Hard"}
    diff_order = ["easy", "medium", "hard"]

    fig, ax = plt.subplots(figsize=(7, 5))
    n_models = len(model_keys)
    bar_width = 0.25
    x = np.arange(n_models)

    n_cases = overall.shape[0]
    # Per-model per-difficulty mean
    for di, diff in enumerate(diff_order):
        scores = []
        for j, mk in enumerate(model_keys):
            case_ids = [c["case_id"] for c in models[mk]["per_case"]]
            mask = [case_ids[i] for i in range(len(case_ids))
                    if diff_map.get(case_ids[i], "") == diff]
            if mask:
                vals = [overall[i, j] for i, cid in enumerate(case_ids) if cid in mask]
                scores.append(np.mean(vals) if vals else 0)
            else:
                scores.append(0)
        color = plt.cm.Blues(0.3 + di * 0.25)
        ax.bar(x + di * bar_width, scores, bar_width, label=diff_labels[diff],
               color=color, edgecolor="white", lw=0.3)

    ordered_labels = [labels[i] for i in range(n_models)]
    short = [SHORT_LABELS.get(MODEL_ORDER[i] if i < len(MODEL_ORDER) else i, l[:12])
             for i, l in enumerate(ordered_labels)]
    ax.set_xticks(x + bar_width)
    ax.set_xticklabels(short, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Overall Score", fontsize=10)
    ax.set_title("G  Performance by Difficulty Level", fontsize=10,
                 fontweight="bold", loc="left")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_ylim(0, 1.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=COLORS["grid"], lw=0.3)
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig7_difficulty.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig7_difficulty.pdf")
    return fig


# ═══════════════════════════════════════════════
# FIGURE 8: Generation Comparison
# ═══════════════════════════════════════════════
def fig8_gen_comparison(models, model_keys, labels, dims):
    pairs = [("deepseek_v3_2", "deepseek_v4_flash"),
             ("glm_5", "glm_5_1"),
             ("kimi_k2_5", "kimi_k2_6")]
    pair_labels = [("DS V3.2 → V4-Flash", "DeepSeek"),
                   ("GLM-5 → 5.1", "GLM"),
                   ("Kimi K2.5 → K2.6", "Kimi")]

    # Check which pairs exist
    available_pairs = [(a, b) for a, b in pairs if a in model_keys and b in model_keys]
    if not available_pairs:
        print("  ⚠ No generation pairs found, skipping fig8")
        return None

    n_pairs = len(available_pairs)
    fig, axes = plt.subplots(1, n_pairs, figsize=(5 * n_pairs, 4))
    if n_pairs == 1:
        axes = [axes]

    for pi, (model_a, model_b) in enumerate(available_pairs):
        ax = axes[pi]
        if model_a not in model_keys or model_b not in model_keys:
            continue
        idx_a = model_keys.index(model_a)
        idx_b = model_keys.index(model_b)
        pdata = np.vstack([dims[idx_a], dims[idx_b]])
        x = np.arange(4)
        ax.plot(x, pdata[0], "o-", color="#2166AC", lw=2, label=MODEL_LABELS.get(model_a, model_a),
                markersize=6)
        ax.plot(x, pdata[1], "s--", color="#B2182B", lw=2, label=MODEL_LABELS.get(model_b, model_b),
                markersize=6)

        # Annotate changes
        for xi in range(4):
            delta = pdata[1, xi] - pdata[0, xi]
            color = "#006600" if delta > 0.01 else "#CC0000" if delta < -0.01 else "#999"
            ax.annotate(f"{delta:+.3f}", (xi, pdata[1, xi]),
                       textcoords="offset points", xytext=(0, 10),
                       fontsize=6.5, ha="center", color=color, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(DIM_SHORT, fontsize=9)
        ax.set_ylim(0.3, 1.05)
        ax.set_title(pair_labels[pi][1], fontsize=10, fontweight="bold")
        ax.legend(fontsize=7, loc="lower left")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color=COLORS["grid"], lw=0.3)

    fig.suptitle("H  Cross-Version Performance Comparison", fontsize=12,
                 fontweight="bold", x=0.05, ha="left")
    fig.tight_layout()
    path = os.path.join(CHART_DIR, "fig8_comparison.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"  ✓ fig8_comparison.pdf")
    return fig


def main():
    print("=" * 60)
    print("Publication-Quality Charts Generator")
    print("=" * 60)

    models, model_keys, labels, overall, dims, d2_raw, order = load_all()
    n_cases = overall.shape[0]
    print(f"Loaded {len(model_keys)} models × {n_cases} cases")

    figures = []

    print("\n[1/8] Ranking bar chart...")
    figures.append(fig1_ranking(models, model_keys, labels, overall, order))

    print("\n[2/8] Radar chart...")
    figures.append(fig2_radar(models, model_keys, labels, dims))

    print("\n[3/8] Significance heatmap...")
    figures.append(fig3_significance(models, model_keys, labels, d2_raw))

    print("\n[4/8] Nemenyi CD diagram...")
    figures.append(fig4_nemenyi(models, model_keys, labels, overall))

    print("\n[5/8] D2 boxplot...")
    figures.append(fig5_boxplot(models, model_keys, labels, d2_raw, order))

    print("\n[6/8] Dimension correlation...")
    figures.append(fig6_correlation(models, model_keys, labels, dims))

    print("\n[7/8] Difficulty comparison...")
    figures.append(fig7_difficulty(models, model_keys, labels, overall))

    print("\n[8/8] Generation comparison...")
    figures.append(fig8_gen_comparison(models, model_keys, labels, dims))

    print(f"\n{'=' * 60}")
    print(f"Generated {sum(1 for f in figures if f is not None)} figures")
    print(f"Output: {CHART_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
