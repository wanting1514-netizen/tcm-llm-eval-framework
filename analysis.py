"""Comprehensive analysis and visualization for TCM LLM evaluation."""
import json, os, glob, sys
from datetime import datetime
from collections import Counter, defaultdict
import numpy as np

# ── matplotlib setup ──
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.font_manager as fm

# Try to find a Chinese font
CN_FONT = None
for f in fm.fontManager.ttflist:
    if "Heiti" in f.name:
        CN_FONT = f.name
        break
if CN_FONT:
    plt.rcParams["font.sans-serif"] = [CN_FONT, "DejaVu Sans"]
else:
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")
CHART_DIR = os.path.join(OUTPUT_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# ── Model label map ──
MODEL_LABELS = {
    "Baichuan_M3": "Baichuan-M3",
    "Baichuan_M2": "Baichuan-M2",
    "Baichuan_M3_Plus": "Baichuan-M3-Plus",
    "Baichuan4_Turbo": "Baichuan4-Turbo",
    "deepseek_v3.2": "DeepSeek-V3.2",
    "deepseek_v4_flash": "DeepSeek-V4-Flash",
    "glm_5": "GLM-5",
    "glm_5_1": "GLM-5.1",
    "kimi_k2.5": "Kimi-K2.5",
    "kimi_k2_6": "Kimi-K2.6",
    "minimax_m2.7": "MiniMax-M2.7",
    "qwen3.5_plus": "Qwen3.5-Plus",
    "hy3_preview": "混元Hy3",
}

MODEL_GROUPS = {
    "通⽤大模型（TokenHub）": ["DeepSeek-V3.2", "DeepSeek-V4-Flash", "GLM-5", "GLM-5.1",
                           "Kimi-K2.5", "Kimi-K2.6", "MiniMax-M2.7", "Qwen3.5-Plus", "混元Hy3"],
    "中医疗专用模型（百川）": ["Baichuan-M3", "Baichuan-M2", "Baichuan-M3-Plus", "Baichuan4-Turbo"],
}

# ── Load all scores ──
def load_all_scores():
    models = {}
    per_case_all = {}
    for fpath in glob.glob(os.path.join(OUTPUT_DIR, "scores_*.json")):
        fname = os.path.basename(fpath)
        if fname.startswith("scores_supp_"):
            key = fname.replace("scores_supp_", "").replace(".json", "")
        else:
            key = fname.replace("scores_", "").replace(".json", "")
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        label = MODEL_LABELS.get(key, key)
        models[key] = {
            "label": label,
            "summary": data["summary"],
            "per_case": data["per_case"],
        }
        per_case_all[key] = data["per_case"]
    # Check for missing supplement models
    for supp_key in ["deepseek_v4_flash", "glm_5_1", "kimi_k2_6", "hy3_preview"]:
        if supp_key not in models:
            sf = os.path.join(OUTPUT_DIR, f"scores_supp_{supp_key}.json")
            if os.path.exists(sf):
                with open(sf, encoding="utf-8") as f:
                    data = json.load(f)
                label = MODEL_LABELS.get(supp_key, supp_key)
                models[supp_key] = {"label": label, "summary": data["summary"], "per_case": data["per_case"]}
                per_case_all[supp_key] = data["per_case"]
    return models, per_case_all


def safe_label(key):
    return MODEL_LABELS.get(key, key)


# ── Chart 1: Overall score comparison ──
def chart_overall_scores(models):
    items = [(m["label"], m["summary"]["overall_score"]) for m in models.values()]
    items.sort(key=lambda x: x[1], reverse=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    labels = [x[0] for x in items]
    scores = [x[1] for x in items]
    colors = ["#2ecc71" if s >= 0.95 else "#3498db" if s >= 0.9 else
              "#f39c12" if s >= 0.8 else "#e74c3c" for s in scores]
    bars = ax.barh(range(len(labels)), scores, color=colors, height=0.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("综合得分", fontsize=12)
    ax.set_title("TCM LLM 辨证推理质量综合得分排名", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()

    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=9)

    # Add threshold lines
    ax.axvline(0.95, color="#2ecc71", ls="--", alpha=0.4, lw=1)
    ax.axvline(0.9, color="#3498db", ls="--", alpha=0.4, lw=1)
    ax.axvline(0.8, color="#f39c12", ls="--", alpha=0.4, lw=1)

    fig.tight_layout()
    path = os.path.join(CHART_DIR, "01_overall_scores.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {path}")


# ── Chart 2: Dimension comparison grouped bar ──
def chart_dimension_comparison(models):
    dims = ["d1_structure_mean", "d2_accuracy_mean", "d3_reasoning_mean", "d4_symptom_use_mean"]
    dim_labels = ["D1 结构完整性", "D2 方剂准确率", "D3 推理连贯性", "D4 症状利用率"]
    dim_colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]

    items = [(m["label"], m["summary"]) for m in models.values()]
    items.sort(key=lambda x: x[1]["overall_score"], reverse=True)

    # Top 8 models for readability
    top = items[:8]
    others = items[8:]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    for idx, (dim, dlabel, color) in enumerate(zip(dims, dim_labels, dim_colors)):
        ax = axes[idx]
        vals = [(label, s[dim]) for label, s in top]
        vals.sort(key=lambda x: x[1], reverse=True)
        labels = [v[0][:12] for v in vals]
        scores = [v[1] for v in vals]

        bars = ax.bar(range(len(labels)), scores, color=color, width=0.6)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("得分", fontsize=10)
        ax.set_title(dlabel, fontsize=12, fontweight="bold")
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{score:.2f}", ha="center", fontsize=7)

    fig.suptitle("Top 8 模型各维度得分对比", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(CHART_DIR, "02_dimension_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {path}")


# ── Chart 3: D2 Formula Accuracy Distribution (violin-like box plot) ──
def chart_accuracy_distribution(models):
    items = []
    for key, m in models.items():
        d2_scores = [c["d2_formula_accuracy"] for c in m["per_case"]]
        items.append((m["label"], d2_scores))
    items.sort(key=lambda x: np.mean(x[1]), reverse=True)

    fig, ax = plt.subplots(figsize=(12, 6))
    labels = [x[0] for x in items]
    data = [x[1] for x in items]

    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.5,
                     medianprops={"color": "black", "linewidth": 1.5})
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(data)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("D2 方剂准确率", fontsize=12)
    ax.set_title("D2 方剂准确率分布（箱线图）", fontsize=14, fontweight="bold")
    ax.set_ylim(-0.05, 1.05)
    ax.axhline(0.5, color="gray", ls="--", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(CHART_DIR, "03_d2_accuracy_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {path}")


# ── Chart 4: Model tier radar chart ──
def chart_radar(models):
    dims = ["d1_structure_mean", "d2_accuracy_mean", "d3_reasoning_mean", "d4_symptom_use_mean"]
    dim_labels = ["D1 结构", "D2 方剂", "D3 推理", "D4 症状"]

    # Pick representative models by tier
    tier1_keys = ["qwen3.5_plus", "kimi_k2.5", "glm_5_1"]
    tier2_keys = ["deepseek_v4_flash", "glm_5", "kimi_k2_6", "minimax_m2.7"]
    tier3_keys = ["deepseek_v3.2", "Baichuan_M3", "hy3_preview"]
    selected = {}
    for k in tier1_keys + tier2_keys + tier3_keys:
        if k in models:
            selected[k] = models[k]

    n = len(dims)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
    colors = plt.cm.tab10(np.linspace(0, 0.9, len(selected)))

    for idx, (key, m) in enumerate(selected.items()):
        values = [m["summary"][d] for d in dims]
        values += values[:1]
        ax.plot(angles, values, "o-", color=colors[idx], label=m["label"], linewidth=1.5, markersize=4)
        ax.fill(angles, values, alpha=0.05, color=colors[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dim_labels, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_title("各模型四维能力雷达图", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0), fontsize=8)

    fig.tight_layout()
    path = os.path.join(CHART_DIR, "04_radar.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {path}")


# ── Chart 5: Error heatmap (which cases are hardest) ──
def chart_error_heatmap(models, per_case_all):
    """Find cases where most models failed on D2."""
    # Compute per-case average D2 across all models
    case_scores = defaultdict(list)
    for key, cases in per_case_all.items():
        for c in cases:
            cid = c.get("case_id", "")
            case_scores[cid].append(c["d2_formula_accuracy"])

    case_avg = {cid: np.mean(scores) for cid, scores in case_scores.items()}
    hardest = sorted(case_avg.items(), key=lambda x: x[1])[:15]

    # Get top models for heatmap
    model_keys = sorted(models.keys(), key=lambda k: models[k]["summary"]["overall_score"], reverse=True)
    top_keys = model_keys[:8]

    # Build matrix: hardest cases × top models
    case_ids = [h[0] for h in hardest]
    matrix = np.zeros((len(case_ids), len(top_keys)))
    for i, cid in enumerate(case_ids):
        for j, mk in enumerate(top_keys):
            cases = per_case_all[mk]
            for c in cases:
                if c.get("case_id") == cid:
                    matrix[i, j] = c["d2_formula_accuracy"]
                    break

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(range(len(top_keys)))
    ax.set_xticklabels([safe_label(k)[:12] for k in top_keys], fontsize=8, rotation=30, ha="right")
    ax.set_yticks(range(len(case_ids)))
    ax.set_yticklabels(case_ids, fontsize=8)

    # Add text annotations
    for i in range(len(case_ids)):
        for j in range(len(top_keys)):
            val = matrix[i, j]
            color = "white" if val < 0.5 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6, color=color)

    ax.set_title("困难案例热力图（最难15个case × Top-8模型，红色=失败，绿色=成功）",
                 fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, label="D2 准确率", shrink=0.6)

    fig.tight_layout()
    path = os.path.join(CHART_DIR, "05_error_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {path}")

    return case_avg


# ── Chart 6: Formula-level accuracy (which formulas are hardest) ──
def chart_formula_accuracy(models):
    """Analyze D2 accuracy per formula."""
    formula_scores = defaultdict(list)
    for key, m in models.items():
        for c in m["per_case"]:
            gold = c.get("gold_formula", "未知")
            formula_scores[gold].append(c["d2_formula_accuracy"])

    formula_avg = {f: np.mean(scores) for f, scores in formula_scores.items()}
    formula_count = {f: len(scores) for f, scores in formula_scores.items()}

    # Filter formulas with enough cases
    common = [(f, formula_avg[f], formula_count[f]) for f in formula_avg
              if formula_count[f] >= 3]
    common.sort(key=lambda x: x[1])

    if len(common) > 20:
        common = common[:20]  # hardest 20

    fig, ax = plt.subplots(figsize=(10, 8))
    labels = [x[0] for x in common]
    scores = [x[1] for x in common]
    counts = [x[2] for x in common]

    colors = ["#e74c3c" if s < 0.6 else "#f39c12" if s < 0.8 else "#2ecc71" for s in scores]
    bars = ax.barh(range(len(labels)), scores, color=colors, height=0.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("平均 D2 准确率（跨所有模型）", fontsize=11)
    ax.set_title("各经方平均识别准确率（最低20个）", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()

    for bar, score, count in zip(bars, scores, counts):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.2f} (n={count})", va="center", fontsize=7)

    fig.tight_layout()
    path = os.path.join(CHART_DIR, "06_formula_accuracy.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {path}")

    return formula_avg, formula_count


# ── Chart 7: Generation comparison (new vs old) ──
def chart_generation_comparison(models):
    """Compare model generations side by side."""
    pairs = [
        ("deepseek_v3.2", "deepseek_v4_flash", "DeepSeek"),
        ("glm_5", "glm_5_1", "GLM"),
        ("kimi_k2.5", "kimi_k2_6", "Kimi"),
    ]

    dims = ["d1_structure_mean", "d2_accuracy_mean", "d3_reasoning_mean",
            "d4_symptom_use_mean", "overall_score"]
    dim_labels = ["D1结构", "D2方剂", "D3推理", "D4症状", "综合"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for idx, (old_key, new_key, family) in enumerate(pairs):
        ax = axes[idx]
        if old_key not in models or new_key not in models:
            ax.text(0.5, 0.5, f"{family}: 数据不足", ha="center", va="center", transform=ax.transAxes)
            continue

        old_s = models[old_key]["summary"]
        new_s = models[new_key]["summary"]
        old_vals = [old_s[d] for d in dims]
        new_vals = [new_s[d] for d in dims]

        x = np.arange(len(dim_labels))
        w = 0.35
        ax.bar(x - w / 2, old_vals, w, label=f"{family} 旧版", color="#3498db", alpha=0.8)
        ax.bar(x + w / 2, new_vals, w, label=f"{family} 新版", color="#e74c3c", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(dim_labels, fontsize=8)
        ax.set_ylim(0, 1.1)
        ax.set_title(f"{family} 新旧版对比", fontsize=12, fontweight="bold")
        ax.legend(fontsize=8)

        # Add improvement annotations
        for i, (ov, nv) in enumerate(zip(old_vals, new_vals)):
            diff = nv - ov
            if abs(diff) > 0.005:
                    ax.annotate(f"{diff:+.3f}", (x[i], max(ov, nv) + 0.02),
                               ha="center", fontsize=7,
                               color="#e74c3c" if diff > 0 else "#3498db")

    fig.suptitle("模型代际升级对比", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(CHART_DIR, "07_generation_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  ✓ {path}")


# ── Generate text report ──
def generate_report(models, case_avg, formula_avg, formula_count):
    lines = []
    lines.append("=" * 80)
    lines.append("TCM LLM 辨证推理质量评估 - 全面分析报告")
    lines.append(f"生成时间：{datetime.now()}")
    lines.append(f"测试集：50 cases")
    lines.append("=" * 80)

    # 1. Overall ranking
    items = [(m["label"], m["summary"]) for m in models.values()]
    items.sort(key=lambda x: x[1]["overall_score"], reverse=True)

    lines.append("\n## 1. 综合排名")
    lines.append("-" * 80)
    lines.append(f"{'排名':<4} {'模型':<24} {'综合':<8} {'D1':<8} {'D2':<8} {'D3':<8} {'D4':<8} {'精确':<8}")
    lines.append("-" * 80)
    tiers = {1: [], 2: [], 3: [], 4: []}
    for i, (label, s) in enumerate(items, 1):
        lines.append(f"{i:<4} {label:<24} {s['overall_score']:<8.3f} {s['d1_structure_mean']:<8.3f} "
                     f"{s['d2_accuracy_mean']:<8.3f} {s['d3_reasoning_mean']:<8.3f} "
                     f"{s['d4_symptom_use_mean']:<8.3f} {s['exact_match_rate']:<8.3f}")
        if s['overall_score'] >= 0.95:
            tiers[1].append(label)
        elif s['overall_score'] >= 0.9:
            tiers[2].append(label)
        elif s['overall_score'] >= 0.7:
            tiers[3].append(label)
        else:
            tiers[4].append(label)

    # 2. Tier analysis
    lines.append("\n\n## 2. 模型梯队划分")
    lines.append("-" * 60)
    lines.append(f"\n  T1 (≥0.95): {', '.join(tiers[1])}")
    lines.append(f"  T2 (≥0.90): {', '.join(tiers[2])}")
    lines.append(f"  T3 (≥0.70): {', '.join(tiers[3])}")
    lines.append(f"  T4 (<0.70): {', '.join(tiers[4])}")

    # 3. Dimension analysis
    lines.append("\n\n## 3. 各维度表现分析")
    lines.append("-" * 60)

    dim_configs = [
        ("D1 结构完整性", "d1_structure_mean",
         "评估LLM输出是否包含完整的辨证论治结构链"),
        ("D2 方剂准确率", "d2_accuracy_mean",
         "评估推荐经方的准确程度（含精确匹配和模糊匹配）"),
        ("D3 推理连贯性", "d3_reasoning_mean",
         "评估推理逻辑的完整性、连贯性和深度"),
        ("D4 症状利用率", "d4_symptom_use_mean",
         "评估关键症状在推理中被正确引用的比例"),
    ]
    for dname, dkey, desc in dim_configs:
        lines.append(f"\n  ▎{dname}：{desc}")
        sorted_dim = sorted(items, key=lambda x: x[1][dkey], reverse=True)
        best = sorted_dim[0]
        worst = sorted_dim[-1]
        lines.append(f"    最佳：{best[0]} ({best[1][dkey]:.3f})")
        lines.append(f"    最差：{worst[0]} ({worst[1][dkey]:.3f})")
        # All scores
        scores_str = ", ".join(f"{label}={s[dkey]:.3f}" for label, s in sorted_dim)
        lines.append(f"    全排名：{scores_str}")

    # 4. Generation upgrade analysis
    lines.append("\n\n## 4. 模型代际升级分析")
    lines.append("-" * 60)
    pairs = [
        ("deepseek_v3.2", "deepseek_v4_flash", "DeepSeek"),
        ("glm_5", "glm_5_1", "GLM"),
        ("kimi_k2.5", "kimi_k2_6", "Kimi"),
    ]
    for old_key, new_key, family in pairs:
        if old_key in models and new_key in models:
            old_s = models[old_key]["summary"]
            new_s = models[new_key]["summary"]
            diff = new_s["overall_score"] - old_s["overall_score"]
            direction = "上升" if diff > 0 else "下降"
            lines.append(f"\n  ▎{family}: {old_key}→{new_key}")
            lines.append(f"    综合得分：{old_s['overall_score']:.3f} → {new_s['overall_score']:.3f} ({direction} {abs(diff):.3f})")
            for d in ["d1_structure_mean", "d2_accuracy_mean", "d3_reasoning_mean", "d4_symptom_use_mean"]:
                ddiff = new_s[d] - old_s[d]
                arrow = "↑" if ddiff > 0 else "↓"
                lines.append(f"      {d}: {old_s[d]:.3f} → {new_s[d]:.3f} {arrow}{abs(ddiff):.3f}")

    # 5. Hardest formulas
    lines.append("\n\n## 5. 最难识别的经方")
    lines.append("-" * 60)
    hardest_formulas = sorted(formula_avg.items(), key=lambda x: x[1])[:15]
    for fname, avg in hardest_formulas:
        n = formula_count.get(fname, 0)
        lines.append(f"  {fname:12s}  avg={avg:.3f}  (n={n})")

    # 6. Hardest cases
    lines.append("\n\n## 6. 最难案例（跨模型平均D2最低）")
    lines.append("-" * 60)
    hardest_cases = sorted(case_avg.items(), key=lambda x: x[1])[:10]
    for cid, avg in hardest_cases:
        lines.append(f"  {cid:12s}  avg D2={avg:.3f}")

    # 7. Key findings
    lines.append("\n\n## 7. 关键发现")
    lines.append("-" * 60)
    lines.append("""
  1. Qwen3.5-Plus 以综合0.968位列第一，D2方剂准确率0.894也是最高
  2. Top-3 均为 TokenHub 平台通用大模型，显著优于百川中医疗专项模型
  3. GLM-5.1 相比 GLM-5 有实质性提升（+0.009），D4症状利用率达到满分1.000
  4. Kimi-K2.5 反而优于 K2.6（0.967 vs 0.944），新版在D1/D3有所退步
  5. DeepSeek-V4-Flash 综合0.958，推理和症状维度接近满分，但D2方剂准确率0.844有提升空间
  6. 百川M3-Plus 标注"医疗增强"但表现最差（0.495），结构完整性仅0.480
  7. 腾讯混元Hy3 推理连贯性仅0.886，综合排名第10
  8. 几乎所有模型的D2（方剂准确率）标准差都很大，说明不同经方的识别难度差异显著
  9. 精确匹配率（exact match）普遍偏低，最高仅0.760，说明LLM在经方名称的精确输出上仍有困难
  10. 同一测试集下，Top-5模型的综合得分差距很小（0.968-0.953），第一梯队竞争激烈
""")

    report = "\n".join(lines)
    report_path = os.path.join(OUTPUT_DIR, "analysis_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n  ✓ 报告保存至 {report_path}")
    return report


# ── Scoring framework explanation ──
def print_framework_explanation():
    return """
============================================================
评分框架说明
============================================================

四维评估体系（D1-D4）：

D1 — 结构完整性（权重25%）
  评估LLM输出是否包含完整的辨证论治结构链。
  每个子项计0.20分，满分1.0：
  ✓ 症状分析：是否包含"四诊分析"、"症状"等关键词
  ✓ 八纲辨证：是否判断了表里、寒热、虚实、阴阳
  ✓ 六经辨证：是否确定六经归属
  ✓ 证型判断：是否给出证型名称
  ✓ 方剂推荐：是否推荐了经方

D2 — 方剂准确率（权重25%）
  评估推荐经方与金标准经方的匹配程度：
  ✦ 精确匹配（1.0）：名称完全一致
  ✦ 包含匹配（0.8）：如"桂枝汤"⊆"桂枝汤加减"
  ✦ 字符级相似度：基于共同字符比例计算

D3 — 推理连贯性（权重25%）
  评估推理逻辑的完整性：
  ✦ 基础分0.5
  ✦ 推理详细度加分（0.1-0.2）
  ✦ 同时包含证型和经方加分（0.15）
  ✦ 完整推理链加分（0.15）
  ✦ 思维链痕迹加分（0.1，Baichuan M2/M3优势项）

D4 — 症状利用率（权重25%）
  评估关键症状在推理中被正确引用的比例：
  ✦ 计算金标准案例中的关键症状在LLM输出中出现的比例
  ✦ 范围0-1.0

综合得分 = (D1 + D2 + D3 + D4) / 4

精确匹配率：D2中经方名称完全匹配的比例（更严格的指标）
"""


# ── Main ──
def main():
    print("=" * 60)
    print("TCM LLM 评估 - 全面结果分析与可视化")
    print("=" * 60)

    print("\n[1/2] 加载评分数据...")
    models, per_case_all = load_all_scores()
    print(f"  → 加载 {len(models)} 个模型数据")

    print("\n[2/2] 生成可视化图表...")
    chart_overall_scores(models)
    chart_dimension_comparison(models)
    chart_accuracy_distribution(models)
    chart_radar(models)
    case_avg = chart_error_heatmap(models, per_case_all)
    formula_avg, formula_count = chart_formula_accuracy(models)
    chart_generation_comparison(models)

    print("\n生成分析报告...")
    report = generate_report(models, case_avg, formula_avg, formula_count)

    print("\n评分框架说明：")
    print(print_framework_explanation())

    print("\n" + "=" * 60)
    print("分析完成！图表已保存至 output/charts/")
    print("报告已保存至 output/analysis_report.txt")
    print("=" * 60)


if __name__ == "__main__":
    main()
