"""Deep statistical analysis for TCM LLM evaluation - publication-ready."""
import json, os, glob, sys
from datetime import datetime
from collections import defaultdict
import numpy as np
from scipy import stats

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")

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

def load_per_case():
    models = {}
    for fpath in glob.glob(os.path.join(OUTPUT_DIR, "scores_*.json")):
        fname = os.path.basename(fpath)
        key = fname.replace("scores_", "").replace(".json", "")
        if key.startswith("supp_"):
            key = key.replace("supp_", "")
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        label = MODEL_LABELS.get(key, key)
        models[key] = {"label": label, "per_case": data["per_case"]}
    return models

def main():
    print("=" * 60)
    print("深度统计分析")
    print("=" * 60)

    models = load_per_case()
    n_models = len(models)
    labels = [m["label"] for m in models.values()]
    model_keys = list(models.keys())
    print(f"加载 {n_models} 个模型, 每模型 {len(next(iter(models.values()))['per_case'])} 例\n")

    # Build per-case score matrix
    n_cases = len(next(iter(models.values()))["per_case"])
    score_matrix = np.zeros((n_cases, n_models))  # cases × models
    for j, mk in enumerate(model_keys):
        for i, c in enumerate(models[mk]["per_case"]):
            score_matrix[i, j] = c["d2_formula_accuracy"]  # D2 is the most discriminative

    overall_matrix = np.zeros((n_cases, n_models))
    for j, mk in enumerate(model_keys):
        for i, c in enumerate(models[mk]["per_case"]):
            overall_matrix[i, j] = (c["d1_structure"] + c["d2_formula_accuracy"] +
                                    c["d3_reasoning"] + c["d4_symptom_use"]) / 4

    lines = []
    lines.append("=" * 80)
    lines.append("TCM LLM 评估 - 深度统计分析报告")
    lines.append(f"生成时间: {datetime.now()}")
    lines.append("=" * 80)

    # ── 1. 正态性检验 ──
    print("[1/8] 正态性检验 (Shapiro-Wilk)...")
    lines.append("\n\n## 1. 正态性检验 (Shapiro-Wilk)")
    lines.append("-" * 60)
    lines.append(f"{'模型':<24} {'综合得分W':<12} {'综合得分p':<12} {'D2 W':<12} {'D2 p':<12} {'正态?':<8}")
    lines.append("-" * 60)
    for j, mk in enumerate(model_keys):
        label = models[mk]["label"]
        ow = stats.shapiro(overall_matrix[:, j])
        dw = stats.shapiro(score_matrix[:, j])
        normal = "是" if ow.pvalue > 0.05 and dw.pvalue > 0.05 else "否"
        lines.append(f"{label:<24} {ow.statistic:<12.4f} {ow.pvalue:<12.4f} {dw.statistic:<12.4f} {dw.pvalue:<12.4f} {normal:<8}")
    non_normal = sum(1 for mk in model_keys if stats.shapiro(overall_matrix[:, model_keys.index(mk)]).pvalue <= 0.05)
    lines.append(f"\n→ {non_normal}/{n_models} 个模型综合得分非正态分布，推荐使用非参数检验。")

    # ── 2. 配对Wilcoxon检验 ──
    print("[2/8] 配对Wilcoxon符号秩检验...")
    lines.append("\n\n## 2. 模型间成对比较 (Wilcoxon Signed-Rank Test, D2)")
    lines.append("-" * 80)
    lines.append("注: 下三角为 W 统计量, 上三角为 p 值。绿色背景 = 显著差异 (p<0.05)")
    lines.append("-" * 80)

    p_matrix = np.ones((n_models, n_models))
    w_matrix = np.zeros((n_models, n_models))
    for i in range(n_models):
        for j in range(i+1, n_models):
            w, p = stats.wilcoxon(score_matrix[:, i], score_matrix[:, j])
            w_matrix[i, j] = w
            p_matrix[i, j] = p
            p_matrix[j, i] = p
            w_matrix[j, i] = w

    # Header
    short_labels = [l[:10] for l in labels]
    header = f"{'':<16}" + "".join(f"{sl:<12}" for sl in short_labels)
    lines.append(header)
    lines.append("-" * 80)
    for i in range(n_models):
        row = f"{short_labels[i]:<16}"
        for j in range(n_models):
            if i == j:
                row += f"{'—':<12}"
            elif j > i:
                val = p_matrix[i, j]
                if val < 0.001:
                    row += f"{'***':<12}"
                elif val < 0.01:
                    row += f"{'**':<12}"
                elif val < 0.05:
                    row += f"{'*':<12}"
                else:
                    row += f"{'n.s.':<12}"
            else:
                row += f"{w_matrix[i, j]:<12.1f}"
        lines.append(row)
    lines.append("\n*** p<0.001, ** p<0.01, * p<0.05, n.s. = 无显著差异")
    lines.append("下三角 = Wilcoxon W 统计量")

    # Count significant pairs
    sig_pairs = sum(1 for i in range(n_models) for j in range(i+1, n_models) if p_matrix[i, j] < 0.05)
    total_pairs = n_models * (n_models - 1) // 2
    lines.append(f"\n→ {sig_pairs}/{total_pairs} 模型对存在显著差异 (p<0.05)")

    # ── 3. Cohen's d 效应量 ──
    print("[3/8] Cohen's d 效应量分析...")
    lines.append("\n\n## 3. 效应量分析 (Cohen's d, 综合得分)")
    lines.append("-" * 80)
    lines.append(f"{'模型A':<20} {'模型B':<20} {'Cohen d':<10} {'效应量评价':<12}")
    lines.append("-" * 80)

    # Sort by overall score
    overall_means = [np.mean(overall_matrix[:, j]) for j in range(n_models)]
    sorted_idx = np.argsort(overall_means)[::-1]

    effect_data = []
    for i in range(n_models):
        for j in range(i+1, n_models):
            a, b = sorted_idx[i], sorted_idx[j]
            ma, mb = overall_matrix[:, a], overall_matrix[:, b]
            pooled_std = np.sqrt((np.std(ma, ddof=1)**2 + np.std(mb, ddof=1)**2) / 2)
            d = (np.mean(ma) - np.mean(mb)) / pooled_std if pooled_std > 0 else 0
            mag = "大" if abs(d) >= 0.8 else "中" if abs(d) >= 0.5 else "小" if abs(d) >= 0.2 else "极小"
            effect_data.append((labels[a], labels[b], d, mag))
    # Top 15
    effect_data.sort(key=lambda x: abs(x[2]), reverse=True)
    for a, b, d, mag in effect_data[:15]:
        lines.append(f"{a:<20} {b:<20} {d:<10.3f} {mag:<12}")

    all_effects = [abs(e[2]) for e in effect_data]
    lines.append(f"\n→ 平均效应量: {np.mean(all_effects):.3f}")

    # ── 4. 维度间相关性 ──
    print("[4/8] 维度间相关性分析 (Spearman)...")
    lines.append("\n\n## 4. 维度间相关性 (Spearman's ρ)")
    lines.append("-" * 60)

    # Compute per-model per-dimension averages
    dim_names = ["d1_structure", "d2_formula_accuracy", "d3_reasoning", "d4_symptom_use"]
    dim_labels = ["D1结构完整性", "D2方剂准确率", "D3推理连贯性", "D4症状利用率"]
    dim_data = np.zeros((n_models, 4))
    for j, mk in enumerate(model_keys):
        for di, dn in enumerate(dim_names):
            dim_data[j, di] = np.mean([c[dn] for c in models[mk]["per_case"]])

    lines.append(f"{'':<20}" + "".join(f"{dl:<16}" for dl in dim_labels))
    for i in range(4):
        row = f"{dim_labels[i]:<20}"
        for j in range(4):
            if i == j:
                row += f"{'—':<16}"
            else:
                rho, p = stats.spearmanr(dim_data[:, i], dim_data[:, j])
                row += f"{rho:<+.3f}  "
        lines.append(row)

    # D2-D3 relationship
    rho_d2d3, p_d2d3 = stats.spearmanr(dim_data[:, 1], dim_data[:, 2])
    rho_d1d2, p_d1d2 = stats.spearmanr(dim_data[:, 0], dim_data[:, 1])
    lines.append(f"\n→ D2-D3相关性: ρ={rho_d2d3:.3f}, p={p_d2d3:.4f} {'(显著)' if p_d2d3<0.05 else '(不显著)'}")
    lines.append(f"→ D1-D2相关性: ρ={rho_d1d2:.3f}, p={p_d1d2:.4f} {'(显著)' if p_d1d2<0.05 else '(不显著)'}")

    # ── 5. Friedman检验 (多模型整体比较) ──
    print("[5/8] Friedman检验 (多模型整体比较)...")
    lines.append("\n\n## 5. Friedman 检验 (多模型整体比较)")
    lines.append("-" * 60)
    friedman_stat, friedman_p = stats.friedmanchisquare(*[overall_matrix[:, j] for j in range(n_models)])
    lines.append(f"  χ² = {friedman_stat:.3f}, p = {friedman_p:.6f}")
    lines.append(f"  → {'模型间存在显著整体差异' if friedman_p < 0.05 else '模型间无显著整体差异'}")
    lines.append(f"  → 建议: {'Bonferroni校正后Nemenyi后续检验' if friedman_p < 0.05 else '无需后续检验'}")

    # ── 6. Nemenyi后续检验 (Critical Difference) ──
    print("[6/8] Nemenyi后续检验 (CD计算)...")
    lines.append("\n\n## 6. Nemenyi 后续检验 (关键差值法)")
    lines.append("-" * 60)

    # Average ranks per model
    ranked = np.zeros((n_cases, n_models))
    for i in range(n_cases):
        ranked[i] = stats.rankdata(-overall_matrix[i])  # higher score = rank 1
    avg_ranks = np.mean(ranked, axis=0)

    q_alpha = 3.102  # q for 13 models at alpha=0.05 (approx)
    cd = q_alpha * np.sqrt(n_models * (n_models + 1) / (6 * n_cases))

    sorted_by_rank = sorted(zip(labels, avg_ranks, model_keys), key=lambda x: x[1])
    lines.append(f"  Nemenyi CD(0.05) = {cd:.3f}")
    lines.append(f"  (q_α={q_alpha}, k={n_models}, N={n_cases})")
    lines.append("\n  平均排名:")
    lines.append(f"{'模型':<24} {'平均排名':<12} {'综合得分':<10}")
    lines.append("-" * 50)
    for label, rank, mk in sorted_by_rank:
        lines.append(f"{label:<24} {rank:<12.2f} {np.mean(overall_matrix[:, model_keys.index(mk)]):<10.3f}")

    # Count CD-clusters
    clusters = []
    used = set()
    for i, (l1, r1, mk1) in enumerate(sorted_by_rank):
        if i in used:
            continue
        cluster = [l1]
        used.add(i)
        for j, (l2, r2, mk2) in enumerate(sorted_by_rank):
            if j in used:
                continue
            if abs(r1 - r2) <= cd:
                cluster.append(l2)
                used.add(j)
        clusters.append(cluster)
    lines.append(f"\n  CD聚类数: {len(clusters)} 个统计同质群")
    for ci, cluster in enumerate(clusters):
        lines.append(f"    群组{ci+1}: {', '.join(cluster)}")

    # ── 7. Cronbach's α (框架信度) ──
    print("[7/8] Cronbach's α (框架内部一致性)...")
    lines.append("\n\n## 7. Cronbach's α (评估框架信度)")
    lines.append("-" * 60)

    # For each model, across the 4 dimensions
    for mk in model_keys:
        dim_scores = np.array([[c[dn] for dn in dim_names] for c in models[mk]["per_case"]])
        k = dim_scores.shape[1]
        var_items = np.var(dim_scores, axis=0, ddof=1)
        var_total = np.var(np.sum(dim_scores, axis=1), ddof=1)
        alpha = (k / (k - 1)) * (1 - np.sum(var_items) / var_total)
        label = models[mk]["label"]
        quality = "优秀" if alpha >= 0.9 else "良好" if alpha >= 0.8 else "可接受" if alpha >= 0.7 else "不可接受"
        lines.append(f"  {label:<24} α={alpha:<.4f} ({quality})")

    # ── 8. 描述性统计 ──
    print("[8/8] 描述性统计汇总...")
    lines.append("\n\n## 8. 描述性统计汇总")
    lines.append("-" * 100)
    lines.append(f"{'模型':<20} {'综合均值':<10} {'综合SD':<9} {'D1均值':<9} {'D2均值':<9} {'D3均值':<9} {'D4均值':<9} {'精确率':<9}")
    lines.append("-" * 100)

    by_score = sorted(zip(labels, model_keys, overall_means), key=lambda x: x[2], reverse=True)
    for label, mk, mean_score in by_score:
        pc = models[mk]["per_case"]
        d2s = [c["d2_formula_accuracy"] for c in pc]
        lines.append(f"{label:<20} {mean_score:<10.3f} {np.std(overall_matrix[:, model_keys.index(mk)]):<9.3f} "
                     f"{np.mean([c['d1_structure'] for c in pc]):<9.3f} "
                     f"{np.mean(d2s):<9.3f} "
                     f"{np.mean([c['d3_reasoning'] for c in pc]):<9.3f} "
                     f"{np.mean([c['d4_symptom_use'] for c in pc]):<9.3f} "
                     f"{np.mean([c['exact_match'] for c in pc]):<9.3f}")

    # Save report
    report = "\n".join(lines)
    report_path = os.path.join(OUTPUT_DIR, "statistical_analysis.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n报告已保存: {report_path}")
    print(report)


if __name__ == "__main__":
    main()
