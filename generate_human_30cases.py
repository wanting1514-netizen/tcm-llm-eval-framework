#!/usr/bin/env python3
"""Generate expert evaluation materials for human-LLM comparison (30 cases).

Protocol: 6 easy + 12 medium + 12 hard + 5 duplicates (intra-rater).
Output: expert form + scoring key + selection justification + analysis script.
"""
import json, os, random
from datetime import datetime

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output/human_comparison")
os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output/test_set_expanded.json")) as f:
    all_cases = json.load(f)
case_map = {c["case_id"]: c for c in all_cases}

# ── 30-case stratified selection ──
random.seed(20260609)  # fixed for reproducibility

by_diff = {"easy": [], "medium": [], "hard": []}
for c in all_cases:
    by_diff[c["difficulty"]].append(c)

# Shuffle within each stratum
for d in by_diff:
    random.shuffle(by_diff[d])

selected = by_diff["easy"][:6] + by_diff["medium"][:12] + by_diff["hard"][:12]
selected_ids = [c["case_id"] for c in selected]

# 5 duplicates for intra-rater reliability (inserted at random positions)
dup_ids = selected_ids[:5]
dup_positions = sorted(random.sample(range(len(selected_ids)), 5))
for i, pos in enumerate(dup_positions):
    selected_ids.insert(pos + 1, dup_ids[i])  # +1 shifts as we insert

# Map back to case objects
cases = [case_map[cid] for cid in selected_ids]

print(f"Total cases (incl. 5 duplicates): {len(cases)}")
print(f"Base unique: {len(selected_ids) - 5}")
print(f"Duplicates: {[cid for cid in dup_ids]}")

# ── Expert form: with scoring fields ──
form_lines = [
    "# 中医辨证论治评估表\n",
    f"\n## 说明\n",
    "本评估表共包含30份患者主诉（含部分重复病例用于一致性检验），",
    f"请根据您的临床经验对每一例进行辨证论治和评分。\n\n",
    "### 任务\n",
    "1. **自由辨证**：给出八纲辨证、六经归属、证型、推荐经方及辨证分析\n",
    "2. **维度评分**（0-10分）：对以下4个维度分别打分\n\n",
    "| 维度 | 评分标准 |\n",
    "|------|----------|\n",
    "| **D1 结构完整性** | 0=无结构, 5=部分, 10=完整辨证链（四诊→八纲→六经→证型→方剂） |\n",
    "| **D2 方证准确率** | 0=完全错误, 5=相关但错误, 10=正确经方 |\n",
    "| **D3 推理连贯性** | 0=不合逻辑, 5=基本连贯, 10=完全连贯 |\n",
    "| **D4 症状利用率** | 0=遗漏关键症状, 5=部分利用, 10=全部症状正确引用 |\n",
    "\n---\n",
]

n_unique = len(selected_ids) - 5
display_order = list(range(len(cases)))
# Shuffle for blinding (each expert could get different order, but here we use one)
random.seed(20260609)
random.shuffle(display_order)

for idx, orig_idx in enumerate(display_order, 1):
    c = cases[orig_idx]
    is_dup = " [重复校验] " if c["case_id"] in dup_ids and display_order.index(orig_idx) != orig_idx else ""
    form_lines.extend([
        f"## 病例{idx}{is_dup}\n",
        f"**患者主诉：** {c['vignette']}\n\n",
        "### 您的辨证\n",
        "- 八纲辨证：\n\n",
        "- 六经归属：\n\n",
        "- 证型名称：\n\n",
        "- 推荐经方：\n\n",
        "- 辨证分析：\n\n",
        "### 维度评分（0-10分）\n",
        f"| 维度 | 评分 |\n",
        f"|------|------|\n",
        f"| D1 结构完整性 |  /10 |\n",
        f"| D2 方证准确率 |  /10 |\n",
        f"| D3 推理连贯性 |  /10 |\n",
        f"| D4 症状利用率 |  /10 |\n",
        "\n**信心：** □ 低  □ 中  □ 高\n",
        "\n---\n",
    ])

form_path = os.path.join(OUTPUT_DIR, "expert_evaluation_form_30cases.md")
with open(form_path, "w", encoding="utf-8") as f:
    f.write("".join(form_lines))
print(f"  ✓ Expert form: {form_path}")

# ── Scoring key (internal) ──
key_lines = [
    "# 人机对比评分表（内部使用，30例完整版）\n",
    f"## 标准答案与评分记录\n",
    f"生成时间：{datetime.now()}\n\n",
]

for idx, c in enumerate(cases, 1):
    key_lines.extend([
        f"### 病例{idx}: {c['case_id']} ({c['difficulty']})\n",
        f"- 主诉: {c['vignette'][:100]}...\n" if len(c["vignette"]) > 100 else f"- 主诉: {c['vignette']}\n",
        f"- 六经: {c['channel']}\n",
        f"- 证型: {c['expected_syndrome']}\n",
        f"- 经方: {c['expected_formula']}\n",
        f"- 关键症状: {', '.join(c.get('key_symptoms', []))}\n\n",
        "| 评分者 | D1 (0-10) | D2 (0-10) | D3 (0-10) | D4 (0-10) | 信心 | 备注 |\n",
        "|---|---|---|---|---|---|---|\n",
        "| 专家1 | | | | | | |\n",
        "| 专家2 | | | | | | |\n",
        "| 专家3 | | | | | | |\n",
        "| LLM最佳 | | | | | | |\n\n",
    ])

key_path = os.path.join(OUTPUT_DIR, "scoring_key_30cases.md")
with open(key_path, "w", encoding="utf-8") as f:
    f.write("".join(key_lines))
print(f"  ✓ Scoring key: {key_path}")

# ── Case selection justification ──
just_lines = [
    "# 人机对比案例选择说明（30例版）\n\n",
    "## 分层抽样方案\n",
    "- 简单: 6例（12%抽样）\n",
    "- 中等: 12例（12.5%抽样）\n",
    "- 困难: 12例（15%抽样）\n",
    "- 重复案例: 5例（用于评估者内信度）\n\n",
    "| Case ID | 难度 | 六经 | 经方 | 证型 |\n",
    "|---|---|---|---|---|\n",
]
for c in selected:
    just_lines.append(
        f"| {c['case_id']} | {c['difficulty']} | {c['channel']} | "
        f"{c['expected_formula']} | {c['expected_syndrome']} |\n"
    )

just_path = os.path.join(OUTPUT_DIR, "case_selection_30cases.md")
with open(just_path, "w", encoding="utf-8") as f:
    f.write("".join(just_lines))
print(f"  ✓ Case selection: {just_path}")

# ── Analysis template ──
analysis_script = '''"""Analyze human-LLM comparison results (30 cases, 3+ experts)."""
import json, numpy as np
from scipy import stats

def fleiss_kappa(ratings):
    """Fleiss' Kappa for inter-rater reliability (ordinal 0-10)."""
    # ratings: n_subjects x n_raters matrix of scores
    n_subjects, n_raters = ratings.shape
    categories = np.arange(11)  # 0-10
    # Category agreement
    mat = np.zeros((n_subjects, len(categories)))
    for i in range(n_subjects):
        for cat in categories:
            mat[i, int(cat)] = np.sum(ratings[i] == cat)
    # P_i
    p_i = (np.sum(mat**2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = np.mean(p_i)
    p_e = np.sum(np.sum(mat, axis=0)**2) / (n_subjects * n_raters)**2
    kappa = (p_bar - p_e) / (1 - p_e)
    return kappa

def icc(ratings):
    """ICC(2,1) for absolute agreement."""
    # ratings: n_subjects x n_raters
    n, k = ratings.shape
    ms_subjects = np.var(ratings.mean(axis=1), ddof=1) * n
    ms_error = np.mean(np.var(ratings, axis=1, ddof=1))
    ms_raters = np.var(ratings.mean(axis=0), ddof=1) * k
    return (ms_subjects - ms_error) / (ms_subjects + (k-1)*ms_error + k/n*(ms_raters-ms_error))

def compute_human_vs_llm(human_scores_by_rater, llm_scores):
    """
    human_scores_by_rater: list of lists, each [{"d1":..., "d2":..., ...}, ...] per rater
    llm_scores: same format for best LLM (consensus or single model)
    """
    n_cases = len(llm_scores)
    dims = ["d1", "d2", "d3", "d4"]
    dim_names = ["D1_结构", "D2_方证", "D3_推理", "D4_症状"]

    # Average human scores across raters
    n_raters = len(human_scores_by_rater)
    human_mean = []
    for i in range(n_cases):
        scores = [r[i] for r in human_scores_by_rater]
        human_mean.append({k: np.mean([s[k] for s in scores]) for k in dims})

    print("=" * 60)
    print("Human vs LLM Comparison Report")
    print("=" * 60)

    print(f"\\nInter-Rater Reliability:")
    for j, (k, name) in enumerate(zip(dims, dim_names)):
        rat_mat = np.array([[r[i][k] for r in human_scores_by_rater]
                           for i in range(n_cases)])
        fk = fleiss_kappa(rat_mat)
        icc_val = icc(rat_mat)
        print(f"  {name}: Fleiss\\' K={fk:.3f}, ICC={icc_val:.3f}")

    print(f"\\nDimension Comparison:")
    for k, name in zip(dims, dim_names):
        h = np.mean([s[k] for s in human_mean])
        l = np.mean([s[k] for s in llm_scores])
        h_std = np.std([s[k] for s in human_mean], ddof=1)
        l_std = np.std([s[k] for s in llm_scores], ddof=1)
        # Mann-Whitney U
        u_stat, p_val = stats.mannwhitneyu(
            [s[k] for s in human_mean],
            [s[k] for s in llm_scores],
            alternative="two-sided"
        )
        cohens_d = (h - l) / np.sqrt((h_std**2 + l_std**2) / 2)
        print(f"  {name}: Human={h:.3f}±{h_std:.3f}  LLM={l:.3f}±{l_std:.3f}  "
              f"p={p_val:.4f}  d={cohens_d:.3f}")

    print(f"\\nConclusion:")
    overall_h = np.mean([np.mean([s[k] for k in dims]) for s in human_mean])
    overall_l = np.mean([np.mean([s[k] for k in dims]) for s in llm_scores])
    print(f"  Human Overall: {overall_h:.3f}")
    print(f"  LLM Best Overall: {overall_l:.3f}")
'''

analysis_path = os.path.join(OUTPUT_DIR, "analysis_30cases.py")
with open(analysis_path, "w", encoding="utf-8") as f:
    f.write(analysis_script)
print(f"  ✓ Analysis script: {analysis_path}")

# ── Option 2: LLM output evaluation form (subset) ──
# 10 cases x top 3 LLMs = 30 anonymized outputs
top_llm_outputs_path = os.path.expanduser(
    "~/Desktop/tcm_llm_eval_framework/output/enhanced_eval/all_models_enhanced.json"
)
if os.path.exists(top_llm_outputs_path):
    with open(top_llm_outputs_path) as f:
        enhanced_results = json.load(f)
    # Get top 3 models by overall score
    enhanced_results.sort(key=lambda r: r["old"].get("overall_score", 0), reverse=True)
    top3 = enhanced_results[:3]
    top3_labels = [r["label"] for r in top3]

    # Subset of 10 cases for LLM output evaluation
    llm_eval_case_ids = selected_ids[:10]  # first 10 unique cases

    # Generate anonymized form
    llm_form_lines = [
        "# LLM辨证输出评估表（Option 2 - 盲法）\n",
        f"## 说明\n",
        "以下为30份由不同模型生成的辨证论治输出。模型名称已隐藏。",
        "请对每一份输出按D1-D4维度评分（0-10分）。\n\n",
    ]

    # In a real run, we would save the anonymized outputs to a separate file
    # For now, note this is a placeholder
    llm_form_lines.append(
        "\n*注：此部分需在完成主评估后，从enhanced_results提取top3模型的原始输出，"
        "混合后匿名呈现给专家。*\n"
    )

    llm_form_path = os.path.join(OUTPUT_DIR, "llm_output_evaluation_form.md")
    with open(llm_form_path, "w", encoding="utf-8") as f:
        f.write("".join(llm_form_lines))
    print(f"  ✓ LLM output eval form (placeholder): {llm_form_path}")
    print(f"  Top-3 models: {', '.join(top3_labels)}")

print(f"\nAll materials in: {OUTPUT_DIR}")
print("Next step: Distribute expert_evaluation_form_30cases.md to 3+ TCM experts.")
