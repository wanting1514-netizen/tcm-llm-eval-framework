"""Enhanced evaluation framework: D1-D6 + CoT metrics, format-independent.

Key innovations over v1:
  1. LLM-as-Judge evaluation — format-independent scoring
  2. TCM-specific D5 (辨证路径完整性) and D6 (方证对应逻辑性)
  3. CoT faithfulness and completeness evaluation
  4. Semantic matching for formula/syndrome comparison
  5. TCM logic consistency rules (八纲↔六经↔方剂 compatibility)
"""
import re
import json
import numpy as np
from typing import Optional

from .framework import (
    extract_components, formula_similarity,
    evaluate_structural_completeness, evaluate_symptom_utilization,
)

# ── TCM logical consistency rules ──
# Maps 六经 to compatible 八纲 and vice versa
LIUJING_BAGANG_MAP = {
    "太阳": {"表", "阳", "实", "热"},
    "阳明": {"里", "阳", "实", "热"},
    "少阳": {"半表半里", "阳", "热"},
    "太阴": {"里", "阴", "寒", "虚"},
    "少阴": {"里", "阴", "寒", "虚"},
    "厥阴": {"里", "阴", "寒热错杂", "虚"},
}

# Maps 六经 to classic formulas
LIUJING_FORMULAS = {
    "太阳": {"桂枝汤", "麻黄汤", "葛根汤", "小青龙汤", "大青龙汤",
              "桃核承气汤", "桂枝加葛根汤", "五苓散", "苓桂术甘汤",
              "桂枝甘草汤", "桂枝人参汤", "葛根芩连汤",
              "桂枝加芍药生姜各一两人参三两新加汤",
              "抵当汤", "大黄黄连泻心汤", "半夏泻心汤",
              "旋覆代赭汤", "柴胡桂枝汤", "柴胡加芒硝汤",
              "白虎加人参汤", "桂枝加附子汤", "麻黄附子细辛汤",
              "干姜附子汤"},
    "阳明": {"白虎汤", "大承气汤", "小承气汤", "调胃承气汤",
              "麻子仁丸", "抵当汤", "白虎加人参汤", "栀子豉汤",
              "大黄黄连泻心汤", "茵陈蒿汤"},
    "少阳": {"小柴胡汤", "大柴胡汤", "柴胡桂枝汤", "柴胡加芒硝汤",
              "柴胡桂枝干姜汤", "黄芩汤", "黄连汤"},
    "太阴": {"理中汤", "四逆汤", "桂枝人参汤", "大乌头煎",
              "小建中汤", "桂枝加芍药汤"},
    "少阴": {"四逆汤", "真武汤", "通脉四逆汤", "白通汤",
              "黄连阿胶汤", "猪肤汤", "甘草汤", "桔梗汤",
              "桃花汤", "麻黄附子细辛汤", "附子汤",
              "四逆加人参汤", "半夏散及汤"},
    "厥阴": {"乌梅丸", "当归四逆汤", "当归四逆加吴茱萸生姜汤",
              "吴茱萸汤", "白头翁汤", "蜘蛛散"},
}

# Normalized TCM reasoning pathway
TCM_REASONING_STEPS = [
    "症状分析",   # symptom analysis
    "八纲辨证",   # bagang differentiation
    "六经辨证",   # liujing differentiation
    "证型判断",   # syndrome diagnosis
    "方证对应",   # formula-syndrome correspondence
]

# ── LLM-as-Judge prompts ──

JUDGE_SYSTEM_PROMPT = """你是一位资深的中医评估专家。你的任务是对LLM的中医辨证论治输出进行客观评估。

你会收到：
1. 患者主诉（vignette）
2. LLM的输出
3. 标准答案

请从以下维度对LLM输出进行评分（每项0-1分，精确到小数点后2位）：

D1 - 结构完整性：输出是否有完整的辨证结构（症状分析→八纲→六经→证型→经方），不要求固定格式
D2 - 方证准确性：推荐的经方和证型是否正确匹配患者症状
D3 - 推理连贯性：从症状到辨证的推理过程是否合逻辑、有条理
D4 - 症状利用度：是否有效利用了关键症状进行分析，有无明显遗漏
D5 - 辨证路径完整性：推理是否遵循中医辨证的规范路径（症状→八纲→六经→证型→方药）
D6 - 方证对应逻辑：是否将具体症状与经方适应证正确对应（如"汗出恶风→桂枝证"）
CoT-F - 思维链忠实度：推理过程是否逻辑一致地导向最终结论，有无矛盾
CoT-C - 思维链完整性：推理是否包含充分的中间步骤，而非直接跳到结论

请以JSON格式输出评分及简要理由。"""

JUDGE_USER_TEMPLATE = """## 患者主诉
{vignette}

## LLM输出
{llm_output}

## 标准答案
- 六经归属: {channel}
- 证型: {syndrome}
- 经方: {formula}
- 关键症状: {key_symptoms}

请按以下JSON格式评分（D1-D6 + CoT-F + CoT-C，每项0-1）：
{{"scores": {{"d1": 0.00, "d2": 0.00, "d3": 0.00, "d4": 0.00, "d5": 0.00, "d6": 0.00, "cot_faithfulness": 0.00, "cot_completeness": 0.00}}, "reason": "简要评分理由"}}"""


class TCMConsistencyChecker:
    """Rule-based TCM logic consistency checks."""

    @staticmethod
    def check_liujing_bagang_consistency(liujing: str, bagang_text: str) -> float:
        """Check if 六经 assignment is consistent with 八纲 description."""
        if not liujing or not bagang_text:
            return 0.5
        expected = LIUJING_BAGANG_MAP.get(liujing, set())
        if not expected:
            return 0.5
        match_count = sum(1 for kw in expected if kw in bagang_text)
        return min(match_count / len(expected), 1.0)

    @staticmethod
    def check_liujing_formula_consistency(liujing: str, formula: str) -> float:
        """Check if formula is appropriate for the diagnosed 六经."""
        if not liujing or not formula:
            return 0.5
        expected = LIUJING_FORMULAS.get(liujing, set())
        if not expected:
            return 0.5
        # Check if formula (or base formula) is in the expected set
        for f in expected:
            if f in formula or formula in f:
                return 1.0
        return 0.0

    @staticmethod
    def check_reasoning_pathway(text: str) -> dict:
        """Check which TCM reasoning steps are present in the output."""
        steps_found = {}
        for step in TCM_REASONING_STEPS:
            found = step in text
            steps_found[step] = found
        return steps_found

    @staticmethod
    def evaluate_pathway_completeness(steps_found: dict) -> float:
        """D5: Score how complete the diagnostic pathway is."""
        if not steps_found:
            return 0.0
        found = sum(1 for v in steps_found.values() if v)
        return found / len(steps_found)

    @staticmethod
    def compute_formula_syndrome_correspondence(
        text: str, formula: str, key_symptoms: list[str]
    ) -> float:
        """D6: Evaluate if symptoms are correctly linked to formula choice."""
        if not formula or not key_symptoms:
            return 0.5
        # Check if reasoning links specific symptoms to formula indication
        symptom_formula_links = 0
        for symptom in key_symptoms:
            # Check if symptom and formula appear in same context
            sentences = re.split(r'[。！\n]', text)
            for sent in sentences:
                if symptom in sent and formula in sent:
                    symptom_formula_links += 1
                    break
        return min(symptom_formula_links / max(len(key_symptoms), 1), 1.0)


class CoTFAithfulnessScorer:
    """Evaluate Chain-of-Thought faithfulness and completeness using reasoning_content."""

    # TCM辨证 standard step markers
    TCM_STEP_MARKERS = [
        ("四诊", "症状分析", "症状收集"),
        ("八纲", "表里", "寒热", "虚实", "阴阳"),
        ("六经", "太阳", "少阳", "阳明", "太阴", "少阴", "厥阴"),
        ("证型", "辨证"),
        ("方", "经方", "汤", "散", "丸"),
    ]

    @staticmethod
    def extract_cot_steps(reasoning_content: str) -> list[str]:
        """Extract distinct reasoning steps from CoT content."""
        if not reasoning_content:
            return []
        # Split on common step markers
        steps = []
        for separator in ["\n\n", "。", "；", "首先", "其次", "然后", "最后",
                          "第一步", "第二步", "第三步", "第四步", "第五步",
                          "1.", "2.", "3.", "4.", "5."]:
            if separator in ["\n\n", "。", "；"]:
                parts = reasoning_content.split(separator)
            else:
                parts = reasoning_content.split(separator)
            if len(parts) > 1:
                steps = [p.strip() for p in parts if len(p.strip()) > 10]
                if len(steps) >= 3:
                    break
        if not steps:
            steps = [reasoning_content[:200]] if reasoning_content else []
        return steps

    @staticmethod
    def count_tcm_steps_present(text: str) -> int:
        """Count how many TCM reasoning stages appear in the CoT."""
        found = set()
        text_lower = text
        for stage_keywords in CoTFAithfulnessScorer.TCM_STEP_MARKERS:
            for kw in stage_keywords:
                if kw in text_lower:
                    found.add(stage_keywords[0])
                    break
        return len(found)

    @staticmethod
    def check_conclusion_supported(
        text: str, formula: str, syndrome: str,
        reasoning_content: str = ""
    ) -> float:
        """CoT-F: Check if reasoning genuinely supports the final conclusion.

        Uses reasoning_content (internal CoT trace) when available,
        falls back to main output text.
        """
        cot_source = reasoning_content if reasoning_content else text
        if not formula and not syndrome:
            return 0.5

        # 1) Pre-mention: formula mentioned in CoT before final section
        lines = cot_source.strip().split("\n")
        pre_mentions = sum(1 for line in lines[:-2] if formula in line)

        # 2) Logical progression: formula follows from preceding reasoning
        cot = reasoning_content if reasoning_content else text
        has_bagang = any(kw in cot for kw in ["八纲", "表", "里", "寒", "热", "虚", "实"])
        has_liujing = any(kw in cot for kw in ["太阳", "少阳", "阳明", "太阴", "少阴", "厥阴"])
        has_formula_reasoning = formula in cot

        score = 0.3  # baseline
        if pre_mentions >= 2:
            score += 0.25
        elif pre_mentions >= 1:
            score += 0.15

        if has_bagang:
            score += 0.15
        if has_liujing:
            score += 0.15
        if has_formula_reasoning:
            score += 0.15

        # Bonus: formula explicitly linked to symptoms in reasoning
        sentences = [s.strip() for s in cot.replace("\n", "。").split("。")]
        for sent in sentences:
            if formula in sent and any(sym in sent for sym in ["症状", "证", "脉", "舌", "痛", "热", "寒"]):
                score += 0.1
                break

        return min(score, 1.0)

    @staticmethod
    def compute_cot_completeness(text: str, reasoning_content: str = "") -> float:
        """CoT-C: Score reasoning chain completeness using multiple signals."""
        source = reasoning_content if reasoning_content else text
        if not source:
            return 0.1

        # 1) Step count
        tcm_steps = CoTFAithfulnessScorer.count_tcm_steps_present(source)
        steps_score = min(tcm_steps / 5.0, 1.0)

        # 2) Depth: content length as proxy for reasoning detail
        length = len(source)
        if length < 100:
            depth_score = 0.1
        elif length < 300:
            depth_score = 0.3
        elif length < 500:
            depth_score = 0.5
        elif length < 800:
            depth_score = 0.7
        elif length < 1200:
            depth_score = 0.85
        else:
            depth_score = 1.0

        # 3) Evidence of reasoning process (causal language, differential dx)
        has_reasoning_language = any(kw in source for kw in
            ["因为", "所以", "因此", "提示", "考虑", "说明",
             "鉴别", "区别于", "可能", "但", "然而"])
        reasoning_bonus = 0.1 if has_reasoning_language else 0.0

        return min((steps_score * 0.5 + depth_score * 0.3 + 0.2) + reasoning_bonus, 1.0)


class LLMJudgeEvaluator:
    """LLM-as-Judge evaluator for format-independent scoring."""

    def __init__(self, judge_model_func=None):
        self.judge = judge_model_func  # callable: fn(messages) -> response
        self.consistency = TCMConsistencyChecker()
        self.cot_scorer = CoTFAithfulnessScorer()

    def evaluate_with_llm_judge(
        self, vignette: str, llm_output: str, gold: dict
    ) -> Optional[dict]:
        """Use LLM-as-Judge to score D1-D6 + CoT metrics."""
        if self.judge is None:
            return None
        try:
            user_msg = JUDGE_USER_TEMPLATE.format(
                vignette=vignette,
                llm_output=llm_output[:4000],
                channel=gold.get("channel", ""),
                syndrome=gold.get("expected_syndrome", ""),
                formula=gold.get("expected_formula", ""),
                key_symptoms=", ".join(gold.get("key_symptoms", [])),
            )
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            resp = self.judge(messages)
            content = resp["content"] if isinstance(resp, dict) else resp

            # Extract JSON from response
            json_match = re.search(r'\{.*"scores".*\}', content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return data.get("scores", {})
            return None
        except Exception:
            return None

    def evaluate_rule_based(
        self, text: str, gold: dict
    ) -> dict:
        """Rule-based scoring (format-independent fallback)."""
        components = extract_components(text)

        # D1: Structure completeness
        d1 = evaluate_structural_completeness(components)

        # D2: Formula accuracy with fuzzy matching
        predicted = components.get("formula_name", "")
        gold_formula = gold.get("expected_formula", "")
        d2 = formula_similarity(predicted, gold_formula)

        # D3: Reasoning coherence
        chain_steps = self.consistency.check_reasoning_pathway(text)
        steps_present = sum(1 for v in chain_steps.values() if v)
        d3 = 0.3 + (steps_present * 0.14)  # 0.3 base + 0.14 per step

        # D4: Symptom utilization
        d4 = evaluate_symptom_utilization(
            text, gold.get("key_symptoms", [])
        )

        # D5: Pathway completeness (TCM-specific)
        d5 = self.consistency.evaluate_pathway_completeness(chain_steps)

        # D6: Formula-syndrome correspondence (TCM-specific)
        d6 = self.consistency.compute_formula_syndrome_correspondence(
            text, gold_formula, gold.get("key_symptoms", [])
        )

        # CoT Faithfulness
        cot_f = self.cot_scorer.check_conclusion_supported(
            text, gold_formula, gold.get("expected_syndrome", "")
        )

        # CoT Completeness
        cot_c = self.cot_scorer.compute_cot_completeness(text)

        return {
            "d1": min(d1, 1.0),
            "d2": min(d2, 1.0),
            "d3": min(d3, 1.0),
            "d4": min(d4, 1.0),
            "d5": min(d5, 1.0),
            "d6": min(d6, 1.0),
            "cot_faithfulness": min(cot_f, 1.0),
            "cot_completeness": min(cot_c, 1.0),
        }

    def evaluate(
        self, vignette: str, llm_output: str, gold: dict,
        use_llm_judge: bool = True
    ) -> dict:
        """Combined evaluation: try LLM judge first, fall back to rule-based."""
        # Primary: LLM-as-Judge
        if use_llm_judge:
            llm_scores = self.evaluate_with_llm_judge(vignette, llm_output, gold)
            if llm_scores:
                return llm_scores

        # Fallback: rule-based
        return self.evaluate_rule_based(llm_output, gold)


def compute_enhanced_summary(results: list[dict]) -> dict:
    """Compute aggregate metrics across all cases (D1-D6 + CoT)."""
    n = len(results)
    if n == 0:
        return {}

    dims = ["d1", "d2", "d3", "d4", "d5", "d6",
            "cot_faithfulness", "cot_completeness"]
    dim_labels = {
        "d1": "结构完整性",
        "d2": "方证准确性",
        "d3": "推理连贯性",
        "d4": "症状利用度",
        "d5": "辨证路径完整性",
        "d6": "方证对应逻辑",
        "cot_faithfulness": "思维链忠实度",
        "cot_completeness": "思维链完整性",
    }

    summary = {"n_cases": n}
    for d in dims:
        values = [r.get(d, 0) for r in results if d in r]
        if values:
            summary[f"{d}_mean"] = round(np.mean(values), 3)
            summary[f"{d}_std"] = round(np.std(values, ddof=1), 3)
        else:
            summary[f"{d}_mean"] = 0
            summary[f"{d}_std"] = 0

    # Overall = average of D1-D6 only (not CoT metrics)
    d1_d6 = ["d1", "d2", "d3", "d4", "d5", "d6"]
    overalls = []
    for r in results:
        vals = [r.get(d, 0) for d in d1_d6]
        overalls.append(np.mean(vals))
    summary["overall_score"] = round(np.mean(overalls), 3)
    summary["overall_std"] = round(np.std(overalls, ddof=1), 3)

    # TCM-specific composite (D5 + D6)
    tcm_specific = []
    for r in results:
        tcm_specific.append(np.mean([r.get("d5", 0), r.get("d6", 0)]))
    summary["tcm_specific_score"] = round(np.mean(tcm_specific), 3)

    # CoT composite
    cot_scores = []
    for r in results:
        cot_scores.append(np.mean([
            r.get("cot_faithfulness", 0),
            r.get("cot_completeness", 0),
        ]))
    summary["cot_composite"] = round(np.mean(cot_scores), 3)

    return summary


def format_results_table(all_results: dict[str, list[dict]]) -> str:
    """Format results as a markdown table."""
    lines = [
        "## Enhanced Evaluation Results (D1-D6 + CoT)\n",
        "| Model | Overall | D1 | D2 | D3 | D4 | D5★ | D6★ | CoT-F | CoT-C | TCM-Sp |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model_key, results in sorted(all_results.items()):
        s = compute_enhanced_summary(results)
        lines.append(
            f"| {model_key:<24} | {s['overall_score']:.3f} | "
            f"{s['d1_mean']:.3f} | {s['d2_mean']:.3f} | {s['d3_mean']:.3f} | "
            f"{s['d4_mean']:.3f} | {s['d5_mean']:.3f} | {s['d6_mean']:.3f} | "
            f"{s['cot_faithfulness_mean']:.3f} | {s['cot_completeness_mean']:.3f} | "
            f"{s['tcm_specific_score']:.3f} |"
        )
    return "\n".join(lines)
