"""Four-dimensional evaluation framework for LLM TCM syndrome differentiation.

Dimensions:
    D1 - Structural Completeness: Does the output contain a complete辨证 chain?
    D2 - Diagnosis Accuracy: Is the recommended formula/syndrome correct?
    D3 - Reasoning Coherence: Is the reasoning logically consistent?
    D4 - Symptom Utilization: Does the reasoning correctly use key symptoms?
"""
import re
import json
from difflib import SequenceMatcher


def extract_components(text: str) -> dict:
    """Parse LLM output to extract key components."""
    components = {
        "has_symptom_analysis": False,
        "has_bagang": False,
        "has_liujing": False,
        "has_syndrome": False,
        "has_formula": False,
        "syndrome_name": "",
        "formula_name": "",
        "reasoning_level": "brief",
    }

    content = text.strip()

    # Check for symptom analysis
    symptom_keywords = ["四诊分析", "症状分析", "核心症状", "主诉", "症状", "临床意义"]
    components["has_symptom_analysis"] = any(kw in content for kw in symptom_keywords)

    # Check for 八纲辨证
    bagang_keywords = ["八纲", "表", "里", "寒热", "虚实", "阴阳"]
    bagang_section = re.search(r"(?:八纲辨证|八纲)[：:。\n](.*?)(?=\n\n|\n#|\Z)", content, re.DOTALL)
    if bagang_section:
        components["has_bagang"] = True
    else:
        components["has_bagang"] = sum(1 for kw in bagang_keywords if kw in content) >= 3

    # Check for 六经辨证
    liujing_keywords = ["太阳", "少阳", "阳明", "太阴", "少阴", "厥阴", "六经"]
    components["has_liujing"] = any(kw in content for kw in liujing_keywords)

    # Check for syndrome name
    syndrome_patterns = [
        r"(?:证型|辨证)[：:]\s*(.{2,20}证)",
        r"(?:证型判断|证型)[：:。\n](.{2,30}证)",
        r"(?:太阳|少阳|阳明|太阴|少阴|厥阴).{0,10}(?:证|病)",
    ]
    for pat in syndrome_patterns:
        match = re.search(pat, content)
        if match:
            components["syndrome_name"] = match.group(0).strip()
            components["has_syndrome"] = True
            break

    # Check for formula name — clean markdown first for robust matching
    clean = content.replace("**", "").replace("__", "")
    # Remove non-name prefixes before formula spot
    clean = re.sub(r"推荐\s*[《》]", "", clean)

    formula_patterns = [
        r"(?:经方|方剂|处方|推荐)[：:]\s*([一-鿿]{2,10}(?:汤|散|丸))",
        r"(?:经方推荐|方剂推荐)[：:。\n]\s*([一-鿿]{2,10}(?:汤|散|丸))",
        r"\*\*([一-鿿]{2,10}(?:汤|散|丸))\*\*",
    ]
    for pat in formula_patterns:
        match = re.search(pat, clean)
        if match:
            name = match.group(1).strip().rstrip("。，、 ")
            if name and len(name) >= 2:
                components["formula_name"] = name
                components["has_formula"] = True
                break

    # Fallback: search for any known formula name in cleaned text
    if not components["has_formula"]:
        common_formulas = [
            "桂枝汤", "麻黄汤", "葛根汤", "小柴胡汤", "大柴胡汤", "白虎汤",
            "小承气汤", "大承气汤", "调胃承气汤", "四逆汤",
            "真武汤", "五苓散", "猪苓汤", "炙甘草汤", "黄连阿胶汤",
            "当归四逆汤", "麻子仁丸", "乌梅丸", "栀子豉汤",
            "桂枝甘草汤", "干姜附子汤", "葛根芩连汤", "桂枝人参汤",
            "大黄黄连泻心汤", "旋覆代赭汤", "麻黄附子细辛汤",
            "柴胡桂枝汤", "柴胡加芒硝汤", "白虎加人参汤",
            "小青龙汤", "大青龙汤", "苓桂术甘汤", "桃核承气汤",
            "抵当汤", "桂枝加葛根汤", "桂枝加附子汤",
            "半夏泻心汤", "理中汤", "四逆散", "猪肤汤",
            "通脉四逆汤", "白通汤", "桃花汤",
            "甘草汤", "桔梗汤", "半夏散及汤",
        ]
        for formula in common_formulas:
            if formula in clean:
                components["formula_name"] = formula
                components["has_formula"] = True
                break

    # Reasoning depth
    lines = content.split("\n")
    if len(content) > 2000:
        components["reasoning_level"] = "detailed"
    elif len(content) > 500:
        components["reasoning_level"] = "normal"
    else:
        components["reasoning_level"] = "brief"

    return components


def formula_similarity(predicted: str, expected: str) -> float:
    """Compute formula name similarity considering Chinese medical terminology."""
    if not predicted or not expected:
        return 0.0
    # Normalize
    pred = predicted.strip().rstrip("。，、")
    exp = expected.strip().rstrip("。，、")

    # Exact match
    if pred == exp:
        return 1.0

    # Contained-in check (e.g., "桂枝汤" in "桂枝汤加减")
    if pred in exp or exp in pred:
        return 0.8

    # Character level similarity for partial matches
    common = sum(1 for c in pred if c in exp)
    longer = max(len(pred), len(exp))
    ratio = common / longer if longer > 0 else 0
    return ratio


def evaluate_structural_completeness(components: dict) -> float:
    """D1: Score structural completeness of the辨证 chain (0-1)."""
    score = 0.0
    if components["has_symptom_analysis"]:
        score += 0.20
    if components["has_bagang"]:
        score += 0.20
    if components["has_liujing"]:
        score += 0.20
    if components["has_syndrome"]:
        score += 0.20
    if components["has_formula"]:
        score += 0.20
    return score


def evaluate_accuracy(components: dict, gold_formula: str) -> dict:
    """D2: Evaluate diagnosis accuracy."""
    predicted = components.get("formula_name", "")
    score = formula_similarity(predicted, gold_formula)

    # Also check syndrome match
    gold_syndrome = gold_formula  # rough heuristic
    syndrome_match = 0.0

    return {
        "formula_accuracy": score,
        "exact_match": 1.0 if predicted == gold_formula else 0.0,
        "predicted_formula": predicted,
        "gold_formula": gold_formula,
    }


def evaluate_reasoning_coherence(components: dict, reasoning_content: str = "") -> float:
    """D3: Evaluate reasoning coherence (0-1).

    Improved version incorporating semantic indicators beyond surface-level formatting:
      1) Structural completeness (baseline, as before)
      2) Causal reasoning language (because, therefore, since — in Chinese)
      3) Symptom-to-formula explicit linking
      4) Differential diagnosis consideration
    """
    source = reasoning_content if reasoning_content else ""
    text_for_analysis = source  # use reasoning content if available

    score = 0.3  # lower baseline to allow more discrimination

    # ── 1) Structural completeness (carried over from original) ──
    if components.get("reasoning_level") == "detailed":
        score += 0.15
    elif components.get("reasoning_level") == "normal":
        score += 0.05
    if components.get("has_syndrome") and components.get("has_formula"):
        score += 0.10
    chain_complete = all([
        components.get("has_symptom_analysis", False),
        components.get("has_bagang", False),
        components.get("has_liujing", False),
        components.get("has_syndrome", False),
        components.get("has_formula", False),
    ])
    if chain_complete:
        score += 0.10

    # ── 2) Causal reasoning language ──
    causal_kw = ["故", "因此", "所以", "因", "系因", "由于", "因而",
                 "提示", "证属", "辨证为", "辨为", "属于",
                 "because", "therefore", "thus", "since", "indicates"]
    causal_count = sum(1 for kw in causal_kw if kw in (text_for_analysis or ""))
    if causal_count >= 3:
        score += 0.10
    elif causal_count >= 1:
        score += 0.05

    # ── 3) Symptom-to-formula linking ──
    # Check if output explicitly links a symptom to a formula choice
    linking_patterns = [
        r"(?:症|证|脉)[^{}]{0,20}(?:宜用|选用|当用|可与|主之|治以)",
        r"(?:.*?)故(?:.*?)用(?:.*?)汤",
        r"(?:.*?)因(?:.*?)投(?:.*?)方",
    ]
    import re
    has_linking = any(re.search(p, text_for_analysis or "") for p in linking_patterns)
    if has_linking:
        score += 0.10

    # ── 4) Differential diagnosis mention ──
    diff_dx_kw = ["鉴别", "不同于", "非", "非为", "可与", "不可与",
                  "differential", "distinguish", "versus"]
    has_diff_dx = any(kw in (text_for_analysis or "") for kw in diff_dx_kw)
    if has_diff_dx:
        score += 0.10

    # ── 5) Bonus for thinking trace ──
    if reasoning_content:
        score += 0.05

    return min(max(score, 0.0), 1.0)


def evaluate_symptom_utilization(text: str, key_symptoms: list[str]) -> float:
    """D4: Evaluate whether key symptoms are correctly referenced in reasoning."""
    if not key_symptoms:
        return 0.5

    mentioned = 0
    for symptom in key_symptoms:
        if symptom in text:
            mentioned += 1

    return mentioned / len(key_symptoms) if key_symptoms else 0.5


def evaluate_case(question: str, llm_output: str, gold_standard: dict,
                  reasoning_content: str = "") -> dict:
    """Run all four dimensions on a single case."""
    components = extract_components(llm_output)

    d1 = evaluate_structural_completeness(components)
    d2 = evaluate_accuracy(components, gold_standard.get("expected_formula", ""))
    d3 = evaluate_reasoning_coherence(components, reasoning_content)
    d4 = evaluate_symptom_utilization(
        llm_output + reasoning_content,
        gold_standard.get("key_symptoms", [])
    )

    return {
        "case_id": gold_standard.get("case_id", ""),
        "d1_structure": round(d1, 3),
        "d2_formula_accuracy": round(d2["formula_accuracy"], 3),
        "d3_reasoning": round(d3, 3),
        "d4_symptom_use": round(d4, 3),
        "predicted_formula": components["formula_name"],
        "gold_formula": gold_standard.get("expected_formula", ""),
        "exact_match": d2["exact_match"],
        "components": components,
    }


def compute_summary(results: list[dict]) -> dict:
    """Compute aggregate metrics across all cases for a model."""
    n = len(results)
    if n == 0:
        return {}

    return {
        "n_cases": n,
        "d1_structure_mean": round(sum(r["d1_structure"] for r in results) / n, 3),
        "d2_accuracy_mean": round(sum(r["d2_formula_accuracy"] for r in results) / n, 3),
        "d3_reasoning_mean": round(sum(r["d3_reasoning"] for r in results) / n, 3),
        "d4_symptom_use_mean": round(sum(r["d4_symptom_use"] for r in results) / n, 3),
        "overall_score": round(
            sum(
                r["d1_structure"] + r["d2_formula_accuracy"]
                + r["d3_reasoning"] + r["d4_symptom_use"]
                for r in results
            ) / (n * 4), 3
        ),
        "exact_match_rate": round(sum(r["exact_match"] for r in results) / n, 3),
        "std_d1": round(
            (sum((r["d1_structure"] - sum(rr["d1_structure"] for rr in results) / n) ** 2 for r in results) / n) ** 0.5,
            3
        ),
        "std_d2": round(
            (sum((r["d2_formula_accuracy"] - sum(rr["d2_formula_accuracy"] for rr in results) / n) ** 2 for r in results) / n) ** 0.5,
            3
        ),
    }
