"""LLM-as-Judge evaluation: DeepSeek judge on top models.

Uses DeepSeek API to score D1-D6+CoT with format-independent LLM judge.
Compares LLM judge scores vs rule-based scores for validation.
"""
import sys, os, json, random
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Set API key before importing client
os.environ["DEEPSEEK_API_KEY"] = "sk-63d90a8588cb49b289a0f5532ff1de37"

from src.api_clients.deepseek_client import call_deepseek
from src.evaluation.enhanced_evaluator import (
    LLMJudgeEvaluator, compute_enhanced_summary,
)
from src.evaluation.framework import evaluate_case, compute_summary as old_summary

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")
ENHANCED_DIR = os.path.join(OUTPUT_DIR, "enhanced_eval")
os.makedirs(ENHANCED_DIR, exist_ok=True)

# Models to evaluate (top 6 by rule-based score + 2 diverse ones for contrast)
TARGET_MODELS = [
    "MiniMax-M2.7",
    "GLM-5.1",
    "Hy3-Preview",
    "DeepSeek-V3.2",
    "DeepSeek-V4-Flash",
    "Kimi-K2.5",
    "Qwen3.5-Plus",   # lower score, diverse format
    "Baichuan-M3",     # mid-range, Chinese-focused
]

# Sampling: 50 random cases per model (or all if < 50)
SAMPLE_SIZE = 50

RAW_FILES = {
    "Baichuan_M2": "raw_200_Baichuan_M2.json",
    "Baichuan_M3": "raw_200_Baichuan_M3.json",
    "Baichuan_M3_Plus": "raw_200_Baichuan_M3_Plus.json",
    "Baichuan4_Turbo": "raw_200_Baichuan4_Turbo.json",
    "deepseek_v3_2": "raw_200_deepseek_v3_2.json",
    "deepseek_v4_flash": "raw_200_deepseek_v4_flash.json",
    "glm_5": "raw_200_glm_5.json",
    "glm_5_1": "raw_200_glm_5_1.json",
    "hy3_preview": "raw_200_hy3_preview.json",
    "kimi_k2_5": "raw_200_kimi_k2_5.json",
    "kimi_k2_6": "raw_200_kimi_k2_6.json",
    "minimax_m2_7": "raw_200_minimax_m2_7.json",
    "qwen3_5_plus": "raw_200_qwen3_5_plus.json",
}

MODEL_LABELS = {
    "Baichuan_M2": "Baichuan-M2",
    "Baichuan_M3": "Baichuan-M3",
    "Baichuan_M3_Plus": "Baichuan-M3-Plus",
    "Baichuan4_Turbo": "Baichuan4-Turbo",
    "deepseek_v3_2": "DeepSeek-V3.2",
    "deepseek_v4_flash": "DeepSeek-V4-Flash",
    "glm_5": "GLM-5",
    "glm_5_1": "GLM-5.1",
    "hy3_preview": "Hy3-Preview",
    "kimi_k2_5": "Kimi-K2.5",
    "kimi_k2_6": "Kimi-K2.6",
    "minimax_m2_7": "MiniMax-M2.7",
    "qwen3_5_plus": "Qwen3.5-Plus",
}


def load_gold_standard():
    path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    return {c["case_id"]: c for c in cases}


def load_model_cases(model_key: str, gold_map: dict) -> list:
    """Load raw outputs for a model."""
    fname = RAW_FILES.get(model_key)
    if not fname:
        return []
    path = os.path.join(OUTPUT_DIR, fname)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    results = []
    for d in data:
        case_id = d["case_id"]
        gold = gold_map.get(case_id, {})
        results.append({
            "case_id": case_id,
            "vignette": d.get("question", ""),
            "output": d.get("output", ""),
            "gold": gold,
            "model_used": d.get("model_used", ""),
        })
    return results


def sample_cases(cases: list, n: int) -> list:
    """Random sample n cases, skipping [ERROR] outputs."""
    valid = [c for c in cases if not c["output"].startswith("[ERROR]")]
    if len(valid) <= n:
        return valid
    random.seed(42)
    return random.sample(valid, n)


def run_llm_judge(evaluator: LLMJudgeEvaluator, cases: list) -> tuple:
    """Run both LLM judge and rule-based on cases."""
    llm_results = []
    rule_results = []

    for i, c in enumerate(cases):
        llm_scores = evaluator.evaluate_with_llm_judge(
            c["vignette"], c["output"], c["gold"]
        )
        if llm_scores:
            llm_results.append(llm_scores)
        else:
            llm_results.append(None)

        rule_scores = evaluator.evaluate_rule_based(c["output"], c["gold"])
        rule_results.append(rule_scores)

        if (i + 1) % 10 == 0:
            print(f"    ... {i+1}/{len(cases)} cases", flush=True)

    return llm_results, rule_results


def compare_scores(llm_results: list, rule_results: list) -> dict:
    """Compute comparison stats between LLM judge and rule-based."""
    dims = ["d1", "d2", "d3", "d4", "d5", "d6",
            "cot_faithfulness", "cot_completeness"]
    stats = {}
    for d in dims:
        llm_vals = [r[d] for r in llm_results if r and d in r]
        rule_vals = [r[d] for r in rule_results if d in r]
        if not llm_vals or not rule_vals:
            continue
        diffs = [llm_vals[i] - rule_vals[i] for i in range(len(llm_vals))
                 if i < len(rule_vals)]

        # Try to load reference rule-based scores from main evaluation
        stats[d] = {
            "llm_mean": round(np.mean(llm_vals), 3),
            "rule_mean": round(np.mean(rule_vals), 3),
            "mean_diff": round(np.mean(diffs), 3) if diffs else 0,
            "std_diff": round(np.std(diffs, ddof=1), 3) if diffs else 0,
            "correlation": round(np.corrcoef(
                [llm_vals[i] for i in range(min(len(llm_vals), len(rule_vals)))],
                [rule_vals[i] for i in range(min(len(llm_vals), len(rule_vals)))]
            )[0, 1], 3) if len(llm_vals) > 1 and len(rule_vals) > 1 else 0,
        }
    return stats


def main():
    print(f"LLM-as-Judge Evaluation Started: {datetime.now()}\n")

    gold_map = load_gold_standard()
    print(f"Loaded {len(gold_map)} gold-standard cases")

    # Wrap DeepSeek as judge
    def deepseek_judge(messages):
        return call_deepseek(messages, model="deepseek-chat",
                             temperature=0.1, max_tokens=1024)

    evaluator = LLMJudgeEvaluator(judge_model_func=deepseek_judge)

    all_results = {}

    for model_label in TARGET_MODELS:
        # Find model_key from label
        model_key = None
        for k, v in MODEL_LABELS.items():
            if v == model_label:
                model_key = k
                break
        if not model_key:
            continue

        cases = load_model_cases(model_key, gold_map)
        sampled = sample_cases(cases, SAMPLE_SIZE)
        n_skip = sum(1 for c in cases if c["output"].startswith("[ERROR]"))

        print(f"\n  {model_label}: {len(sampled)} cases sampled "
              f"(skipped {n_skip} errors)")

        if not sampled:
            continue

        llm_results, rule_results = run_llm_judge(evaluator, sampled)

        # Compute summaries
        valid_llm = [r for r in llm_results if r]
        llm_summary = compute_enhanced_summary(valid_llm) if valid_llm else {}
        rule_summary = compute_enhanced_summary(rule_results) if rule_results else {}
        comparison = compare_scores(valid_llm, rule_results)

        all_results[model_label] = {
            "n_sampled": len(sampled),
            "n_llm_success": len(valid_llm),
            "llm_summary": llm_summary,
            "rule_summary": rule_summary,
            "comparison": comparison,
            "detail": {
                "llm_scores": llm_results,
                "rule_scores": rule_results,
            },
        }

    # Print comparison table
    print(f"\n\n{'='*110}")
    print("LLM Judge vs Rule-Based Comparison")
    print(f"{'='*110}")
    print(f"{'Model':<22} {'N':<4} {'LLM-Overall':<12} {'Rule-Overall':<13} {'Δ Overall':<10} {'Δ D5':<8} {'Δ D6':<8}")
    print("-"*110)

    for model_label in TARGET_MODELS:
        if model_label not in all_results:
            continue
        r = all_results[model_label]
        comp = r.get("comparison", {})

        lo = r.get("llm_summary", {}).get("overall_score", 0)
        ro = r.get("rule_summary", {}).get("overall_score", 0)

        d5_diff = comp.get("d5", {}).get("mean_diff", 0)
        d6_diff = comp.get("d6", {}).get("mean_diff", 0)

        print(f"{model_label:<22} {r['n_llm_success']:<4} "
              f"{lo:<12.3f} {ro:<13.3f} {lo-ro:<+10.3f} "
              f"{d5_diff:<+8.3f} {d6_diff:<+8.3f}")

    print("\nDimension-level agreement (all models pooled):")
    dim_labels = {
        "d1": "D1-结构", "d2": "D2-方证", "d3": "D3-推理", "d4": "D4-症状",
        "d5": "D5-路径", "d6": "D6-对应",
        "cot_faithfulness": "CoT-F", "cot_completeness": "CoT-C",
    }
    pooled = {}
    for d in dim_labels:
        pooled[d] = {"llm": [], "rule": [], "diffs": []}

    for model_label in TARGET_MODELS:
        if model_label not in all_results:
            continue
        detail = all_results[model_label].get("detail", {})
        llm_list = detail.get("llm_scores", [])
        rule_list = detail.get("rule_scores", [])
        for i in range(min(len(llm_list), len(rule_list))):
            if not llm_list[i]:
                continue
            for d in dim_labels:
                if d in llm_list[i] and d in rule_list[i]:
                    pooled[d]["llm"].append(llm_list[i][d])
                    pooled[d]["rule"].append(rule_list[i][d])
                    pooled[d]["diffs"].append(llm_list[i][d] - rule_list[i][d])

    print(f"\n{'Dim':<12} {'LLM Mean':<10} {'Rule Mean':<10} {'Mean Δ':<8} {'Std Δ':<8} {'Corr':<6}")
    print("-"*60)
    for d, label in dim_labels.items():
        if not pooled[d]["llm"]:
            continue
        llm_mean = np.mean(pooled[d]["llm"])
        rule_mean = np.mean(pooled[d]["rule"])
        mean_d = np.mean(pooled[d]["diffs"])
        std_d = np.std(pooled[d]["diffs"], ddof=1)
        corr = np.corrcoef(pooled[d]["llm"], pooled[d]["rule"])[0, 1] if len(pooled[d]["llm"]) > 1 else 0
        print(f"{label:<12} {llm_mean:<10.3f} {rule_mean:<10.3f} {mean_d:<+8.3f} {std_d:<8.3f} {corr:<6.3f}")

    # Save full results
    out_path = os.path.join(ENHANCED_DIR, "llm_judge_comparison.json")
    # Strip detail scores for the saved file (keep summary only)
    save_data = {}
    for model_label, r in all_results.items():
        save_data[model_label] = {k: v for k, v in r.items() if k != "detail"}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)

    # Save full detail separately
    detail_path = os.path.join(ENHANCED_DIR, "llm_judge_detail.json")
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"Results saved: llm_judge_comparison.json")
    print(f"Full detail:   llm_judge_detail.json")
    print(f"LLM-as-Judge Evaluation Complete: {datetime.now()}")


if __name__ == "__main__":
    main()
