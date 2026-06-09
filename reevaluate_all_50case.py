"""Re-evaluate all 13 models with enhanced framework using 50-case clean data."""
import sys, os, json, glob
from datetime import datetime
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.evaluation.framework import evaluate_case, compute_summary as old_summary
from src.evaluation.enhanced_evaluator import (
    LLMJudgeEvaluator, compute_enhanced_summary,
)

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")

MODEL_LABELS = {
    "Baichuan_M2": "Baichuan-M2",
    "Baichuan_M3": "Baichuan-M3",
    "Baichuan_M3_Plus": "Baichuan-M3-Plus",
    "Baichuan4_Turbo": "Baichuan4-Turbo",
    "deepseek_v3.2": "DeepSeek-V3.2",
    "deepseek_v4_flash": "DeepSeek-V4-Flash",
    "glm_5": "GLM-5",
    "glm_5_1": "GLM-5.1",
    "hy3_preview": "Hy3-Preview",
    "kimi_k2.5": "Kimi-K2.5",
    "kimi_k2_6": "Kimi-K2.6",
    "minimax_m2.7": "MiniMax-M2.7",
    "qwen3.5_plus": "Qwen3.5-Plus",
}

# 50-case clean raw files
RAW_FILES = {
    "raw_Baichuan4_Turbo.json": "Baichuan4_Turbo",
    "raw_Baichuan_M2.json": "Baichuan_M2",
    "raw_Baichuan_M3.json": "Baichuan_M3",
    "raw_Baichuan_M3_Plus.json": "Baichuan_M3_Plus",
    "raw_deepseek_v3.2.json": "deepseek_v3.2",
    "raw_glm_5.json": "glm_5",
    "raw_kimi_k2.5.json": "kimi_k2.5",
    "raw_minimax_m2.7.json": "minimax_m2.7",
    "raw_qwen3.5_plus.json": "qwen3.5_plus",
    "raw_supp_deepseek_v4_flash.json": "deepseek_v4_flash",
    "raw_supp_glm_5_1.json": "glm_5_1",
    "raw_supp_hy3_preview.json": "hy3_preview",
    "raw_supp_kimi_k2_6.json": "kimi_k2_6",
}

def load_gold_standard():
    # IMPORTANT: Use original 50-case test set, NOT test_set_expanded.json
    # which has different gold formulas for the same case_ids.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(script_dir, "data", "test_set.json")
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    return {c["case_id"]: c for c in cases}

def load_raw_outputs(raw_path, gold_map):
    with open(raw_path, encoding="utf-8") as f:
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

def run_enhanced_on_model(model_key, label, cases):
    evaluator = LLMJudgeEvaluator()
    old_results = []
    enhanced_results = []
    for c in cases:
        old = evaluate_case(c["vignette"], c["output"], c["gold"])
        if old:
            old_results.append(old)
        enhanced = evaluator.evaluate(c["vignette"], c["output"], c["gold"], use_llm_judge=False)
        enhanced["case_id"] = c["case_id"]
        enhanced_results.append(enhanced)
    old_s = old_summary(old_results) if old_results else {}
    new_s = compute_enhanced_summary(enhanced_results) if enhanced_results else {}
    return {
        "model_key": model_key, "label": label,
        "n_cases": len(cases),
        "old": old_s, "new": new_s,
        "old_scores": old_results, "new_scores": enhanced_results,
    }

def print_comparison_table(all_results):
    print(f"\n{'='*120}")
    print("Enhanced Evaluation: D1-D6 + CoT (All 13 Models, 50-Case Clean Data)")
    print(f"{'='*120}")
    header = (f"{'Model':<22} {'Cases':<6} {'Old-Eq':<8} {'New-Eq':<8} "
              f"{'D1':<6} {'D2':<6} {'D3':<6} {'D4':<6} "
              f"{'D5★':<6} {'D6★':<6} {'CoT-F':<7} {'CoT-C':<7} {'TCM-Sp':<8}")
    print(header)
    print("-"*120)
    sorted_results = sorted(all_results, key=lambda r: r["new"].get("overall_score", 0), reverse=True)
    for r in sorted_results:
        o, n = r["old"], r["new"]
        print(f"{r['label']:<22} {r['n_cases']:<6} "
              f"{o.get('overall_score',0):<8.3f} {n.get('overall_score',0):<8.3f} "
              f"{n.get('d1_mean',0):<6.3f} {n.get('d2_mean',0):<6.3f} "
              f"{n.get('d3_mean',0):<6.3f} {n.get('d4_mean',0):<6.3f} "
              f"{n.get('d5_mean',0):<6.3f} {n.get('d6_mean',0):<6.3f} "
              f"{n.get('cot_faithfulness_mean',0):<7.3f} {n.get('cot_completeness_mean',0):<7.3f} "
              f"{n.get('tcm_specific_score',0):<8.3f}")
    old_ov = [r["old"].get("overall_score",0) for r in all_results if r["old"]]
    new_ov = [r["new"].get("overall_score",0) for r in all_results if r["new"]]
    print(f"\n  Old D1-D4 mean={np.mean(old_ov):.3f}  New D1-D6 mean={np.mean(new_ov):.3f}")

def run():
    print(f"50-Case Enhanced Re-evaluation: {datetime.now()}\n")
    gold_map = load_gold_standard()
    print(f"Loaded {len(gold_map)} gold-standard cases\n")
    all_results = []
    for fname, model_key in RAW_FILES.items():
        raw_path = os.path.join(OUTPUT_DIR, fname)
        if not os.path.exists(raw_path):
            print(f"  ⚠ Missing: {fname}")
            continue
        label = MODEL_LABELS.get(model_key, model_key)
        cases = load_raw_outputs(raw_path, gold_map)
        n_valid = sum(1 for c in cases if not c["output"].startswith("[ERROR]"))
        print(f"  {label:<22} {len(cases):>4} cases ({n_valid:>3} valid)")
        result = run_enhanced_on_model(model_key, label, cases)
        all_results.append(result)
    print_comparison_table(all_results)
    out_path = os.path.join(OUTPUT_DIR, "enhanced_eval", "all_models_enhanced.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Results saved: {out_path}")
    print(f"Complete: {datetime.now()}")

if __name__ == "__main__":
    run()
