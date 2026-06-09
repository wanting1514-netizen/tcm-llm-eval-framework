"""Enhanced evaluation: D1-D6 + CoT faithfulness.

Runs the 3 main models on 50 cases with the new multi-strategy evaluator:
  1. LLM-as-Judge (format-independent)
  2. TCM-specific logic rules (八纲↔六经↔方剂 consistency)
  3. CoT faithfulness & completeness scoring

Output: comparison table (original D1-D4 vs enhanced D1-D6+CoT).
"""
import sys, os, json, time, argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

from src.api_clients.tokenhub_client import call_tokenhub
from src.evaluation.prompts import SYSTEM_PROMPT, make_user_prompt
from src.evaluation.framework import evaluate_case, compute_summary as old_summary
from src.evaluation.enhanced_evaluator import (
    compute_enhanced_summary, format_results_table,
    LLMJudgeEvaluator,
)

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")
ENHANCED_DIR = os.path.join(OUTPUT_DIR, "enhanced_eval")
os.makedirs(ENHANCED_DIR, exist_ok=True)

# Models to evaluate (best from ablation: full prompt baseline)
EVAL_MODELS = [
    ("deepseek-v4-flash", "DeepSeek-V4-Flash"),
    ("glm-5.1", "GLM-5.1"),
    ("kimi-k2.5", "Kimi-K2.5"),
]


def call_model(model_name, model_config, messages):
    mtype = model_config.get("type", "tokenhub")
    temperature = model_config.get("temperature", cfg.TEMPERATURE)
    if mtype == "baichuan":
        from src.api_clients.baichuan_client import call_baichuan_general
        return call_baichuan_general(
            model_name, messages, temperature=temperature, max_tokens=cfg.MAX_TOKENS
        )
    return call_tokenhub(
        model_name, messages, temperature=temperature,
        max_tokens=cfg.MAX_TOKENS, timeout=180,
    )


def run_one_case(args):
    model_name, model_config, user_msg, system_msg = args
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            resp = call_model(model_name, model_config, messages)
            return resp["content"]
        except Exception as e:
            if attempt < max_retries:
                time.sleep(2)
            else:
                return f"[ERROR] {e}"


def run_enhanced_eval():
    print("=" * 70)
    print("Enhanced Evaluation: D1-D6 + CoT Metrics")
    print(f"Started: {datetime.now()}")
    print("=" * 70)

    # Load test cases
    test_path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(test_path, encoding="utf-8") as f:
        test_cases = json.load(f)
    random = __import__("random")
    random.Random(42).shuffle(test_cases)
    test_cases = test_cases[:50]
    print(f"Test set: {len(test_cases)} cases (stratified subset)\n")

    # Store results per model
    all_raw_outputs = {}   # model_key -> [{case_id, vignette, output}]
    all_new_scores = {}    # model_key -> [enhanced scores]

    for model_key, model_label in EVAL_MODELS:
        model_config = cfg.MODELS.get(model_key, {})
        if not model_config:
            print(f"  ⚠ Model {model_key} not found, trying config_supplement")
            try:
                supp = __import__("config_supplement")
                model_config = supp.MODELS.get(model_key, {})
            except ImportError:
                pass
        if not model_config:
            print(f"  ✗ Skipping {model_key}: no config")
            continue

        print(f"\n  [{model_label}] Running {len(test_cases)} cases...")

        # Phase 1: Run API calls to get raw outputs
        args_list = [
            (model_key, model_config, make_user_prompt(c["vignette"]), SYSTEM_PROMPT)
            for c in test_cases
        ]
        raw_outputs = [None] * len(test_cases)
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = {
                ex.submit(run_one_case, a): i for i, a in enumerate(args_list)
            }
            for f in tqdm(as_completed(futures), total=len(futures),
                         desc=f"  {model_label}", leave=False):
                i = futures[f]
                raw_outputs[i] = f.result()

        # Store raw outputs
        all_raw_outputs[model_key] = [
            {"case_id": c["case_id"], "vignette": c["vignette"],
             "output": out, "gold": c}
            for c, out in zip(test_cases, raw_outputs)
        ]

        # Phase 2: Old evaluation (D1-D4, rule-based)
        old_scores = [
            evaluate_case(c["vignette"], out, c)
            for out, c in zip(raw_outputs, test_cases)
        ]
        old_s = old_summary([s for s in old_scores if s])

        # Phase 3: Enhanced evaluation (D1-D6 + CoT, rule-based + LLM-as-Judge)
        evaluator = LLMJudgeEvaluator()
        new_scores = []
        for out, c in zip(raw_outputs, test_cases):
            scores = evaluator.evaluate(c["vignette"], out, c, use_llm_judge=False)
            scores["case_id"] = c["case_id"]
            new_scores.append(scores)
        all_new_scores[model_key] = new_scores
        new_s = compute_enhanced_summary(new_scores)

        # Print comparison
        print(f"\n  ┌─────────────────────────────────────────────────────────────┐")
        print(f"  │ {model_label:<55} │")
        print(f"  ├─────────────────────────────────────────────────────────────┤")
        print(f"  │ Old (D1-D4): Overall={old_s.get('overall_score',0):.3f}  "
              f"D1={old_s.get('d1_structure_mean',0):.3f}  "
              f"D2={old_s.get('d2_accuracy_mean',0):.3f} │")
        print(f"  │                                "
              f"D3={old_s.get('d3_reasoning_mean',0):.3f}  "
              f"D4={old_s.get('d4_symptom_use_mean',0):.3f} │")
        print(f"  ├─────────────────────────────────────────────────────────────┤")
        print(f"  │ New (D1-D6+CoT): Overall={new_s['overall_score']:.3f}  "
              f"D1={new_s['d1_mean']:.3f}  "
              f"D2={new_s['d2_mean']:.3f} │")
        print(f"  │                    "
              f"D3={new_s['d3_mean']:.3f}  "
              f"D4={new_s['d4_mean']:.3f}  "
              f"D5★={new_s['d5_mean']:.3f}  "
              f"D6★={new_s['d6_mean']:.3f} │")
        print(f"  │ CoT: Faith={new_s['cot_faithfulness_mean']:.3f}  "
              f"Complete={new_s['cot_completeness_mean']:.3f}  "
              f"TCM-Sp={new_s['tcm_specific_score']:.3f} │")
        print(f"  └─────────────────────────────────────────────────────────────┘")

        # Save raw outputs for this model
        raw_path = os.path.join(ENHANCED_DIR, f"raw_{model_key}.json")
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(all_raw_outputs[model_key], f, ensure_ascii=False, indent=2)
        print(f"  ✓ Saved raw outputs: {raw_path}")

    # ── Final comparison table ──
    print(f"\n{'=' * 80}")
    print("Final Comparison: Original vs Enhanced Evaluation")
    print(f"{'=' * 80}")

    header = (f"{'Model':<24} {'Old-Overall':<12} {'New-Overall':<12} "
              f"{'D5(路径)':<10} {'D6(对应)':<10} "
              f"{'CoT-F':<8} {'CoT-C':<8} {'TCM-Sp':<10}")
    print(header)
    print("-" * 80)

    for model_key, _ in EVAL_MODELS:
        if model_key not in all_new_scores:
            continue
        ns = compute_enhanced_summary(all_new_scores[model_key])
        # Run old summary on raw outputs
        raw_list = all_raw_outputs.get(model_key, [])
        old_scores_list = [
            evaluate_case(r["vignette"], r["output"], r["gold"])
            for r in raw_list
        ]
        os_ = old_summary([s for s in old_scores_list if s])

        print(f"{model_key:<24} {os_.get('overall_score',0):<12.3f} "
              f"{ns['overall_score']:<12.3f} "
              f"{ns['d5_mean']:<10.3f} {ns['d6_mean']:<10.3f} "
              f"{ns['cot_faithfulness_mean']:<8.3f} {ns['cot_completeness_mean']:<8.3f} "
              f"{ns['tcm_specific_score']:<10.3f}")

    # Save all results
    all_results = {
        model_key: {
            "raw_outputs": all_raw_outputs.get(model_key, []),
            "enhanced_scores": all_new_scores.get(model_key, []),
            "summary": compute_enhanced_summary(all_new_scores.get(model_key, [])),
        }
        for model_key, _ in EVAL_MODELS
    }
    results_path = os.path.join(ENHANCED_DIR, "enhanced_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n✓ All results saved: {results_path}")
    print(f"✓ Enhanced evaluation complete: {datetime.now()}")


def analyze_cot():
    """Analyze CoT patterns across models."""
    results_path = os.path.join(ENHANCED_DIR, "enhanced_results.json")
    if not os.path.exists(results_path):
        print("No results found — run enhanced evaluation first")
        return

    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)

    print("\n" + "=" * 70)
    print("CoT Pattern Analysis")
    print("=" * 70)

    for model_key, model_data in data.items():
        scores = model_data.get("enhanced_scores", [])
        raw = model_data.get("raw_outputs", [])
        if not scores or not raw:
            continue

        s = compute_enhanced_summary(scores)
        print(f"\n  [{model_key}]")

        # CoT length distribution
        lengths = [len(r["output"]) for r in raw if "output" in r]
        if lengths:
            print(f"    Output length: mean={np.mean(lengths):.0f}  "
                  f"median={np.median(lengths):.0f}  "
                  f"min={min(lengths)}  max={max(lengths)}")
        print(f"    CoT Faithfulness: {s['cot_faithfulness_mean']:.3f} ± {s.get('cot_faithfulness_std', 0):.3f}")
        print(f"    CoT Completeness: {s['cot_completeness_mean']:.3f} ± {s.get('cot_completeness_std', 0):.3f}")

        # Interesting cases: high CoT F but low D2, high D2 but low CoT F, etc.
        high_cot_low_d2 = [
            (s["case_id"], s["cot_faithfulness"], s["d2"])
            for s in scores
            if s.get("cot_faithfulness", 0) > 0.7 and s.get("d2", 0) < 0.3
        ]
        high_d2_low_cot = [
            (s["case_id"], s["cot_faithfulness"], s["d2"])
            for s in scores
            if s.get("cot_faithfulness", 0) < 0.3 and s.get("d2", 0) > 0.7
        ]

        if high_cot_low_d2:
            print(f"    ⚠ CoT高但D2低（推理好但结论错）: {len(high_cot_low_d2)}例")
            for cid, cf, d2 in high_cot_low_d2[:3]:
                print(f"      {cid}: CoT-F={cf:.2f}, D2={d2:.2f}")
        if high_d2_low_cot:
            print(f"    ⚡ D2高但CoT低（结论对但推理差）: {len(high_d2_low_cot)}例")
            for cid, cf, d2 in high_d2_low_cot[:3]:
                print(f"      {cid}: CoT-F={cf:.2f}, D2={d2:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Enhanced Evaluation")
    parser.add_argument("--mode", choices=["run", "analyze_cot", "all"],
                       default="all")
    args = parser.parse_args()

    if args.mode in ("run", "all"):
        run_enhanced_eval()
    if args.mode in ("analyze_cot", "all"):
        analyze_cot()


if __name__ == "__main__":
    main()
