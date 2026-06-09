"""Expanded evaluation (200 cases) for the 4 supplement TokenHub models."""
import sys, os, json, time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config_supplement as cfg

from src.api_clients.tokenhub_client import call_tokenhub
from src.evaluation.prompts import SYSTEM_PROMPT, make_user_prompt
from src.evaluation.framework import evaluate_case, compute_summary

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")

def call_model(model_name, model_config, messages):
    temperature = model_config.get("temperature", cfg.TEMPERATURE)
    return call_tokenhub(model_name, messages, temperature=temperature,
                         max_tokens=cfg.MAX_TOKENS, timeout=180)

def evaluate_one_case(args):
    model_name, model_config, case = args
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": make_user_prompt(case["vignette"])},
    ]
    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            resp = call_model(model_name, model_config, messages)
            return {
                "case_id": case["case_id"],
                "question": case["vignette"],
                "output": resp["content"],
                "reasoning_content": resp.get("reasoning_content", ""),
                "model_used": resp.get("model", model_name),
            }
        except Exception as e:
            if attempt < max_retries:
                time.sleep(2)
            else:
                return {
                    "case_id": case["case_id"],
                    "question": case["vignette"],
                    "output": f"[ERROR] {e}",
                    "reasoning_content": "", "model_used": model_name,
                }

def evaluate_single_model(model_name, model_config, test_cases):
    label = model_config.get("label", model_name)
    print(f"\n  [{label}] Evaluating {len(test_cases)} cases...")
    results = []
    args_list = [(model_name, model_config, c) for c in test_cases]
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(evaluate_one_case, args) for args in args_list]
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"  {label}", leave=False):
            results.append(f.result())
    results.sort(key=lambda r: r["case_id"])
    return results

def main():
    print("=" * 60)
    print("200例评估 - 补充模型组 (4 models)")
    print(f"开始: {datetime.now()}")
    print("=" * 60)

    test_path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(test_path, encoding="utf-8") as f:
        test_cases = json.load(f)
    print(f"\n[1/3] 加载测试集: {len(test_cases)} cases")

    print("[2/3] 运行API评估...")
    all_raw = {}
    for model_name, model_config in cfg.MODELS.items():
        raw = evaluate_single_model(model_name, model_config, test_cases)
        safe = model_name.replace("-", "_").replace(".", "_")
        raw_path = os.path.join(OUTPUT_DIR, f"raw_200_{safe}.json")
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False, indent=2)
        all_raw[model_name] = raw
        print(f"  ✓ {model_config.get('label', model_name)}: {len(raw)} results")

    print("[3/3] 评分计算...")
    case_lookup = {c["case_id"]: c for c in test_cases}

    for model_name in cfg.MODELS:
        raw = all_raw.get(model_name, [])
        model_config = cfg.MODELS[model_name]
        scores = []
        for r in raw:
            c = case_lookup.get(r["case_id"])
            if c is not None:
                s = evaluate_case(r["question"], r["output"], c, r.get("reasoning_content", ""))
                scores.append(s)
        valid = [s for s in scores if s is not None]
        summary = compute_summary(valid) if valid else {}
        safe = model_name.replace("-", "_").replace(".", "_")
        score_path = os.path.join(OUTPUT_DIR, f"scores_200_{safe}.json")
        with open(score_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_case": scores}, f, ensure_ascii=False, indent=2)
        print(f"  ✓ {model_config['label']}: 综合={summary.get('overall_score', 'N/A'):.3f}")

    print(f"\n完成: {datetime.now()}")

if __name__ == "__main__":
    main()
