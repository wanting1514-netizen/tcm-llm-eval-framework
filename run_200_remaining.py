"""Continue 200-case evaluation for remaining models only."""
import sys, os, json, time, glob
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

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

def main():
    # Find which models already have raw_200 files
    existing = set()
    for f in glob.glob(os.path.join(OUTPUT_DIR, "raw_200_*.json")):
        key = os.path.basename(f).replace("raw_200_", "").replace(".json", "")
        existing.add(key)

    # Only run models that DON'T have raw files yet (TokenHub ones)
    remaining = []
    all_models = list(cfg.MODELS.items())
    for model_name, model_config in all_models:
        if model_config.get("type") != "tokenhub":
            continue  # Skip Baichuan models (quota exhausted)
        safe = model_name.replace("-", "_").replace(".", "_")
        if safe not in existing:
            remaining.append((model_name, model_config))

    if not remaining:
        print("All models already have raw data!")
        return

    print("=" * 50)
    print(f"Running remaining {len(remaining)} TokenHub models on 200 cases")
    print(f"Remaining: {[m[0] for m in remaining]}")
    print(f"Started: {datetime.now()}")
    print("=" * 50)

    test_path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(test_path) as f:
        test_cases = json.load(f)

    for model_name, model_config in remaining:
        label = model_config.get("label", model_name)
        print(f"\n  [{label}] Running {len(test_cases)} cases...")
        results = []
        args_list = [(model_name, model_config, c) for c in test_cases]
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = [ex.submit(evaluate_one_case, a) for a in args_list]
            for f in tqdm(as_completed(futures), total=len(futures), desc=f"  {label}", leave=False):
                results.append(f.result())
        results.sort(key=lambda r: r["case_id"])

        safe = model_name.replace("-", "_").replace(".", "_")
        raw_path = os.path.join(OUTPUT_DIR, f"raw_200_{safe}.json")
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        errors = sum(1 for r in results if r["output"].startswith("[ERROR]"))
        print(f"  ✓ {label}: {len(results)} results, {errors} errors")

    print(f"\nCompleted: {datetime.now()}")
    print(f"Remaining models done! Run rescore_200.py to compute scores.")

if __name__ == "__main__":
    main()
