"""Expanded evaluation (200 cases) for the 9 main models (Baichuan + 5 TokenHub)."""
import sys, os, json, time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

from src.api_clients.tokenhub_client import call_tokenhub
from src.api_clients.baichuan_client import call_baichuan_medical, call_baichuan_general
from src.evaluation.prompts import SYSTEM_PROMPT, make_user_prompt
from src.evaluation.framework import evaluate_case, compute_summary

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")

def call_model(model_name, model_config, messages):
    mtype = model_config.get("type", "tokenhub")
    temperature = model_config.get("temperature", cfg.TEMPERATURE)
    if mtype == "baichuan":
        api = model_config.get("api", "medical")
        if api == "general":
            return call_baichuan_general(model_name, messages, temperature=temperature,
                                          max_tokens=cfg.MAX_TOKENS)
        else:
            return call_baichuan_medical(model_name, messages, temperature=temperature,
                                          max_tokens=cfg.MAX_TOKENS)
    else:
        return call_tokenhub(model_name, messages, temperature=temperature,
                             max_tokens=cfg.MAX_TOKENS, timeout=180)

def evaluate_one_case(args):
    model_name, model_config, case = args
    supports_system = model_config.get("supports_system", True)
    user_msg = make_user_prompt(case["vignette"])
    if supports_system:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
    else:
        # Merge system into user message (Baichuan-M3-Plus limitation)
        messages = [
            {"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user_msg}"},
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
    print("200例评估 - 主模型组 (9 models)")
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
    # Build case_id → test_case lookup for correct alignment
    case_lookup = {c["case_id"]: c for c in test_cases}

    for model_name in cfg.MODELS:
        raw = all_raw.get(model_name, [])
        model_config = cfg.MODELS[model_name]
        if len(raw) != len(test_cases):
            print(f"  ⚠ {model_config['label']}: 结果数({len(raw)})≠测试集({len(test_cases)})")
        # Align by case_id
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

    # Quick ranking
    print(f"\n{'='*70}")
    print(f"200例评估排名 (主模型组)")
    print(f"{'='*70}")
    print(f"{'模型':<28} {'综合':<8} {'D2':<8}")
    print('-' * 42)
    rankings = []
    for model_name in cfg.MODELS:
        safe = model_name.replace("-", "_").replace(".", "_")
        path = os.path.join(OUTPUT_DIR, f"scores_200_{safe}.json")
        with open(path) as f:
            s = json.load(f)["summary"]
        rankings.append((cfg.MODELS[model_name]["label"], s.get("overall_score", 0), s.get("d2_accuracy_mean", 0)))
    rankings.sort(key=lambda x: -x[1])
    for label, overall, d2 in rankings:
        print(f"{label:<28} {overall:<8.3f} {d2:<8.3f}")
    print(f"\n完成: {datetime.now()}")

if __name__ == "__main__":
    main()
