"""Ablation experiments for TCM LLM evaluation framework.

Modes:
  1. prompt     — Compare prompt variants (full vs minimal vs no-structure)
  2. temperature — Compare temperature settings (0.1–1.0)
  3. dimension   — Reweight scoring dimensions (no API calls needed)
"""
import sys, os, json, time, argparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as cfg

from src.api_clients.tokenhub_client import call_tokenhub
from src.api_clients.baichuan_client import call_baichuan_medical, call_baichuan_general
from src.evaluation.prompts import SYSTEM_PROMPT, make_user_prompt
from src.evaluation.framework import evaluate_case, compute_summary

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")
ABLATION_DIR = os.path.join(OUTPUT_DIR, "ablation")
os.makedirs(ABLATION_DIR, exist_ok=True)

# ── Which models to test on ──
ABLATION_MODELS = [
    ("deepseek-v4-flash", "DeepSeek-V4-Flash"),
    ("glm-5.1", "GLM-5.1"),
    ("kimi-k2.5", "Kimi-K2.5"),
]

# ── Prompt variants ──
MINIMAL_SYSTEM = "你是一位资深中医经方专家。请根据患者症状辨证论治，并推荐最合适的经方。直接给出你的分析和结论。"

NO_STRUCTURE_PROMPT = """你是一位资深中医经方专家，擅长六经辨证。请根据患者描述的症状进行辨证论治。

分析患者的核心症状及其临床意义，判断八纲（表里、寒热、虚实、阴阳）和六经归属（太阳、少阳、阳明、太阴、少阴、厥阴），给出证型名称，并推荐最合适的经方。

只基于提供的症状进行辨证，推荐《伤寒论》《金匮要略》中的经方。"""

FEW_SHOT_EXAMPLE = """

【示例】
患者：患者发热恶寒，有汗出，恶风，脉浮缓，鼻塞。
分析：发热恶寒提示病在表；有汗出、恶风、脉浮缓为太阳中风典型脉证。
八纲：表证、虚证。
六经：太阳病。
证型：太阳中风证。
经方：桂枝汤。
"""

PROMPT_VARIANTS = {
    "full": {
        "system": SYSTEM_PROMPT,
        "user_prefix": "",
        "desc": "Full structured prompt (baseline)",
    },
    "minimal": {
        "system": MINIMAL_SYSTEM,
        "user_prefix": "",
        "desc": "Minimal prompt (no structure guidance)",
    },
    "no_structure": {
        "system": NO_STRUCTURE_PROMPT,
        "user_prefix": "",
        "desc": "Content instructions, no format requirement",
    },
    "with_fewshot": {
        "system": SYSTEM_PROMPT,
        "user_prefix": FEW_SHOT_EXAMPLE + "\n\n现在请对以下患者进行辨证论治：\n\n",
        "desc": "Full prompt + few-shot example",
    },
}

TEMPERATURES = [0.1, 0.3, 0.5, 0.7, 1.0]
TEMP_REP_MODEL = "qwen3.5-plus"  # representative model for temp ablation


# ── API dispatch ──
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


def evaluate_model_on_cases(model_key, model_config, test_cases, system_prompt, user_prefix="", n_workers=3):
    """Run API calls + scoring for one model+prompt combination."""
    label = model_config.get("label", model_key)
    results = []
    args_list = [
        (model_key, model_config, user_prefix + make_user_prompt(c["vignette"]), system_prompt)
        for c in test_cases
    ]
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(run_one_case, a): a for a in args_list}
        for f in tqdm(as_completed(futures), total=len(futures), desc=f"  {label}", leave=False):
            results.append(f.result())
    # Re-sort aligned with test_cases
    scores = [evaluate_case(c["vignette"], output, c) for output, c in zip(results, test_cases)]
    valid = [s for s in scores if s is not None]
    summary = compute_summary(valid)
    return summary, scores


# ═══════════════════════════════════════════════
# Experiment 1: Prompt Ablation
# ═══════════════════════════════════════════════
def run_prompt_ablation():
    print("=" * 60)
    print("Experiment 1: Prompt Ablation")
    print("=" * 60)

    test_path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(test_path, encoding="utf-8") as f:
        test_cases = json.load(f)
    n_show = 50  # Use 50 cases for faster ablation (stratified subset)
    random = __import__("random")
    random.Random(42).shuffle(test_cases)
    test_cases = test_cases[:n_show]
    print(f"Test set: {len(test_cases)} cases (stratified subset)")

    results_path = os.path.join(ABLATION_DIR, "prompt_ablation.json")
    results = []

    for var_name, variant in PROMPT_VARIANTS.items():
        for model_key, _ in ABLATION_MODELS:
            model_config = cfg.MODELS.get(model_key, {})
            if not model_config:
                supp_cfg = __import__("config_supplement")
                model_config = supp_cfg.MODELS.get(model_key, {})
            if not model_config:
                print(f"  ⚠ Model {model_key} not found in config, skipping")
                continue
            label = model_config.get("label", model_key)
            print(f"\n  [{var_name}] {label} ({variant['desc']})...")
            try:
                summary, scores = evaluate_model_on_cases(
                    model_key, model_config, test_cases,
                    variant["system"], variant["user_prefix"]
                )
                result = {"variant": var_name, "variant_desc": variant["desc"],
                          "model_key": model_key, "model_label": label, "summary": summary}
                print(f"    Overall={summary.get('overall_score', 'N/A'):.4f}  D2={summary.get('d2_accuracy_mean', 'N/A'):.4f}")
            except Exception as e:
                print(f"    ❌ FAILED: {e}")
                result = {"variant": var_name, "variant_desc": variant["desc"],
                          "model_key": model_key, "model_label": label, "summary": {}, "error": str(e)}
            results.append(result)
            # Save incrementally
            with open(results_path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

    # Final report
    print(f"\n{'='*70}")
    print("Prompt Ablation Results")
    print(f"{'='*70}")
    print(f"{'Variant':<18} {'Model':<20} {'Overall':<10} {'D1':<8} {'D2':<8} {'D3':<8} {'D4':<8}")
    print('-' * 70)
    for r in results:
        if not r.get("summary"):
            print(f"{r['variant']:<18} {r['model_label']:<20} {'ERROR':<10}")
            continue
        s = r["summary"]
        print(f"{r['variant']:<18} {r['model_label']:<20} {s.get('overall_score',0):<10.4f} "
              f"{s.get('d1_structure_mean',0):<8.3f} {s.get('d2_accuracy_mean',0):<8.3f} "
              f"{s.get('d3_reasoning_mean',0):<8.3f} {s.get('d4_symptom_use_mean',0):<8.3f}")

    print(f"\nSaved: {results_path}")


# ═══════════════════════════════════════════════
# Experiment 2: Temperature Ablation
# ═══════════════════════════════════════════════
def run_temperature_ablation():
    print("\n" + "=" * 60)
    print("Experiment 2: Temperature Ablation")
    print("=" * 60)

    test_path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(test_path, encoding="utf-8") as f:
        test_cases = json.load(f)
    random = __import__("random")
    random.Random(42).shuffle(test_cases)
    test_cases = test_cases[:50]

    model_config = cfg.MODELS.get(TEMP_REP_MODEL, {})
    label = model_config.get("label", TEMP_REP_MODEL)
    print(f"Model: {label}, Cases: {len(test_cases)}")

    results = []
    for temp in TEMPERATURES:
        print(f"\n  Temperature = {temp}...")
        # Override temperature
        orig_config = model_config.copy()
        model_config["temperature"] = temp

        summary, scores = evaluate_model_on_cases(
            TEMP_REP_MODEL, model_config, test_cases,
            SYSTEM_PROMPT, ""
        )
        result = {
            "temperature": temp,
            "model_key": TEMP_REP_MODEL,
            "model_label": label,
            "summary": summary,
            "scores": scores,
        }
        results.append(result)
        print(f"    Overall={summary.get('overall_score', 'N/A'):.4f}  D2={summary.get('d2_accuracy_mean', 'N/A'):.4f}")

        model_config["temperature"] = orig_config.get("temperature", cfg.TEMPERATURE)

    print(f"\n{'='*60}")
    print("Temperature Ablation Results")
    print(f"{'='*60}")
    print(f"{'Temp':<8} {'Overall':<10} {'D1':<8} {'D2':<8} {'D3':<8} {'D4':<8} {'D2 Std':<8}")
    print('-' * 60)
    for r in results:
        s = r["summary"]
        d2_values = [sc["d2_formula_accuracy"] for sc in r["scores"] if sc]
        d2_std = np.std(d2_values) if d2_values else 0
        print(f"{r['temperature']:<8.1f} {s.get('overall_score',0):<10.4f} "
              f"{s.get('d1_structure_mean',0):<8.3f} {s.get('d2_accuracy_mean',0):<8.3f} "
              f"{s.get('d3_reasoning_mean',0):<8.3f} {s.get('d4_symptom_use_mean',0):<8.3f} "
              f"{d2_std:<8.3f}")

    path = os.path.join(ABLATION_DIR, "temperature_ablation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════
# Experiment 3: Dimension Ablation (no API)
# ═══════════════════════════════════════════════
def run_dimension_ablation():
    from collections import OrderedDict
    import glob
    print("\n" + "=" * 60)
    print("Experiment 3: Dimension Ablation")
    print("=" * 60)

    # Load existing scores from the 200-case run (fall back to 50-case)

    score_files = glob.glob(os.path.join(OUTPUT_DIR, "scores_200_*.json"))
    if not score_files:
        score_files = glob.glob(os.path.join(OUTPUT_DIR, "scores_*.json"))
        score_files = [f for f in score_files if "supp_" not in os.path.basename(f)
                       and "200_" not in os.path.basename(f)]
        supp_files = glob.glob(os.path.join(OUTPUT_DIR, "scores_supp_*.json"))
        score_files.extend(supp_files)

    MODEL_LABELS = {
        "Baichuan_M3": "Baichuan-M3", "Baichuan_M2": "Baichuan-M2",
        "Baichuan_M3_Plus": "Baichuan-M3-Plus", "Baichuan4_Turbo": "Baichuan4-Turbo",
        "deepseek_v3_2": "DeepSeek-V3.2", "deepseek_v4_flash": "DeepSeek-V4-Flash",
        "glm_5": "GLM-5", "glm_5_1": "GLM-5.1",
        "kimi_k2_5": "Kimi-K2.5", "kimi_k2_6": "Kimi-K2.6",
        "minimax_m2_7": "MiniMax-M2.7", "qwen3_5_plus": "Qwen3.5-Plus",
        "hy3_preview": "Hy3-Preview",
    }

    # Dimension weighting schemes
    schemes = OrderedDict([
        ("equal_all",   [0.25, 0.25, 0.25, 0.25]),
        ("d2_only",     [0.00, 1.00, 0.00, 0.00]),
        ("d2_weighted", [0.15, 0.55, 0.15, 0.15]),
        ("d1_d2_only",  [0.50, 0.50, 0.00, 0.00]),
        ("d2_d3_only",  [0.00, 0.50, 0.50, 0.00]),
        ("d2_d4_only",  [0.00, 0.50, 0.00, 0.50]),
        ("no_d2",       [0.33, 0.00, 0.33, 0.33]),
    ])

    rows = []
    for fpath in sorted(score_files):
        fname = os.path.basename(fpath)
        key = fname.replace("scores_200_", "").replace("scores_supp_", "").replace(".json", "")
        with open(fpath, encoding="utf-8") as f:
            data = json.load(f)
        label = MODEL_LABELS.get(key, key)
        per_case = data["per_case"]

        for scheme_name, weights in schemes.items():
            weighted = []
            for c in per_case:
                w = (c["d1_structure"] * weights[0] + c["d2_formula_accuracy"] * weights[1] +
                     c["d3_reasoning"] * weights[2] + c["d4_symptom_use"] * weights[3])
                weighted.append(w)
            rows.append({
                "model": label, "model_key": key,
                "scheme": scheme_name,
                "score": round(np.mean(weighted), 4),
                "std": round(np.std(weighted, ddof=1), 4),
            })

    # Print summary table
    print(f"\n{'Model':<22} {'Equal All':<10} {'D2 Only':<10} {'D2 Weighted':<12} {'No D2':<10} {'Rank Δ':<8}")
    print('-' * 70)

    models_in_data = sorted(set(r["model"] for r in rows))

    for model in models_in_data:
        model_rows = [r for r in rows if r["model"] == model]
        get_s = lambda s: next((r["score"] for r in model_rows if r["scheme"] == s), 0)
        eq = get_s("equal_all")
        d2o = get_s("d2_only")
        d2w = get_s("d2_weighted")
        nd2 = get_s("no_d2")

        # Rank delta: equal_all rank vs d2_only rank
        eq_rank = sorted([(r["model"], r["score"]) for r in rows if r["scheme"] == "equal_all"],
                         key=lambda x: -x[1])
        d2_rank = sorted([(r["model"], r["score"]) for r in rows if r["scheme"] == "d2_only"],
                         key=lambda x: -x[1])
        eq_pos = next(i for i, (m, s) in enumerate(eq_rank) if m == model)
        d2_pos = next(i for i, (m, s) in enumerate(d2_rank) if m == model)
        rank_delta = d2_pos - eq_pos

        print(f"{model:<22} {eq:<10.4f} {d2o:<10.4f} {d2w:<12.4f} {nd2:<10.4f} {rank_delta:+d}")

    # Save
    path = os.path.join(ABLATION_DIR, "dimension_ablation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {path}")


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Ablation experiments")
    parser.add_argument("--mode", choices=["prompt", "temperature", "dimension", "all"],
                       default="all", help="Which ablation to run")
    args = parser.parse_args()

    print("=" * 60)
    print("TCM LLM Evaluation — Ablation Experiments")
    print(f"Started: {datetime.now()}")
    print("=" * 60)

    if args.mode in ("prompt", "all"):
        run_prompt_ablation()
    if args.mode in ("temperature", "all"):
        run_temperature_ablation()
    if args.mode in ("dimension", "all"):
        run_dimension_ablation()

    print(f"\n{'='*60}")
    print(f"All ablation experiments complete: {datetime.now()}")
    print(f"Output: {ABLATION_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
