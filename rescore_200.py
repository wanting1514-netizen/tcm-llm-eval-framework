"""Re-score all existing raw_200_*.json results with correct case_id alignment."""
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.evaluation.framework import evaluate_case, compute_summary
import config, config_supplement

OUTPUT_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/output")

def main():
    print("=" * 50)
    print("Re-scoring all 200-case results (with correct alignment)")
    print("=" * 50)

    # Load test cases
    test_path = os.path.join(OUTPUT_DIR, "test_set_expanded.json")
    with open(test_path) as f:
        test_cases = json.load(f)
    case_lookup = {c["case_id"]: c for c in test_cases}
    print(f"Test cases: {len(test_cases)}")

    # Merge all model configs
    all_configs = {}
    all_configs.update(config.MODELS)
    all_configs.update(config_supplement.MODELS)

    # Find all raw_200 files
    raw_files = glob.glob(os.path.join(OUTPUT_DIR, "raw_200_*.json"))
    print(f"Raw files found: {len(raw_files)}")

    rankings = []
    for fpath in sorted(raw_files):
        fname = os.path.basename(fpath)
        key = fname.replace("raw_200_", "").replace(".json", "")
        # Map back to original model key
        model_key = None
        for mk in all_configs:
            safe = mk.replace("-", "_").replace(".", "_")
            if safe == key:
                model_key = mk
                break
        if not model_key:
            model_key = key

        model_config = all_configs.get(model_key, {"label": key})
        label = model_config.get("label", key)

        with open(fpath) as f:
            raw = json.load(f)

        # Handle Baichuan-M3-Plus raw format difference
        # (it was re-run successfully with fix, so outputs should have case_id)
        # Check quality
        errors = sum(1 for r in raw if r["output"].startswith("[ERROR]"))
        total = len(raw)

        # Score each case by matching case_id
        scores = []
        for r in raw:
            c = case_lookup.get(r["case_id"])
            if c is not None:
                s = evaluate_case(r["question"], r["output"], c, r.get("reasoning_content", ""))
                scores.append(s)

        valid = [s for s in scores if s is not None]
        if valid:
            summary = compute_summary(valid)
        else:
            summary = {}

        # Save
        safe_key = key
        score_path = os.path.join(OUTPUT_DIR, f"scores_200_{safe_key}.json")
        with open(score_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "per_case": scores}, f, ensure_ascii=False, indent=2)

        n_scored = len(valid)
        n_errors = total - n_scored - (total - len([r for r in raw if r["case_id"] in case_lookup]))
        print(f"  {label:35s} cases={n_scored:>3d}/{total:<3d}  errors={errors:>3d}  "
              f"overall={summary.get('overall_score', 'N/A'):<8}  D2={summary.get('d2_accuracy_mean', 'N/A'):<8}")

        if summary.get("overall_score"):
            rankings.append((label, summary["overall_score"], summary.get("d2_accuracy_mean", 0), n_scored, total))

    # Print ranking
    print(f"\n{'='*65}")
    print(f"200例评估排名 (修复后)")
    print(f"{'='*65}")
    print(f"{'模型':<28} {'综合':<10} {'D2':<10} {'完成率':<8}")
    print('-' * 55)
    rankings.sort(key=lambda x: -x[1])
    for label, overall, d2, n_ok, n_total in rankings:
        rate = f"{n_ok}/{n_total}"
        print(f"{label:<28} {overall:<10.4f} {d2:<10.4f} {rate:<8}")

if __name__ == "__main__":
    main()
