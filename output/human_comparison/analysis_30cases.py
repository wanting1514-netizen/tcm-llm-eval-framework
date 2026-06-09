"""Analyze human-LLM comparison results (30 cases, 3+ experts)."""
import json, numpy as np
from scipy import stats

def fleiss_kappa(ratings):
    """Fleiss' Kappa for inter-rater reliability (ordinal 0-10)."""
    # ratings: n_subjects x n_raters matrix of scores
    n_subjects, n_raters = ratings.shape
    categories = np.arange(11)  # 0-10
    # Category agreement
    mat = np.zeros((n_subjects, len(categories)))
    for i in range(n_subjects):
        for cat in categories:
            mat[i, int(cat)] = np.sum(ratings[i] == cat)
    # P_i
    p_i = (np.sum(mat**2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = np.mean(p_i)
    p_e = np.sum(np.sum(mat, axis=0)**2) / (n_subjects * n_raters)**2
    kappa = (p_bar - p_e) / (1 - p_e)
    return kappa

def icc(ratings):
    """ICC(2,1) for absolute agreement."""
    # ratings: n_subjects x n_raters
    n, k = ratings.shape
    ms_subjects = np.var(ratings.mean(axis=1), ddof=1) * n
    ms_error = np.mean(np.var(ratings, axis=1, ddof=1))
    ms_raters = np.var(ratings.mean(axis=0), ddof=1) * k
    return (ms_subjects - ms_error) / (ms_subjects + (k-1)*ms_error + k/n*(ms_raters-ms_error))

def compute_human_vs_llm(human_scores_by_rater, llm_scores):
    """
    human_scores_by_rater: list of lists, each [{"d1":..., "d2":..., ...}, ...] per rater
    llm_scores: same format for best LLM (consensus or single model)
    """
    n_cases = len(llm_scores)
    dims = ["d1", "d2", "d3", "d4"]
    dim_names = ["D1_结构", "D2_方证", "D3_推理", "D4_症状"]

    # Average human scores across raters
    n_raters = len(human_scores_by_rater)
    human_mean = []
    for i in range(n_cases):
        scores = [r[i] for r in human_scores_by_rater]
        human_mean.append({k: np.mean([s[k] for s in scores]) for k in dims})

    print("=" * 60)
    print("Human vs LLM Comparison Report")
    print("=" * 60)

    print(f"\nInter-Rater Reliability:")
    for j, (k, name) in enumerate(zip(dims, dim_names)):
        rat_mat = np.array([[r[i][k] for r in human_scores_by_rater]
                           for i in range(n_cases)])
        fk = fleiss_kappa(rat_mat)
        icc_val = icc(rat_mat)
        print(f"  {name}: Fleiss\' K={fk:.3f}, ICC={icc_val:.3f}")

    print(f"\nDimension Comparison:")
    for k, name in zip(dims, dim_names):
        h = np.mean([s[k] for s in human_mean])
        l = np.mean([s[k] for s in llm_scores])
        h_std = np.std([s[k] for s in human_mean], ddof=1)
        l_std = np.std([s[k] for s in llm_scores], ddof=1)
        # Mann-Whitney U
        u_stat, p_val = stats.mannwhitneyu(
            [s[k] for s in human_mean],
            [s[k] for s in llm_scores],
            alternative="two-sided"
        )
        cohens_d = (h - l) / np.sqrt((h_std**2 + l_std**2) / 2)
        print(f"  {name}: Human={h:.3f}±{h_std:.3f}  LLM={l:.3f}±{l_std:.3f}  "
              f"p={p_val:.4f}  d={cohens_d:.3f}")

    print(f"\nConclusion:")
    overall_h = np.mean([np.mean([s[k] for k in dims]) for s in human_mean])
    overall_l = np.mean([np.mean([s[k] for k in dims]) for s in llm_scores])
    print(f"  Human Overall: {overall_h:.3f}")
    print(f"  LLM Best Overall: {overall_l:.3f}")
