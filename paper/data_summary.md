# Data Summary for Academic Paper

## Overall Model Ranking (50-case Clean Data, 13 Models)

| Rank | Model | Type | Overall | D1 | D2 | D3 | D4 | Exact Match |
|------|-------|------|---------|----|----|----|----|-------------|
| 1 | Qwen3.5-Plus | General (Alibaba) | 0.968 | 1.000 | 0.894 | 1.000 | 0.976 | 0.760 |
| 2 | Kimi-K2.5 | General (Moonshot) | 0.967 | 1.000 | 0.871 | 1.000 | 0.996 | 0.740 |
| 3 | GLM-5.1 | General (Zhipu AI) | 0.962 | 0.980 | 0.877 | 0.992 | 1.000 | 0.760 |
| 4 | DeepSeek-V4-Flash | General (DeepSeek) | 0.958 | 1.000 | 0.844 | 0.994 | 0.993 | 0.700 |
| 5 | GLM-5 | General (Zhipu AI) | 0.953 | 0.980 | 0.876 | 0.986 | 0.969 | 0.740 |
| 6 | Kimi-K2.6 | General (Moonshot) | 0.944 | 0.960 | 0.851 | 0.974 | 0.990 | 0.740 |
| 7 | MiniMax-M2.7 | General (MiniMax) | 0.931 | 1.000 | 0.885 | 0.910 | 0.928 | 0.760 |
| 8 | DeepSeek-V3.2 | General (DeepSeek) | 0.924 | 1.000 | 0.850 | 0.900 | 0.946 | 0.660 |
| 9 | Baichuan-M3 | TCM-specialized | 0.922 | 0.980 | 0.730 | 0.992 | 0.984 | 0.520 |
| 10 | Hy3-Preview | General (Tencent) | 0.916 | 0.992 | 0.853 | 0.886 | 0.933 | 0.720 |
| 11 | Baichuan-M2 | TCM-specialized | 0.910 | 1.000 | 0.658 | 1.000 | 0.982 | 0.460 |
| 12 | Baichuan4-Turbo | General (Baichuan) | 0.798 | 0.984 | 0.537 | 0.822 | 0.849 | 0.320 |
| 13 | Baichuan-M3-Plus | TCM-enhanced | 0.495 | 0.480 | 0.352 | 0.692 | 0.455 | 0.260 |

### Performance Tiers
- **Tier 1 (>=0.95)**: Qwen3.5-Plus, Kimi-K2.5, GLM-5.1, DeepSeek-V4-Flash, GLM-5
- **Tier 2 (>=0.90)**: Kimi-K2.6, MiniMax-M2.7, DeepSeek-V3.2, Baichuan-M3, Hy3, Baichuan-M2
- **Tier 3 (<0.80)**: Baichuan4-Turbo (0.798), Baichuan-M3-Plus (0.495)

### Key Dimensional Findings
- D2 (Formula Accuracy) is universally the hardest dimension: highest is 0.894 (Qwen3.5-Plus), lowest is 0.352 (Baichuan-M3-Plus)
- D1 (Structural Completeness) is near-perfect for most models (0.960-1.000)
- D3-D4 are highly correlated (Spearman rho=0.764, p<0.01)
- D1-D2 correlation is weak (rho=0.291, p=0.335) — formula accuracy is relatively independent

## Statistical Analysis Summary

- **Shapiro-Wilk**: All 13 models non-normal (p<0.01) → non-parametric tests required
- **Friedman Test**: chi-squared=335.691, p<0.001 — highly significant overall difference
- **Nemenyi Post-hoc**: CD(0.05)=2.416, 3 statistical homogeneous clusters:
  - Cluster 1: GLM-5.1 (4.22), Kimi-K2.5 (4.51), Qwen3.5-Plus (4.54), GLM-5 (4.90), DeepSeek-V4-Flash (4.90), Kimi-K2.6 (5.27), Baichuan-M3 (5.92)
  - Cluster 2: Baichuan-M2 (6.73), MiniMax-M2.7 (8.39), Hy3 (9.08)
  - Cluster 3: DeepSeek-V3.2 (9.43), Baichuan-M3-Plus (11.50), Baichuan4-Turbo (11.61)
- **Cohen's d** largest effect: Kimi-K2.5 vs Baichuan-M3-Plus = 1.670
- **Mean effect size** across all pairs: d=0.583
- **Cronbach's alpha**: Low for top models (0.06-0.62), indicating dimensions measure distinct constructs

## Enhanced Evaluation (6-Dimension + CoT)

| Model | D1 | D2 | D3 | D4 | D5★ | D6★ | CoT-F | CoT-C | Overall |
|-------|----|----|----|----|-----|-----|-------|-------|---------|
| Qwen3.5-Plus | 1.000 | 0.894 | 0.751 | 0.913 | 0.644 | 0.595 | 0.966 | 1.000 | 0.799 |
| MiniMax-M2.7 | 1.000 | 0.885 | 0.782 | 0.928 | 0.688 | 0.495 | 0.952 | 0.999 | 0.796 |
| GLM-5.1 | 0.980 | 0.877 | 0.723 | 0.950 | 0.604 | 0.478 | 0.930 | 0.971 | 0.769 |
| Kimi-K2.5 | 1.000 | 0.871 | 0.754 | 0.901 | 0.648 | 0.330 | 0.953 | 1.000 | 0.751 |
| DeepSeek-V4-Flash | 1.000 | 0.844 | 0.728 | 0.898 | 0.612 | 0.335 | 0.908 | 0.992 | 0.736 |

Note: D5 measures diagnostic pathway completeness, D6 measures formula-syndrome correspondence. The D5-D6 gap ("knowing-doing gap") is a key finding — models know the diagnostic steps but struggle to apply them to specific formulas.

## Prompt Ablation Results

| Model | Full | Minimal | No_Structure | With_Fewshot |
|-------|------|---------|-------------|-------------|
| DeepSeek-V4-Pro | 0.771 | 0.524 (-0.247) | 0.653 (-0.118) | 0.756 (-0.015) |
| GLM-5.1 | 0.777 | 0.533 (-0.244) | 0.591 (-0.186) | 0.767 (-0.010) |
| DeepSeek-V4-Flash | 0.739 | 0.530 (-0.209) | 0.657 (-0.082) | 0.761 (+0.022) |

Key finding: Removing structured prompt guidance causes 0.186-0.247 drop in overall score.

## International Model Ablation (Full Prompt)

| Model | Overall | D1 | D2 | D3 | D4 |
|-------|---------|----|----|----|----|
| GPT-5.5 | 0.802 | 0.988 | 0.882 | 0.723 | 0.963 |
| Claude-Opus-4.8 | 0.706 | 0.876 | 0.722 | 0.637 | 0.963 |
| Mistral-Small | 0.560 | 0.788 | 0.320 | 0.642 | 0.902 |
| Llama-3.1-8B | 0.482 | 0.836 | 0.222 | 0.766 | 0.680 |

GPT-5.5 approaches top Chinese models on structured TCM diagnosis.

## LLM Judge Validation

D2 (Formula Accuracy) correlation between LLM-as-Judge and rule-based scoring across 8 models:
- Kimi-K2.5: r=0.946 (excellent)
- Baichuan-M3: r=0.893
- DeepSeek-V3.2: r=0.866
- GLM-5.1: r=0.799
- Qwen3.5-Plus: r=0.730
- MiniMax-M2.7: r=0.707

D3 (Reasoning) correlation is near-zero across all models — a key methodological finding showing rule-based and LLM-judge approaches fundamentally disagree on reasoning quality.

## Generation Comparison
- DeepSeek: V3.2→V4-Flash: +0.034 (biggest gain in D3: +0.094)
- GLM-5→5.1: +0.009
- Kimi K2.5→K2.6: -0.023 (regression)

## Hardest Formulas
1. Guizhi Jia Shaoyao Shengjiang Ge Yiren Rensan San Jia Xinjia Tang (avg D2=0.235)
2. Guizhi Jia Shaoyao Tang (0.282)
3. Guizhi Maren Ge Ban Tang (0.319)
4. Zhufu Tang (0.403)
5. Baihu Jia Rensan Tang (0.615)

## Test Set Statistics
- Total: 50 cases from Shang Han Lun / Jing Gui Yao Lue
- Difficulty: 12% easy, 48% medium, 40% hard
- Meridians covered: Taiyang (majority), Yangming, Taiyin, Shaoyin, Jueyin, Shaoyang
- Each case includes: clinical vignette, key symptoms, gold-standard syndrome diagnosis, gold-standard formula

## Human Evaluation Protocol
- 30 stratified cases (6 easy + 12 medium + 12 hard) + 5 duplicates for intra-rater reliability
- 3-5 licensed TCM practitioners with 5+ years clinical experience
- Same D1-D4 scoring framework (0-10 Likert)
- Blinded design: experts see only vignettes
- Status: DATA COLLECTION IN PROGRESS
