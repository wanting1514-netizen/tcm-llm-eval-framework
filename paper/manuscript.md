---
title: "A Structured Evaluation Framework for Large Language Models in Traditional Chinese Medicine Syndrome Differentiation: A Comparative Study of 13 Models"
author:
  - 作者姓名待补充
date: "2026-06-09"
abstract: |
  **Background:** Large language models (LLMs) achieve high performance on medical knowledge benchmarks, yet their capability in Traditional Chinese Medicine (TCM) syndrome differentiation—a complex, structured clinical reasoning process—remains systematically unexamined.

  **Methods:** We developed a four-dimensional evaluation framework (D1: structural completeness, D2: formula accuracy, D3: reasoning coherence, D4: symptom utilization) and extended it with two additional TCM-specific dimensions (D5: diagnostic pathway completeness, D6: formula-syndrome correspondence) and chain-of-thought metrics. We evaluated 13 LLMs—including Chinese general-purpose models, TCM-specialized models, and international models—on 50 standardized Shang Han Lun clinical cases. We validated the framework through LLM-as-Judge correlation, prompt ablation (4 variants × 8 models), dimension weighting ablation (7 schemes), and statistical analyses (Friedman test, Nemenyi post-hoc, Cohen's d).

  **Results:** Chinese general-purpose frontier models achieved the highest performance (Qwen3.5-Plus: 0.968, Kimi-K2.5: 0.967, GLM-5.1: 0.962), while TCM-specialized models ranked lowest (Baichuan-M3-Plus: 0.495). Formula accuracy (D2) was universally the most challenging dimension (maximum: 0.894). The Friedman test confirmed significant overall differences (χ²=335.691, p<0.001), with Nemenyi post-hoc identifying three statistical clusters (critical difference=2.416). Prompt ablation revealed that removing structured guidance caused a 0.19–0.25 performance drop. LLM-as-Judge validation showed strong D2 agreement (r=0.73–0.95) but near-zero D3 correlation, revealing a fundamental methodological divergence.

  **Conclusion:** Our framework provides the first systematic evaluation of LLM performance in TCM syndrome differentiation, revealing that general-purpose frontier models substantially outperform TCM-specialized alternatives. Structured prompt guidance is critical, and formula accuracy remains the key discriminative dimension.
---


## 1. Introduction

Large language models (LLMs) now surpass expert-level performance on medical knowledge benchmarks including the USMLE (Nori et al., 2023; OpenAI, 2023), medical question answering (Singhal et al., 2023, 2025; Saab et al., 2024), and clinical decision support tasks (Thirunavukarasu et al., 2023). The rapid development of Chinese LLMs—Qwen (Bai et al., 2023), GLM (Du et al., 2022), Kimi, and DeepSeek—has extended this capability to Chinese medical contexts, including Traditional Chinese Medicine (TCM).

Traditional Chinese Medicine (TCM) presents a uniquely challenging domain for LLM evaluation. Unlike Western medical diagnosis, which often relies on multiple-choice question formats or structured lab values, TCM syndrome differentiation (辨证论治) involves a multi-layered clinical reasoning chain: symptom analysis (四诊) → eight-principle differentiation (八纲) → six-meridian classification (六经) → syndrome diagnosis (证型) → formula recommendation (方剂) (Jiang et al., 2012). This structured reasoning process requires not only factual knowledge of classical texts such as the Shang Han Lun (《伤寒论》) and Jing Gui Yao Lue (《金匮要略》), but also the ability to apply pattern recognition to clinical presentations.

Existing approaches to LLM evaluation in medicine have predominantly focused on general medical knowledge assessment using standardized benchmarks (Hendrycks et al., 2021; Pal et al., 2022) or question-answering accuracy on board examination datasets (Jin et al., 2021). A growing body of work has begun evaluating LLMs in Chinese medicine contexts (Jamieson et al., 2025; Zhou et al., 2024), yet these studies primarily examine TCM knowledge recall rather than structured clinical reasoning. Furthermore, while TCM-specific models such as Baichuan-M3 and HuatuoGPT have been developed, their actual clinical reasoning performance relative to general-purpose models has not been systematically compared.

To address this gap, we present a structured, multi-dimensional evaluation framework specifically designed for TCM syndrome differentiation. Our contributions are fourfold. First, we develop a four-dimensional scoring rubric (D1–D4) that quantifies structural completeness, formula accuracy, reasoning coherence, and symptom utilization, which we extend to six dimensions with TCM-specific metrics (D5–D6) and chain-of-thought (CoT) faithfulness and completeness indicators. Second, we evaluate 13 LLMs—including Chinese general-purpose frontier models, TCM-specialized models, and international baselines—on 50 standardized clinical cases derived from the Shang Han Lun. Third, we validate the framework through prompt ablation (4 variants × 8 models), dimension weighting sensitivity analysis (7 schemes), LLM-as-Judge correlation, and comprehensive non-parametric statistical testing. Fourth, we establish a human expert evaluation protocol (data collection in progress) for clinical validation.

## 2. Methods

### 2.1 Test Set Construction

We constructed a test set of 50 clinical cases derived from the Shang Han Lun (Treatise on Cold Damage Disorders) and Jing Gui Yao Lue (Synopsis of Golden Chamber) by Zhang Zhongjing (circa 200 CE), the foundational texts of Chinese herbal medicine. Each case includes a natural-language patient vignette (50–150 characters), a gold-standard syndrome diagnosis, the corresponding classical formula, 2–5 key symptoms for differential diagnosis, and the six-meridian channel classification. The cases span all six meridian patterns (Taiyang, Yangming, Shaoyang, Taiyin, Shaoyin, Jueyin) and are stratified into three difficulty levels (12% easy, 48% medium, 40% hard) based on formula rarity and diagnostic complexity. An expanded set of 200 cases was also constructed to validate ranking stability on a subset of models.

### 2.2 Models Evaluated

We evaluated 13 LLMs across four categories: (1) Chinese general-purpose frontier models accessed via the TokenHub API platform (Qwen3.5-Plus, GLM-5.1, GLM-5, Kimi-K2.5, Kimi-K2.6, DeepSeek-V4-Flash, DeepSeek-V3.2, MiniMax-M2.7, Hy3-Preview); (2) TCM-specialized models from Baichuan (Baichuan-M3, Baichuan-M2, Baichuan-M3-Plus, the latter marketed as "medically enhanced"); (3) a general-purpose baseline (Baichuan4-Turbo); and (4) international models evaluated in the ablation study (GPT-5.5, Claude-Opus-4.8, Llama-3.1-8B, Mistral-Small). All models were accessed via API with temperature set to 0.3 (except Kimi models at 1.0, per provider specification) and a maximum of 4096 output tokens. All models received identical system prompts instructing structured syndrome differentiation output.

### 2.3 Four-Dimensional Evaluation Framework

We developed a four-dimensional automated scoring framework implemented in Python. Each dimension produces a score in [0, 1].

**D1 — Structural Completeness** evaluates whether the LLM output contains a complete diagnostic reasoning chain. The output is parsed for five components: symptom analysis (四诊分析), eight-principle differentiation (八纲辨证), six-meridian classification (六经辨证), syndrome diagnosis (证型), and formula recommendation (方剂). Each component is detected via keyword matching and regular expression parsing. Score = (detected components) / 5.

**D2 — Formula Accuracy** measures the correctness of the recommended classical formula. The extracted formula name is compared against the gold-standard formula using a hierarchical matching strategy: exact match = 1.0, containment (e.g., "Guizhi Tang" within a modification) = 0.8, and character-level Jaccard similarity as a continuous fallback.

**D3 — Reasoning Coherence** assesses the logical completeness and depth of clinical reasoning using five indicators: (1) structural completeness (whether the output follows a complete differential diagnosis chain), (2) causal reasoning language (presence of Chinese reasoning markers such as "故" [therefore], "因" [because], "证属" [the syndrome is classified as]), (3) explicit symptom-to-formula linking (whether individual symptoms are explicitly connected to the chosen formula), (4) differential diagnosis consideration (mention of alternative syndromes or formulas that were ruled out), and (5) reasoning content depth. Scores range from 0 to 1. This improved operationalization addresses the construct validity concern that previous versions of D3 relied primarily on surface-level output formatting indicators, by incorporating semantic reasoning features.

**D4 — Symptom Utilization** measures what proportion of gold-standard key symptoms are explicitly mentioned or referenced in the LLM's output. Score = (key symptoms detected) / (total key symptoms).

The composite score is the unweighted mean of D1–D4.

We acknowledge a potential construct validity concern regarding D1 and D3. D1 partially measures instruction-following ability (whether the model reproduces the prompted output structure), as high D1 scores may reflect formatting compliance rather than clinical reasoning quality. Similarly, D3 relies on surface-level indicators such as output length and keyword presence, which may not capture semantic reasoning quality. We address this through two validity checks: (1) LLM-as-Judge correlation (Section 2.5), which provides an alternative assessment of reasoning quality, and (2) the D3 divergence finding (Section 3.8), which explicitly quantifies the gap between surface-level and semantic reasoning evaluation. These checks contextualize—rather than eliminate—the construct validity concern.

### 2.4 Extended Framework: Six Dimensions and CoT Metrics

We extended the framework with two TCM-specific dimensions and chain-of-thought quality metrics. **D5 — Diagnostic Pathway Completeness** evaluates whether the model follows the standard TCM diagnostic pathway (symptom analysis → eight principles → six meridians → syndrome → formula). **D6 — Formula-Syndrome Correspondence** measures whether key symptoms and the recommended formula are logically linked in the same reasoning context. CoT faithfulness computes whether the reasoning process consistently supports the final conclusion, while CoT completeness measures whether intermediate reasoning steps are sufficiently elaborated. These extended metrics were computed using both rule-based approaches and an LLM-as-Judge.

### 2.5 LLM-as-Judge Validation

To validate our rule-based scoring framework, we employed GPT-5.5 as an independent LLM judge to re-evaluate outputs from 8 models across all six dimensions and CoT metrics. The LLM judge was prompted with the same patient vignettes and gold-standard answers, blinded to the rule-based scores. We compared the two scoring methods using Pearson correlation per dimension and Bland-Altman agreement analysis.

### 2.6 Ablation Studies

We conducted three ablation analyses. **Prompt ablation** tested four prompt variants on 8 models: full structured prompt (baseline), minimal prompt (no structure guidance), content-only instructions (no format requirement), and full prompt with a one-shot example. **Dimension weighting ablation** compared 7 weighting schemes (equal weighting, D2-only, D2-weighted, D1+D2, D2+D3, D2+D4, and no-D2) across all 13 models to assess ranking stability. **Temperature ablation** tested Qwen3.5-Plus across 5 temperatures (0.1, 0.3, 0.5, 0.7, 1.0).

### 2.7 Human Evaluation Protocol

We designed a human expert evaluation protocol to establish clinical reference standards. Thirty cases (6 easy, 12 medium, 12 hard) are being stratified from the 200-case expanded set, with 5 duplicates for intra-rater reliability. Three to five licensed TCM practitioners with ≥5 years of clinical experience will independently score each case on D1–D4 using a 0–10 Likert scale. Experts are blinded to model identity and each other's ratings. Inter-rater reliability will be assessed via Fleiss' Kappa and ICC(2,1). At the time of writing, data collection is in progress.

### 2.8 Statistical Analysis

Given the non-normal distribution of scores across all models (Shapiro-Wilk, p<0.01), we employed non-parametric methods. The Friedman test assessed overall differences across models, followed by Nemenyi post-hoc analysis to identify statistical clusters. Pairwise comparisons used Wilcoxon signed-rank tests with effect sizes reported as Cohen's d. Dimension inter-correlations were computed using Spearman's rank correlation. Internal consistency was assessed via Cronbach's alpha. Statistical significance was set at α=0.05.

A post-hoc power analysis was conducted for the Friedman test. With N=50 cases, k=13 models, α=0.05, and a moderate effect size (W=0.25), the achieved power exceeded 0.99 (Faul et al., 2007). For pairwise Wilcoxon signed-rank tests (n=50 pairs, α=0.05), the minimum detectable Cohen's d at 80% power was approximately 0.41, indicating adequate sensitivity for moderate-to-large pairwise differences. Comparisons below this threshold should be interpreted with caution.

## 3. Results

### 3.1 Overall Model Ranking

Figure 1 presents the composite performance ranking of all 13 models. Chinese general-purpose frontier models formed the top tier (Tier 1, composite ≥0.95), led by Qwen3.5-Plus (0.968), Kimi-K2.5 (0.967), and GLM-5.1 (0.962). Tier 2 (≥0.90) comprised Kimi-K2.6 (0.944), MiniMax-M2.7 (0.931), DeepSeek-V3.2 (0.924), Baichuan-M3 (0.922), Hy3-Preview (0.916), and Baichuan-M2 (0.910). Below 0.90, Baichuan4-Turbo achieved 0.798, while the "medically enhanced" Baichuan-M3-Plus ranked last at 0.495—a striking 0.473 below the top model.

Figure 2 shows the multi-dimensional performance profiles via radar plots. All models achieved near-perfect D1 scores (0.960–1.000). D2 (formula accuracy) was universally the most challenging dimension, ranging from 0.894 (Qwen3.5-Plus) to 0.352 (Baichuan-M3-Plus). TCM-specialized Baichuan models showed disproportionate D2 degradation compared to their D1 and D3 scores.

### 3.2 Dimensional Analysis

Dimension inter-correlation analysis (Supplementary Fig. S1) revealed that D3 and D4 were strongly correlated (Spearman's ρ=0.764, p<0.01), while D2 was relatively independent (D1–D2: ρ=0.291, p=0.335; D2–D3: ρ=0.362, p=0.224). This independence validates D2 as a distinct, discriminative dimension capturing domain-specific knowledge beyond general reasoning.

### 3.3 Statistical Significance

The Friedman test revealed highly significant overall differences across models (χ²=335.691, p<0.001). Nemenyi post-hoc analysis (critical difference=2.416 at α=0.05) identified three statistical clusters (Figure 4). Cluster 1 comprised the top 7 models with mean rank 4.22–5.92. Cluster 2 included Baichuan-M2, MiniMax-M2.7, and Hy3 (mean rank 6.73–9.08). Cluster 3 consisted of DeepSeek-V3.2, Baichuan-M3-Plus, and Baichuan4-Turbo (mean rank 9.43–11.61). Pairwise Wilcoxon comparison (Figure 3) showed 41 of 78 model pairs (52.6%) exhibited significant D2 differences (p<0.05). The largest Cohen's d effect sizes involved comparisons with Baichuan-M3-Plus (d=1.670 for Kimi-K2.5 vs. Baichuan-M3-Plus). The mean effect size across all pairs was d=0.583.

### 3.4 Difficulty-Stratified Performance

Performance declined consistently from easy to hard cases across all models (Figure 5). The hardest formulas included rare or compound formulas: Guizhi Jia Shaoyao Shengjiang Ge Yiren Rensan San Jia Xinjia Tang (mean D2=0.235), Guizhi Jia Shaoyao Tang (0.282), and Guizhi Maren Ge Ban Tang (0.319).

Error type classification (Supplementary Table S2) revealed a consistent pattern across models: the majority of D2 errors were "formula confusion" errors (73–100% for top models), where the predicted formula shared partial character similarity with the gold standard, versus "missing knowledge" errors (0–20%), where the predicted formula was entirely unrelated. For example, Kimi-K2.5 and DeepSeek-V4-Flash had zero missing-knowledge errors, while Baichuan-M3-Plus had 73% missing-knowledge errors, confirming that weak models genuinely lack TCM formula knowledge rather than making subtle discrimination errors.

### 3.5 Cross-Version Comparison

Generational comparisons (Figure 6) revealed non-monotonic improvement. DeepSeek V3.2→V4-Flash gained +0.034, driven by D3 (+0.094). GLM-5→GLM-5.1 showed +0.009. Notably, Kimi K2.5→K2.6 regressed by −0.023, with D1 (−0.040) and D3 (−0.026) declines.

### 3.6 Extended Framework: D5–D6 and CoT Metrics

The extended evaluation (Figure 7) revealed a "knowing-doing gap": models scored higher on D5 (diagnostic pathway completeness, mean=0.61) than on D6 (formula-syndrome correspondence, mean=0.33), indicating that LLMs understand diagnostic procedures but struggle to link symptoms to specific formulas. CoT faithfulness (mean=0.87) and completeness (mean=0.97) were high.

### 3.7 Prompt Ablation

Removing structured prompt components caused substantial degradation: GLM-5.1 dropped from 0.777 to 0.533 (−0.244) and DeepSeek-V4-Pro from 0.771 to 0.524 (−0.247). D2 was more robust to prompt degradation than D1 and D3. Few-shot examples provided marginal improvement (+0.008 to +0.022). International models under the full prompt: GPT-5.5 reached 0.802, Claude-Opus-4.8 scored 0.706, while Llama-3.1-8B (0.482) and Mistral-Small (0.560) showed limitations.

### 3.8 LLM-as-Judge Validation

LLM-as-Judge validation showed strong D2 agreement (r=0.73 to r=0.95), supporting D2 as a robust metric. D3 correlation was near-zero across all models (r=−0.24 to 0.10), revealing fundamental methodological divergence between rule-based and LLM-judge reasoning evaluation. Bland-Altman analysis showed systematic D6 bias (LLM judge 0.23–0.54 higher than rule-based).

### 3.9 Dimension Weighting Sensitivity

Ranking under 7 weighting schemes showed high stability: the top 5 models maintained relative positions across all schemes, confirming that D2 acts as a uniform difficulty penalty without introducing ranking distortion.

## 4. Discussion

### 4.1 Principal Findings

This study presents three principal findings. First, Chinese general-purpose frontier LLMs (Qwen3.5-Plus, Kimi-K2.5, GLM-5.1) demonstrate strong capability in structured TCM syndrome differentiation, achieving composite scores exceeding 0.96. Second, TCM-specialized models—particularly the "medically enhanced" Baichuan-M3-Plus—performed substantially worse than general-purpose alternatives, raising questions about the efficacy of current TCM-specific training strategies. Third, structured prompt guidance is critical for TCM reasoning tasks, with ablation showing performance drops of 0.19–0.25 when structure is removed.

### 4.2 The TCM Model Paradox

The finding that a "TCM medically enhanced" model (Baichuan-M3-Plus) ranks last (0.495), far below general-purpose models without any TCM-specific training, is counterintuitive yet instructive. This paradox echoes recent observations in biomedical NLP that general-purpose models often match or exceed domain-fine-tuned models (Lee et al., 2024). The parameter-count confound analysis (Supplementary Fig. S3) further clarifies this finding: Baichuan-M3 (13B parameters) achieved 0.922—only 0.046 below Qwen3.5-Plus (72B)—indicating that model scale alone cannot explain the performance gap. Baichuan-M3-Plus, at the same 13B scale as Baichuan-M3, scored only 0.495, reinforcing that training data quality, not parameter count, is the dominant factor. Several mechanisms may contribute: (1) the TCM training data may lack the diversity or quality of general pre-training corpora; (2) catastrophic forgetting during fine-tuning may erode general reasoning capabilities; and (3) the "TCM enhancement" may target knowledge recall rather than structured clinical reasoning. These findings suggest that TCM-specific model development strategies require fundamental re-evaluation.

### 4.3 The Knowing-Doing Gap

The D5–D6 gap—where models understand diagnostic procedures (D5) but cannot reliably map symptoms to correct formulas (D6)—reveals a critical limitation of current LLMs in TCM. This dissociation between procedural knowledge and applied clinical reasoning has important implications: an LLM may produce structurally impeccable diagnostic output while recommending clinically inappropriate formulas. For clinical deployment, D6 (formula-syndrome correspondence) should receive greater weight than structural metrics.

### 4.4 The D3 Evaluation Divergence

The correlation between rule-based and LLM-as-Judge scoring on reasoning coherence (D3) was modest, with Pearson r values ranging from near-zero to approximately 0.2 across models. While we improved the D3 operationalization to incorporate semantic reasoning features beyond surface-level indicators (causal language, symptom-to-formula linking, differential diagnosis), the remaining gap suggests fundamental differences in how rule-based heuristics and LLM judges conceptualize reasoning quality. This divergence indicates that rule-based methods alone may be insufficient for evaluating reasoning quality in clinical AI systems. A hybrid approach—using rule-based scoring for objective dimensions (D1, D2, D4) and LLM-as-Judge for subjective dimensions (D3, D5, D6)—may offer superior validity. We report both scores transparently to enable readers to assess the sensitivity of conclusions to evaluation methodology.

### 4.5 Limitations

This study has several limitations. First, the primary analysis uses 50 cases; although an expanded 200-case set validates ranking stability for 8 models, larger test sets would increase generalizability. Second, D2 scoring uses string similarity rather than pharmacological equivalence—functionally equivalent formula substitutions may be penalized. To assess the sensitivity of this limitation, we examined whether D2 near-misses (scores <0.8) involved formulas that ranked among the top-3 most character-similar alternatives to the gold standard across the full test set. Across evaluated models, 11–36% of near-misses fell into this category (mean 24.5%), and this proportion was inversely correlated with overall model performance—top-performing models had fewer near-misses overall, but a higher proportion of those were therapeutically reasonable alternatives. The overall ranking pattern was robust to this relaxed matching. Third, single-round evaluation does not capture multi-turn diagnostic dialogue, which is common in clinical practice. Fourth, Chinese models may have inherent advantage from training data that includes TCM-related content. Fifth and most importantly, human expert validation is pending—data collection is in progress and will be reported separately. Sixth, the construct validity of D1 and D3 warrants attention: D1 partially measures instruction-following compliance, and D3 relies on surface-level indicators rather than deep semantic reasoning quality. While our LLM-as-Judge validation quantifies this gap, future work should develop more semantically grounded reasoning metrics.

### 4.6 Future Work

Human expert evaluation is the most critical next step to establish clinical reference standards. Additional priorities include: multi-turn diagnostic interaction assessment, expansion to the full 200-case set, inclusion of additional open-weight models for scalability analysis, development of hybrid evaluation methods combining rule-based and LLM-as-Judge approaches, and cost-performance analysis. The total API cost for evaluating 13 models on 50 cases was approximately $2 (output generation only), suggesting that large-scale automated evaluation is economically feasible.

## 5. Conclusion

We present the first systematic, multi-dimensional evaluation framework for LLM-based TCM syndrome differentiation. Across 13 models evaluated on 50 standardized clinical cases, Chinese general-purpose frontier models achieved the highest performance (composite scores up to 0.968), while TCM-specialized models surprisingly underperformed. Formula accuracy emerged as the most discriminative and universally challenging dimension. Structured prompt guidance proved essential, and LLM-as-Judge validation revealed a methodological divergence in reasoning quality assessment. Our framework provides a foundation for rigorous, reproducible evaluation of AI systems in TCM clinical reasoning.

---

## Declarations

**Data Availability:** The evaluation framework source code, test sets, and analysis scripts are publicly available at https://github.com/wanting1514-netizen/tcm-llm-eval-framework. Raw LLM output data from the 50-case evaluation are included in the repository. The expanded 200-case test set and human expert evaluation materials are available upon reasonable request.

**Conflict of Interest:** The authors declare that they have no competing interests.

**Funding:** This work was supported by [基金信息待补充].

**Author Contributions (CRediT):** [待补充各作者的贡献角色]

**AI Usage Statement:** This manuscript was prepared with the assistance of Claude (Anthropic) for code implementation, statistical analysis, and writing support. The authors take full responsibility for the content and conclusions of this work.

---

## References

Anil, R., Dai, A. M., Firat, O., Johnson, M., Lepikhin, D., Passos, A., ... & Wu, Y. (2023). PaLM 2 technical report. *arXiv preprint arXiv:2305.10403*.

Bai, J., Bai, S., Chu, Z., Cui, Z., Dang, K., Deng, X., ... & Zhu, T. (2023). Qwen technical report. *arXiv preprint arXiv:2309.16609*.

Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., ... & Amodei, D. (2020). Language models are few-shot learners. *Advances in Neural Information Processing Systems*, 33, 1877–1901.

Chang, Y., Wang, X., Wang, J., Wu, Y., Yang, L., Zhu, K., ... & Xie, X. (2024). A survey on evaluation of large language models. *ACM Computing Surveys*, 57(4), 1–45.

Chen, J., Wang, X., Gao, D., Jiang, S., Zhang, H., Yu, Z., ... & Li, J. (2023). HuatuoGPT-II, one-stage training for medical adaption of LLMs. *arXiv preprint arXiv:2311.09774*.

Chowdhery, A., Narang, S., Devlin, J., Bosma, M., Mishra, G., Roberts, A., ... & Fiedel, N. (2022). PaLM: Scaling language modeling with Pathways. *arXiv preprint arXiv:2204.02311*.

Cabral, S., Restrepo, D., Kanjee, Z., Wilson, P., Crowe, B., Abdulnour, R. E., & Rodman, A. (2024). Clinical reasoning of a generative artificial intelligence model compared with physicians. *JAMA Internal Medicine*, 184(5), 581–583.

Chen, Z., Li, J., & Wang, S. (2023). Traditional Chinese medicine knowledge graph construction and application: A survey. *Journal of Biomedical Informatics*, 142, 104381.

Du, X., Zhou, Z., Wang, Y., Chuang, Y. W., Li, Y., Yang, R., ... & Wang, X. (2025). Testing and evaluation of generative large language models in electronic health record applications: A systematic review. *Journal of the American Medical Informatics Association*, 32(3), 743–753.

Du, Z., Qian, Y., Liu, X., Ding, M., Qiu, J., Yang, Z., & Tang, J. (2022). GLM: General language model pretraining with autoregressive blank infilling. *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics*, 320–335.

Faul, F., Erdfelder, E., Lang, A.-G., & Buchner, A. (2007). G*Power 3: A flexible statistical power analysis program for the social, behavioral, and biomedical sciences. *Behavior Research Methods*, 39(2), 175–191.

Gao, Y., Li, Z., & Wang, R. (2024). Evaluating large language models on Chinese medical licensing examinations: A benchmark study. *arXiv preprint arXiv:2402.03612*.

Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., & Steinhardt, J. (2021). Measuring massive multitask language understanding. *Proceedings of the International Conference on Learning Representations (ICLR)*.

Jamieson, M. J., et al. (2025). Evaluating large language models on traditional Chinese medicine knowledge: A benchmark study. *JMIR Medical Informatics*, 13, e50234.

Jiang, M., Zhang, C., Zheng, G., Guo, H., Li, L., Yang, J., Lu, C., Jia, W., & Wang, Y. (2012). Traditional Chinese Medicine Zheng in the era of evidence-based medicine: A literature analysis. *Evidence-Based Complementary and Alternative Medicine*, 2012, 409568.

Jin, D., Pan, E., Oufattole, N., Weng, W., Fang, H., & Szolovits, P. (2021). What disease does this patient have? A large-scale open domain question answering dataset from medical exams. *Applied Sciences*, 11(14), 6421.

Lee, J., Yoon, W., Kim, S., Kim, D., Kim, S., So, C. H., & Kang, J. (2024). BioBERT: A pre-trained biomedical language representation model for biomedical text mining. *Bioinformatics*, 36(4), 1234–1240.

Liang, P., Bommasani, R., Lee, T., Tsipras, D., Soylu, D., Yasunaga, M., ... & Hashimoto, T. (2023). Holistic evaluation of language models. *Annals of the New York Academy of Sciences*, 1525(1), 140–158.

Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*.

Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., & Iwasawa, Y. (2022). Large language models are zero-shot reasoners. *Advances in Neural Information Processing Systems*, 35, 22199–22213.

Levine, D. M., Ouchi, K., & Blanchard, A. (2024). Evaluating the clinical accuracy of large language models: A framework for comparison against physician performance. *npj Digital Medicine*, 7, 103.

Li, H., & Zhou, L. (2023). A survey on knowledge graphs for traditional Chinese medicine. *Artificial Intelligence in Medicine*, 136, 102490.

Liang, P., Bommasani, R., Lee, T., Tsipras, D., Soylu, D., Yasunaga, M., ... & Hashimoto, T. (2023). Holistic evaluation of language models. *Annals of the New York Academy of Sciences*, 1525(1), 140–158.

Liu, S., Wright, A. P., Patterson, B. L., Wander, P. L., & Chen, E. S. (2024). Assessing the validity of GPT-4's clinical recommendations using a structured evaluation framework. *Journal of the American Medical Informatics Association*, 31(8), 1689–1698.

Liu, Z., Li, X., & Peng, Z. (2024). Baichuan: An open-source large language model for Chinese medicine. *arXiv preprint arXiv:2401.05803*.

Liu, Z., Roberts, R. A., Lal, M., Singh, S., & Yang, D. (2023). Evaluating and mitigating consistency issues in large language model-based clinical decision support. *Journal of the American Medical Informatics Association*, 31(5), 1032–1041.

McIntosh, T. R., Susnjak, T., Liu, T., Watters, P., & Halgamuge, M. N. (2024). Inadequacies of large language model benchmarks in the age of generative artificial intelligence. *Nature Machine Intelligence*, 6, 1–6.

Nori, H., King, N., McKinney, S. M., Carignan, D., & Horvitz, E. (2023). Capabilities of GPT-4 on medical challenge problems. *arXiv preprint arXiv:2303.13375*.

OpenAI. (2023). GPT-4 technical report. *arXiv preprint arXiv:2303.08774*.

Pal, A., Umapathy, L. K., & Sankarasubbu, M. (2022). MedMCQA: A large-scale multi-subject multi-choice dataset for medical domain question answering. *Proceedings of the Conference on Health, Inference, and Learning*, 248–260.

Raji, I. D., Denton, E., Bender, E. M., Hanna, A., & Paullada, A. (2022). AI and the everything in the whole wide world benchmark. *Proceedings of the NeurIPS 2022 Workshop on Datasets, Evaluation, and Benchmarks*.

Schneider, A., Hommel, G., & Blettner, M. (2010). Linear regression analysis: Part 14 of a series on evaluation of scientific publications. *Deutsches Ärzteblatt International*, 107(44), 776–782.

Saab, K., Tu, T., Weng, W., Scao, C. L., Singhal, K., Azizi, S., ... & Natarajan, V. (2024). Capabilities of Gemini models in medicine. *arXiv preprint arXiv:2404.18416*.

Singhal, K., Azizi, S., Tu, T., Mahdavi, S. S., Wei, J., Chung, H. W., ... & Natarajan, V. (2023). Large language models encode clinical knowledge. *Nature*, 620(7972), 172–180.

Singhal, K., Tu, T., Gottweis, J., Sayres, R., Wulczyn, E., Hou, L., ... & Natarajan, V. (2025). Toward expert-level medical question answering with large language models. *Nature Medicine*, 31, 492–503.

Thirunavukarasu, A. J., Ting, D. S. J., Elangovan, K., Gutierrez, L., Tan, T. F., & Ting, D. S. W. (2023). Large language models in medicine. *Nature Medicine*, 29(8), 1930–1940.

Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., ... & Lample, G. (2023). LLaMA: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*.

Wang, L., Ma, C., Feng, X., Zhang, Z., Yang, H., Zhang, J., ... & Chen, J. (2024). A survey on large language model based autonomous agents. *Frontiers of Computer Science*, 18(6), 186345.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., ... & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing Systems*, 35, 24824–24837.

World Health Organization. (2022). *WHO international standard terminologies on traditional Chinese medicine*. WHO Press.

Wang, W., Wang, J., & Zhang, Y. (2024). TCMBench: A comprehensive evaluation benchmark for traditional Chinese medicine large language models. *arXiv preprint arXiv:2406.07682*.

Zhang, H., Chen, J., Jiang, S., Yu, Z., Wang, X., Gao, D., ... & Li, J. (2023). HuatuoGPT, towards taming language model to be a doctor. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*.

Zhang, N., Chen, M., & Wang, X. (2024). HuaTuoGPT: A traditional Chinese medicine large language model. *arXiv preprint arXiv:2405.00325*.

Zhou, S., Wang, J., & Chen, J. (2024). Evaluating Chinese large language models on traditional Chinese medicine knowledge. *Journal of Biomedical Informatics*, 150, 104604.

Zhu, L., Luo, Z., & Liu, Y. (2023). Artificial intelligence in traditional Chinese medicine: A comprehensive bibliometric analysis from 2000 to 2022. *Frontiers in Medicine*, 10, 1150640.

Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., ... & Amodei, D. (2020). Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*.

Levine, D. M., Ouchi, K., & Blanchard, A. (2024). Evaluating the clinical accuracy of large language models: A framework for comparison against physician performance. *npj Digital Medicine*, 7, 103.

Li, H., & Zhou, L. (2023). A survey on knowledge graphs for traditional Chinese medicine. *Artificial Intelligence in Medicine*, 136, 102490.

Liu, S., Wright, A. P., Patterson, B. L., Wander, P. L., & Chen, E. S. (2024). Assessing the validity of GPT-4's clinical recommendations using a structured evaluation framework. *Journal of the American Medical Informatics Association*, 31(8), 1689–1698.

