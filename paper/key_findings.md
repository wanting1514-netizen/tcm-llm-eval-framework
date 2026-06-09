# Key Findings for Paper (7 Core Contributions)

## 1. First Structured Evaluation of LLMs on TCM Syndrome Differentiation
Existing LLM evaluation in medicine focuses on multiple-choice Q&A (USMLE, MedQA). This is the first systematic framework that evaluates structured clinical reasoning in TCM using multi-dimensional scoring.

## 2. The TCM Model Paradox
Baichuan-M3-Plus, explicitly marketed as "medical-enhanced," ranks last (0.495) — far below general-purpose models like Qwen3.5-Plus (0.968). This counterintuitive finding suggests "TCM-specialized" training data may be low quality or the fine-tuning strategy is counterproductive.

## 3. General-Purpose Models Outperform TCM-Specific Models
The top 5 models are all general-purpose Chinese LLMs. None of the three Baichuan TCM models reach the top tier. This aligns with recent findings about general LLMs outperforming domain-fine-tuned counterparts in specialized tasks.

## 4. D3 Assessment Method Divergence (Key Methodological Finding)
There is near-zero correlation between rule-based and LLM-as-Judge scoring on D3 (Reasoning Coherence). This reveals a fundamental disagreement about what constitutes "good reasoning" — a critical finding for evaluation methodology.

## 5. The "Knowing-Doing Gap" (D5-D6)
Models score higher on D5 (diagnostic pathway completeness: ~0.6) than D6 (formula-syndrome correspondence: ~0.3-0.6). LLMs "know the steps" of TCM diagnosis but struggle to correctly match symptoms to formulas.

## 6. Structured Prompting is Critical
Removing structured guidance causes 0.19-0.25 drop in scores. The prompt ablation study quantifies the importance of prompt engineering for medical reasoning tasks — a finding generalizable beyond TCM.

## 7. Non-Monotonic Model Improvement
Kimi K2.6 (newer) scores lower than Kimi K2.5 (0.944 vs 0.967), demonstrating that model updates do not guarantee improved performance on specialized TCM tasks — important for deployment decisions.
