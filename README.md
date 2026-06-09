# TCM LLM Evaluation Framework

A structured, multi-dimensional evaluation framework for assessing Large Language Model (LLM) performance on Traditional Chinese Medicine (TCM) syndrome differentiation.

## Overview

This repository contains the complete evaluation framework, test sets, analysis scripts, and figure generation code for the paper:

**"A Structured Evaluation Framework for Large Language Models in Traditional Chinese Medicine Syndrome Differentiation: A Comparative Study of 13 Models"**

## Framework Architecture

The evaluation framework assesses LLM outputs across four primary dimensions:

| Dimension | Description |
|-----------|-------------|
| **D1 — Structural Completeness** | Whether output contains a complete TCM diagnostic chain |
| **D2 — Formula Accuracy** | Correctness of recommended classical formula |
| **D3 — Reasoning Coherence** | Logical completeness of clinical reasoning |
| **D4 — Symptom Utilization** | Proportion of key symptoms correctly referenced |

An extended version adds D5 (Diagnostic Pathway Completeness) and D6 (Formula-Syndrome Correspondence) plus Chain-of-Thought faithfulness/completeness metrics.

## Repository Structure

```
├── config.py                  # Model definitions and API settings
├── data/                      # Test sets and TCM knowledge base
│   ├── test_set.json          # Primary 50-case test set
│   └── *.md                   # TCM knowledge base documents
├── src/                       # Core source code
│   ├── evaluation/
│   │   ├── framework.py       # D1-D4 scoring framework
│   │   ├── enhanced_evaluator.py  # D5-D6 + CoT evaluator
│   │   └── prompts.py         # LLM prompt templates
│   └── api_clients/           # API client modules
├── paper/                     # Manuscript and figures
│   ├── manuscript.md          # Paper source (Markdown)
│   ├── manuscript_revised.docx  # Compiled paper (DOCX)
│   └── figures/               # 14 publication-quality PDF figures
├── output/                    # Generated results
│   ├── paper_charts/          # Main paper figures
│   ├── enhanced_eval/         # Extended evaluation results
│   ├── ablation/              # Ablation study results
│   └── human_comparison/      # Human expert evaluation materials
├── generate_human_30cases.py  # Human evaluation form generator
├── paper_charts.py            # Main figure generation
├── paper_charts_enhanced.py   # Extended evaluation figures
├── paper_charts_llm_judge.py  # LLM-as-Judge validation figures
├── paper_charts_ablation.py   # Ablation study figures
├── analysis.py                # Analysis report generation
└── statistical_analysis.py    # Statistical testing
```

## Models Evaluated

13 LLMs across 4 categories:
- **Chinese general-purpose**: Qwen3.5-Plus, Kimi-K2.5/K2.6, GLM-5/5.1, DeepSeek-V3.2/V4-Flash, MiniMax-M2.7, Hy3
- **TCM-specialized**: Baichuan-M2/M3/M3-Plus
- **General baseline**: Baichuan4-Turbo
- **International** (ablation): GPT-5.5, Claude-Opus-4.8, Llama-3.1-8B, Mistral-Small

## Requirements

```bash
pip install numpy scipy matplotlib python-docx
```

## Reproducing Results

```bash
# Run enhanced evaluation on all models (uses existing raw outputs)
python3 reevaluate_all_50case.py

# Generate paper figures
python3 paper_charts.py
python3 paper_charts_enhanced.py
python3 paper_charts_llm_judge.py
python3 paper_charts_ablation.py
```

## Citation

```
(To be added upon publication)
```

## License

MIT
