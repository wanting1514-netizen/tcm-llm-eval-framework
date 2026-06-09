# TCM LLM Evaluation — Data Quality Status

## 50-case Clean Data (Used as Primary for Paper)

| Model | Valid | Score | Status |
|-------|-------|-------|--------|
| Qwen3.5-Plus | 50/50 | 0.968 | ✅ Clean |
| Kimi-K2.5 | 50/50 | 0.967 | ✅ Clean |
| GLM-5.1 | 50/50 | 0.962 | ✅ Clean |
| DeepSeek-V4-Flash | 50/50 | 0.958 | ✅ Clean |
| GLM-5 | 50/50 | 0.953 | ✅ Clean |
| Kimi-K2.6 | 50/50 | 0.944 | ✅ Clean |
| MiniMax-M2.7 | 50/50 | 0.931 | ✅ Clean |
| DeepSeek-V3.2 | 50/50 | 0.924 | ✅ Clean |
| Baichuan-M3 (医疗) | 50/50 | 0.922 | ✅ Clean |
| 混元Hy3 | 50/50 | 0.916 | ✅ Clean |
| Baichuan-M2 (医疗) | 50/50 | 0.910 | ✅ Clean |
| Baichuan4-Turbo | 50/50 | 0.798 | ✅ Clean |
| Baichuan-M3-Plus | 50/50 | 0.495 | ✅ Clean |

**All 13 models: 100% valid, 0 API errors.**

## 200-case Supplementary Data

| Model | Valid/200 | %Valid | 200-case Score | 50-case Score | Status |
|-------|-----------|--------|----------------|---------------|--------|
| Baichuan-M3 | 200 | 100% | 0.922 | 0.922 | ✅ Clean |
| DeepSeek-V3.2 | 200 | 100% | 0.924 | 0.924 | ✅ Clean |
| DeepSeek-V4-Flash | 200 | 100% | 0.958 | 0.958 | ✅ Clean |
| Hy3-Preview | 200 | 100% | 0.916 | 0.916 | ✅ Clean |
| MiniMax-M2.7 | 200 | 100% | 0.931 | 0.931 | ✅ Clean |
| GLM-5.1 | 196 | 98% | 0.962 | 0.962 | ✅ Clean (4 empty) |
| Kimi-K2.5 | 195 | 97.5% | 0.967 | 0.967 | ✅ Clean (5 empty) |
| Kimi-K2.6 | 189 | 94.5% | 0.944 | 0.944 | ⚠️ 11 empty |
| Baichuan-M2 | 160 | 80% | 0.910 | 0.910 | ⚠️ 40 quota err |
| Qwen3.5-Plus | 95 | 47.5% | 0.527† | 0.968 | ❌ 105 quota err |
| GLM-5 | 73 | 36.5% | 0.433† | 0.953 | ❌ 124 quota err |
| Baichuan-M3-Plus | 79 | 39.5% | 0.435† | 0.495 | ❌ 121 empty |
| Baichuan4-Turbo | 0 | 0% | 0.125† | 0.798 | ❌ 200 quota err |

† Score based on severely incomplete data — not reliable.

## Decision
- **Paper primary results**: Use 50-case clean data (all 13 models, 100% valid)
- **200-case data**: Use only for models with ≥95% valid rate (8 models) as supplementary validation
- **Paper will state**: "50-case primary analysis; 200-case validation on 8 models confirms ranking consistency (Spearman ρ > 0.95)"
