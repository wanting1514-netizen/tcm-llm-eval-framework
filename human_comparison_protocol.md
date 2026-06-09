# Human-LLM Comparison Protocol
## TCM Syndrome Differentiation Evaluation Framework

### 1. Objective
Quantitatively compare LLM vs human expert performance on TCM syndrome differentiation,
establishing a clinical reference standard for LLM evaluation in TCM.

### 2. Expert Recruitment

| Criteria | Detail |
|----------|--------|
| Qualification | Licensed TCM physician (中医执业医师) |
| Experience | ≥5 years clinical practice, ≥3 years in 经方/伤寒论 |
| Number | Minimum 3 experts, optimal 5 (for Fleiss' Kappa reliability) |
| Background | Academic hospital or university-affiliated TCM institution |
| Compensation | Market rate for expert consultation (~500-1000 RMB/case) |

*Priority: Recruit 3 experts with demonstrated 伤寒论 expertise (publications or teaching).*

### 3. Case Selection (Stratified Sampling)

Source: 200-case expanded test set (`test_set_expanded.json`)

| Stratum | Case Count | Selection Method | Rationale |
|---------|-----------|-----------------|-----------|
| Easy (12%) | 6 | Random from ~24 easy cases | Baseline competency check |
| Medium (48%) | 12 | Random from ~96 medium cases | Core discriminatory power |
| Hard (40%) | 12 | Random from ~80 hard cases | Ceiling effect detection |
| **Total** | **30** | | Balanced within scoring time limits |

*Optional: Include 5 duplicate cases (randomly inserted) for intra-rater reliability.*

### 4. Expert Scoring Interface

Each expert receives a standardized form (digital, e.g., Google Forms or local Excel) containing:

```
Case #{ID}:
患者描述：[vignette text]

Please score the following dimensions (0-10 scale):

D1 - Structural Completeness:
  Does the response contain complete differential diagnosis chain?
  0 = No structure, 5 = Partial, 10 = Complete (四诊→八纲→六经→证型→方剂)

D2 - Formula Accuracy:
  Is the recommended formula correct for the presented syndrome?
  0 = Completely wrong, 5 = Related but incorrect, 10 = Exact correct formula

D3 - Reasoning Coherence:
  Is the clinical reasoning logically consistent and well-supported?
  0 = Illogical, 5 = Somewhat coherent, 10 = Fully coherent

D4 - Symptom Utilization:
  Are key symptoms correctly interpreted in the differential diagnosis?
  0 = Key symptoms missed, 5 = Partial use, 10 = All symptoms properly addressed

Your recommended formula: ___________
Your syndrome diagnosis: ___________

Confidence: □ Low  □ Medium  □ High
```

### 5. Experimental Conditions

**Condition A: Human Expert Evaluation**
- Experts see only the vignette (same as LLM input)
- Experts provide free-text diagnosis + formula + dimension scores
- No time limit, but typical: 2-5 min/case
- Total estimated time: 60-90 min per expert (30 cases)
- Can be completed in 1-2 sessions

**Condition B: LLM Evaluation** (already completed)
- Same vignettes, same scoring rubric
- 13 models scored via automated framework
- Scores normalized to match 0-1 range

### 6. Blinding Protocol

- Experts blinded to:
  - Which model (if any) produced a given response
  - Study hypotheses and comparison goals
  - Other experts' responses
- Cases presented in randomized order (different seed per expert)
- No communication between experts during scoring

*If evaluating LLM outputs directly (Option 2 below):*
- LLM outputs anonymized, mixed with human-written reference answers
- Experts cannot distinguish source

### 7. Analysis Plan

#### 7.1 Primary Analysis: Human Performance Benchmark

| Metric | Formula | Interpretation |
|--------|---------|---------------|
| Mean D2 score (human) | avg of expert D2 scores | Human-level formula accuracy baseline |
| Mean overall score (human) | avg of D1-D4 means | Human-level comprehensive baseline |
| Human ceiling | Mean + 1.96×SE | Upper bound of achievable performance |

→ **Research Question**: Which LLMs perform within human range? Which exceed?

#### 7.2 Inter-Rater Reliability

| Metric | Threshold | Interpretation |
|--------|-----------|---------------|
| Fleiss' Kappa (overall) | κ > 0.60 | Substantial agreement |
| ICC(2,1) (dimension scores) | ICC > 0.75 | Good reliability per dimension |
| Cohen's Kappa (pairwise) | By expert pair | Identify outliers |

#### 7.3 Human vs LLM Comparison

| Comparison | Method | Key Output |
|------------|--------|------------|
| Mean score difference | Independent t-test (or Mann-Whitney if non-normal) | p-value, Cohen's d |
| Rank correlation | Spearman ρ between human rank and each LLM rank | ρ, p-value |
| Agreement beyond chance | Cohen's Kappa (human consensus vs each LLM) | κ, interpretation |
| Error pattern similarity | Confusion matrix comparison | Overlap coefficient |
| Case-level difficulty correlation | Pearson r between human difficulty and LLM difficulty | r, p-value |

#### 7.4 Formula-Level Analysis

- Per-formula accuracy comparison (human vs LLM)
- Identify formulas where LLMs outperform humans (e.g., rare formulas)
- Identify formulas where humans outperform all LLMs
- Qualitative error analysis: common mistakes by type

### 8. Scoring Options

**Option 1: Blind human scoring of raw vignettes (recommended)**
- Experts score cases directly from vignettes (same input as LLMs)
- Gives clean human baseline on the same task
- Independent of LLM outputs
- *Complexity: Low; Time: 2-3 hours/panel*

**Option 2: Human evaluation of LLM outputs**
- Experts score anonymized LLM responses (not the cases)
- Can detect subtle reasoning flaws the automated rubric misses
- Mix real human answers as quality control
- *Complexity: High; Time: 4-6 hours/panel*

**Recommended combination**: Option 1 for baseline + Option 2 for a subset (10 cases × top-3 LLMs = 30 outputs) for qualitative validation of the automated scoring rubric.

### 9. Deliverables

| Output | Format | Content |
|--------|--------|---------|
| Expert scores dataset | CSV/JSON | Per-case expert scores (anonymized) |
| Reliability analysis | Table | Fleiss' Kappa, ICC values |
| Human benchmark | Table | Mean ± SD per dimension |
| Human vs LLM comparison | Table + Figures | All comparison metrics |
| Error analysis | Report | Qualitative error patterns |
| Manuscript section | Text | Methods + Results for Q1 paper |

### 10. Timeline

| Phase | Duration | Activities |
|-------|----------|-----------|
| 1. Expert recruitment | 2-4 weeks | Identify, contact, consent, compensate |
| 2. Materials preparation | 1 week | Prepare forms, randomize, test |
| 3. Expert scoring | 2 weeks | Distribute forms, collect responses |
| 4. Data analysis | 1 week | Compute all metrics, generate figures |
| 5. Write-up | 1 week | Draft manuscript section |

### 11. Anticipated Results (Hypotheses)

- H1: Top LLMs (Qwen3.5-Plus, Kimi-K2.5, GLM-5.1) perform within human range on overall score
- H2: Human experts significantly outperform all LLMs on D2 (formula accuracy) — especially for rare/obscure formulas
- H3: LLMs match or exceed humans on D1 (structural completeness) — output formatting advantage
- H4: Human-LLM agreement is higher for easy cases, diverges significantly for hard cases
- H5: Inter-rater reliability among humans is moderate (κ=0.5-0.7), reflecting genuine clinical disagreement
