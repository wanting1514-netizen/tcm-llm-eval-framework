# Test Set Description

## Source
50 clinical cases derived from the Shang Han Lun (Treatise on Cold Damage Disorders) and Jing Gui Yao Lue (Synopsis of Golden Chamber) by Zhang Zhongjing, the foundational texts of Chinese herbal medicine (circa 200 CE).

## Case Structure
Each case contains:
- **case_id**: Unique identifier (TCM-001 to TCM-050)
- **vignette**: Natural language patient description (50-150 characters)
- **expected_syndrome**: Gold-standard TCM syndrome diagnosis
- **expected_formula**: Gold-standard classical formula recommendation
- **key_symptoms**: 2-5 critical symptoms for differential diagnosis
- **channel**: Six-meridian classification (Taiyang, Yangming, Shaoyang, Taiyin, Shaoyin, Jueyin)
- **difficulty**: Stratified as easy (12%), medium (48%), or hard (40%)
- **raw_symptoms**: Unstructured symptom list

## Coverage
- Six-meridian patterns: all 6 channels represented
- Formula diversity: ~40 unique classical formulas
- Source balance: Shang Han Lun and Jing Gui Yao Lue formulas

## Test Set Files
- Primary: `/Users/wanting/Desktop/tcm_llm_eval_framework/data/test_set.json` (50 cases)
- Expanded: `/Users/wanting/Desktop/tcm_llm_eval_framework/output/test_set_expanded.json` (200 cases)
