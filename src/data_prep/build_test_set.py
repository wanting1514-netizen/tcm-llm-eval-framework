"""Build structured test cases from TCM knowledge base files.

Extracts symptom→syndrome→formula triples from shanghanlun.md,
formula-patterns.md, and symptom-index.md, then constructs
natural clinical vignettes as test cases.

Test case format:
    {
        "case_id": "TCM-001",
        "vignette": "Natural clinical description of a patient...",
        "expected_syndrome": "六经辨证结果",
        "expected_formula": "推荐经方",
        "source": "伤寒论/金匮要略",
        "key_symptoms": ["症状1", "症状2"],
        "channel": "六经名称",
    }
"""
import re
import json
import os
import random

DATA_DIR = os.path.expanduser("~/Desktop/tcm_llm_eval_framework/data")


# ── 自然临床场景模板 ──
VIGNETTE_TEMPLATES = [
    "患者近日出现{symptoms}。来诊时神清，精神可。",
    "患者，{symptoms}。前来就诊，要求中医药治疗。",
    "一患者来诊，主诉：{symptoms}。",
    "就诊患者自述{symptoms}。",
    "患者{symptoms}，为求中医诊治而来。",
]

# 症状→自然语言描述映射（让vignette更像真实病历）
SYMPTOM_TO_VIGNETTE = {
    "有汗": "有汗出",
    "无汗": "无汗出",
    "恶风": "恶风",
    "恶寒": "恶寒明显",
    "脉缓": "脉象浮缓",
    "脉紧": "脉象浮紧",
    "脉浮": "脉浮",
    "发热": "发热",
    "项背强": "项背部僵硬不适",
    "烦躁": "烦躁不安",
    "口渴": "口渴",
    "大便": "大便",
    "小便": "小便",
    "腹痛": "腹痛",
    "腹胀": "腹胀",
    "便秘": "便秘",
    "下利": "腹泻",
    "心悸": "自觉心慌心悸",
    "失眠": "失眠",
    "不寐": "失眠",
    "手足冷": "手足不温，四肢逆冷",
    "咽痛": "咽喉疼痛",
    "咳嗽": "咳嗽",
    "喘": "气喘",
    "胸胁苦满": "胸胁部胀满不适",
    "恶心": "恶心",
    "呕吐": "呕吐",
}

# ── 方剂-证候金标准 ──
# 手动构建的高质量金标准：伤寒论经典症状→证型→方剂映射
GOLD_STANDARD_CASES = [
    # 太阳病
    {"symptoms": "发热，恶风，汗出，脉浮缓，鼻塞", "syndrome": "太阳中风证", "formula": "桂枝汤", "channel": "太阳病"},
    {"symptoms": "发热，恶寒，无汗，身痛腰痛，骨节疼痛，脉浮紧，气喘", "syndrome": "太阳伤寒证", "formula": "麻黄汤", "channel": "太阳病"},
    {"symptoms": "项背强几几，无汗，恶风", "syndrome": "太阳伤寒证", "formula": "葛根汤", "channel": "太阳病"},
    {"symptoms": "发热恶寒，无汗，烦躁，身痛，脉浮紧", "syndrome": "表寒里热证", "formula": "大青龙汤", "channel": "太阳病"},
    {"symptoms": "恶寒发热，无汗，咳喘，心下有水气，干呕", "syndrome": "外寒内饮证", "formula": "小青龙汤", "channel": "太阳病"},
    {"symptoms": "发热恶寒，有汗，项背强几几", "syndrome": "太阳中风证", "formula": "桂枝加葛根汤", "channel": "太阳病"},
    {"symptoms": "汗漏不止，恶风，小便难，四肢微急", "syndrome": "太阳中风兼阳虚证", "formula": "桂枝加附子汤", "channel": "太阳病"},
    {"symptoms": "发汗后，心下悸，喜按", "syndrome": "心阳虚证", "formula": "桂枝甘草汤", "channel": "太阳病"},
    {"symptoms": "昼日烦躁不得眠，夜而安静，脉沉微", "syndrome": "阳虚烦躁证", "formula": "干姜附子汤", "channel": "太阳病"},
    {"symptoms": "发汗后，身疼痛，脉沉迟", "syndrome": "营血不足证", "formula": "桂枝加芍药生姜各一两人参三两新加汤", "channel": "太阳病"},
    # 少阳病
    {"symptoms": "往来寒热，胸胁苦满，默默不欲饮食，心烦喜呕，口苦，咽干，目眩", "syndrome": "少阳病证", "formula": "小柴胡汤", "channel": "少阳病"},
    {"symptoms": "发热微恶寒，肢节烦痛，微呕，心下支结", "syndrome": "太阳少阳并病", "formula": "柴胡桂枝汤", "channel": "少阳/太阳"},
    {"symptoms": "胸胁满微结，小便不利，渴而不呕，但头汗出", "syndrome": "少阳病兼水饮证", "formula": "柴胡桂枝干姜汤", "channel": "少阳病"},
    {"symptoms": "少阳证不解，胸胁满而呕，日晡所发潮热，微利", "syndrome": "少阳兼阳明证", "formula": "柴胡加芒硝汤", "channel": "少阳/阳明"},
    {"symptoms": "胸满烦惊，小便不利，谵语，一身尽重不可转侧", "syndrome": "少阳兼烦惊证", "formula": "柴胡加龙骨牡蛎汤", "channel": "少阳病"},
    # 阳明病
    {"symptoms": "高热，大汗出，大烦渴，脉洪大", "syndrome": "阳明经热证", "formula": "白虎汤", "channel": "阳明病"},
    {"symptoms": "高热，大汗，大烦渴不解，舌苔干燥，脉洪大", "syndrome": "阳明经热津伤证", "formula": "白虎加人参汤", "channel": "阳明病"},
    {"symptoms": "大便硬结，潮热谵语，腹满拒按，手足濈然汗出，脉沉实", "syndrome": "阳明腑实重证", "formula": "大承气汤", "channel": "阳明病"},
    {"symptoms": "潮热，大便硬，腹满，能食，放屁", "syndrome": "阳明腑实轻证", "formula": "小承气汤", "channel": "阳明病"},
    {"symptoms": "蒸蒸发热，大便不通，心烦", "syndrome": "阳明燥热证", "formula": "调胃承气汤", "channel": "阳明病"},
    {"symptoms": "大便干结如羊屎，小便数，不更衣十日无所苦", "syndrome": "脾约证", "formula": "麻子仁丸", "channel": "阳明病"},
    {"symptoms": "小便不利，口渴，发热，脉浮", "syndrome": "蓄水证", "formula": "五苓散", "channel": "太阳/阳明"},
    # 太阴病
    {"symptoms": "腹满时痛，食不下，自利不渴，呕吐", "syndrome": "太阴虚寒证", "formula": "理中汤", "channel": "太阴病"},
    {"symptoms": "腹满时痛，食不下", "syndrome": "太阴病证", "formula": "桂枝加芍药汤", "channel": "太阴病"},
    {"symptoms": "下利不止，心下痞硬，表证未解", "syndrome": "太阴虚寒下利证", "formula": "桂枝人参汤", "channel": "太阴病"},
    # 少阴病
    {"symptoms": "脉微细，但欲寐，四肢厥冷，下利清谷", "syndrome": "少阴寒化证", "formula": "四逆汤", "channel": "少阴病"},
    {"symptoms": "心中烦，不得卧，口干，舌红少苔", "syndrome": "少阴热化证", "formula": "黄连阿胶汤", "channel": "少阴病"},
    {"symptoms": "小便不利，腹痛，四肢沉重疼痛，下利", "syndrome": "少阴水气证", "formula": "真武汤", "channel": "少阴病"},
    {"symptoms": "咽痛，胸满心烦，下利", "syndrome": "少阴咽痛证", "formula": "猪肤汤", "channel": "少阴病"},
    {"symptoms": "手足厥寒，脉细欲绝", "syndrome": "厥阴血虚寒凝证", "formula": "当归四逆汤", "channel": "厥阴病"},
    # 太阳蓄血
    {"symptoms": "少腹急结或硬满，小便自利，其人如狂或善忘", "syndrome": "太阳蓄血证", "formula": "桃核承气汤", "channel": "太阳病"},
    {"symptoms": "少腹硬满，小便自利，发狂，善忘，大便色黑", "syndrome": "太阳蓄血重证", "formula": "抵当汤", "channel": "太阳病"},
    # 厥阴病
    {"symptoms": "消渴，气上撞心，心中疼热，饥而不欲食，下利", "syndrome": "厥阴病证", "formula": "乌梅丸", "channel": "厥阴病"},
    # 变证
    {"symptoms": "虚烦不得眠，心中懊憹，反复颠倒", "syndrome": "热扰胸膈证", "formula": "栀子豉汤", "channel": "太阳病/阳明病"},
    {"symptoms": "心下痞满，按之软，大便不调", "syndrome": "热痞证", "formula": "大黄黄连泻心汤", "channel": "太阳病"},
    {"symptoms": "心下痞满，噫气不除，反胃", "syndrome": "胃虚痰阻证", "formula": "旋覆代赭汤", "channel": "太阳病"},
    {"symptoms": "往来寒热，胸胁苦满，呕吐，心下急痛", "syndrome": "少阳阳明合病", "formula": "大柴胡汤", "channel": "少阳/阳明"},
    {"symptoms": "少阴病，始得之，反发热，脉沉", "syndrome": "少阴兼表证", "formula": "麻黄附子细辛汤", "channel": "少阴病"},
    {"symptoms": "脉结代，心动悸", "syndrome": "心阴阳两虚证", "formula": "炙甘草汤", "channel": "太阳病"},
    {"symptoms": "下利，肠鸣，心下痞硬，干呕", "syndrome": "寒热错杂痞证", "formula": "半夏泻心汤", "channel": "太阳病"},
    {"symptoms": "小便不利，发热，口渴，脉浮", "syndrome": "膀胱气化不利证", "formula": "五苓散", "channel": "太阳病"},
    {"symptoms": "发热，下利，汗出，脉促", "syndrome": "太阳阳明协热利", "formula": "葛根芩连汤", "channel": "太阳/阳明"},
    {"symptoms": "腹满胀痛，潮热，大便不通，手足汗出", "syndrome": "阳明腑实证", "formula": "大承气汤", "channel": "阳明病"},
    {"symptoms": "心下痞硬，噫气不除，反胃呕吐", "syndrome": "胃虚痰阻证", "formula": "旋覆代赭汤", "channel": "太阳病"},
]


def make_natural_vignette(symptoms: str) -> str:
    """Convert structured symptom list into a natural clinical vignette."""
    # Apply natural language substitutions
    natural = symptoms
    for kw, replacement in SYMPTOM_TO_VIGNETTE.items():
        natural = natural.replace(kw, replacement)

    template = random.choice(VIGNETTE_TEMPLATES)
    return template.format(symptoms=natural)


def parse_formula_patterns() -> list[dict]:
    """Parse formula-patterns.md and extract structured formula knowledge."""
    path = os.path.join(DATA_DIR, "formula-patterns.md")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    sections = re.split(r"^## ", text, flags=re.MULTILINE)
    formulas = []
    for section in sections:
        if not section.strip():
            continue
        lines = section.strip().split("\n")
        channel = lines[0].strip()
        table_lines = [l for l in lines if l.strip().startswith("|")
                       and "方剂" not in l and "---" not in l]
        for row in table_lines:
            cols = [c.strip() for c in row.split("|")]
            if len(cols) >= 4:
                formula_name = cols[1].strip().rstrip("＊*")
                syndrome_desc = cols[2].strip() if len(cols) > 2 else ""
                formulas.append({
                    "formula": formula_name,
                    "syndrome_desc": syndrome_desc,
                    "channel": channel,
                })
    return formulas


def parse_symptom_rules() -> list[dict]:
    """Parse symptom-index.md to extract symptom→diagnosis rules."""
    path = os.path.join(DATA_DIR, "symptom-index.md")
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    rules = []
    sections = re.split(r"^## ", text, flags=re.MULTILINE)
    for section in sections:
        lines = section.strip().split("\n")
        if not lines or len(lines) < 2:
            continue
        header = lines[0].strip()
        if header in ("快速分水岭",):
            continue

        # Find "课程辨法" section (may have newline after colon)
        parts = section.split("课程辨法")
        if len(parts) < 2:
            continue

        content = parts[1].strip()
        # Remove leading "：" or ":\n"
        content = re.sub(r"^[：:]\s*\n?", "", content)

        # Extract bullet points with "："
        for line in content.split("\n"):
            line = line.strip()
            line = re.sub(r"^[-*]\s*", "", line)
            if "：" in line and ("汤" in line or "方向" in line):
                parts_line = line.split("：", 1)
                symptom_part = parts_line[0].strip()
                result_part = parts_line[1].strip()

                # Extract formula name
                formula_match = re.search(r"([^，。、,]*汤)[^。]*", result_part)
                formula = formula_match.group(1).strip() if formula_match else ""

                # Extract syndrome
                syndrome = result_part.split("，")[0].strip() if "，" in result_part else result_part
                syndrome = syndrome.replace("方向", "").strip()

                if formula:
                    rules.append({
                        "symptom_cluster": symptom_part,
                        "syndrome": syndrome,
                        "formula": formula,
                        "section": header,
                    })
    return rules


def build_test_set(n_cases: int = 50) -> list[dict]:
    """Build the complete test set from all available data sources."""
    test_cases = []

    # Use the manually curated gold standard first (highest quality)
    for i, case in enumerate(GOLD_STANDARD_CASES):
        if len(test_cases) >= n_cases:
            break
        vignette = make_natural_vignette(case["symptoms"])
        key_symptoms = [s.strip() for s in case["symptoms"].split("，")]
        test_cases.append({
            "case_id": f"TCM-{i+1:03d}",
            "vignette": vignette,
            "expected_syndrome": case["syndrome"],
            "expected_formula": case["formula"],
            "key_symptoms": key_symptoms,
            "source": "伤寒论金标准",
            "channel": case["channel"],
            "raw_symptoms": case["symptoms"],
        })

    # Supplement with formula-patterns.md entries
    if len(test_cases) < n_cases:
        formulas = parse_formula_patterns()
        for i, f in enumerate(formulas):
            if len(test_cases) >= n_cases:
                break
            if not f["syndrome_desc"]:
                continue
            # Skip if this formula is already in the test set
            if any(c["expected_formula"] == f["formula"] for c in test_cases):
                continue
            case_id = f"TCM-{len(test_cases)+1:03d}"
            test_cases.append({
                "case_id": case_id,
                "vignette": f"患者来诊，表现有{f['syndrome_desc']}。请辨证论治。",
                "expected_syndrome": f["channel"],
                "expected_formula": f["formula"],
                "key_symptoms": [s.strip() for s in f["syndrome_desc"].split("，")[:5]],
                "source": "formula-patterns.md",
                "channel": f["channel"],
            })

    # Supplement with symptom rules
    if len(test_cases) < n_cases:
        rules = parse_symptom_rules()
        for i, r in enumerate(rules):
            if len(test_cases) >= n_cases:
                break
            if any(c["expected_formula"] == r["formula"] for c in test_cases):
                continue
            case_id = f"TCM-{len(test_cases)+1:03d}"
            test_cases.append({
                "case_id": case_id,
                "vignette": f"患者主诉：{r['symptom_cluster']}。请辨证论治。",
                "expected_syndrome": r["syndrome"],
                "expected_formula": r["formula"],
                "key_symptoms": [s.strip() for s in r["symptom_cluster"].split("、")],
                "source": "symptom-index.md",
                "channel": r["section"],
            })

    random.shuffle(test_cases)
    return test_cases[:n_cases]


def save_test_set(test_cases: list[dict], path: str = None):
    """Save test set to JSON."""
    if path is None:
        path = os.path.join(DATA_DIR, "test_set.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(test_cases, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(test_cases)} test cases to {path}")

    # Also save a readable text version
    txt_path = path.replace(".json", ".txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"TCM LLM Evaluation Test Set ({len(test_cases)} cases)\n")
        f.write("=" * 60 + "\n\n")
        for i, case in enumerate(test_cases):
            f.write(f"[{case['case_id']}] {case['expected_formula']}\n")
            f.write(f"  {case['vignette']}\n")
            f.write(f"  证型: {case['expected_syndrome']} | 经方: {case['expected_formula']}\n\n")
    print(f"Also saved readable version to {txt_path}")


if __name__ == "__main__":
    cases = build_test_set(50)
    save_test_set(cases)
