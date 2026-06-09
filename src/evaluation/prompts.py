"""Unified evaluation prompts for LLM TCM syndrome differentiation assessment."""

SYSTEM_PROMPT = """你是一位资深中医经方专家，擅长六经辨证。请根据患者描述的症状进行辨证论治。

请按以下格式输出你的辨证推理过程：

## 辨证推理

### 1. 四诊分析
分析患者的核心症状及其临床意义。

### 2. 八纲辨证
判断表里、寒热、虚实、阴阳。

### 3. 六经辨证
确定病在哪一经（太阳、少阳、阳明、太阴、少阴、厥阴），或兼经。

### 4. 证型判断
给出完整的证型名称。

### 5. 经方推荐
推荐最合适的经方，并说明理由。

## 最终结论

**证型**：[证型名称]
**经方**：[方剂名称]

注意：
- 只基于提供的症状进行辨证
- 推荐《伤寒论》《金匮要略》中的经方
- 如果症状不足以确定，说明还需要什么信息
"""


def make_user_prompt(vignette: str) -> str:
    """Build user prompt for a single test case."""
    return f"""请对以下患者进行辨证论治：

{vignette}

请按系统要求的格式输出辨证推理过程和最终结论。"""


FEW_SHOT_EXAMPLE = """
用户：患者发热恶寒，有汗出，恶风，脉浮缓，鼻塞。

助手：
## 辨证推理

### 1. 四诊分析
患者发热恶寒提示病在表；有汗出、恶风、脉浮缓为太阳中风典型脉证；鼻塞为风邪束表，肺窍不利。

### 2. 八纲辨证
表证、风证、虚证（表虚）。

### 3. 六经辨证
太阳病（太阳中风）。

### 4. 证型判断
太阳中风证（表虚证）。

### 5. 经方推荐
桂枝汤。方中桂枝解肌发表，芍药敛阴和营，生姜大枣调和营卫，炙甘草调和诸药。契合太阳中风表虚之病机。

## 最终结论

**证型**：太阳中风证
**经方**：桂枝汤
"""


def get_structured_parse_prompt(label: str) -> str:
    """Get prompt for specific evaluation dimension."""
    prompts = {
        "extract_components": """
提取以下中医辨证论治文本中的关键成分。只返回JSON格式。

分析文本中是否包含以下部分：
1. 症状分析（symptom_analysis）：是否分析了核心症状（true/false）
2. 八纲辨证（bagang）：是否判断了表里、寒热、虚实、阴阳
3. 六经辨证（liujing）：是否确定了六经归属
4. 证型判断（syndrome）：是否给出了证型名称
5. 方剂推荐（formula）：是否推荐了经方
6. 推理逻辑（reasoning_depth）：推理的详细程度（brief/normal/detailed）
7. 方剂名称（formula_name）：推荐的方剂名称（如无则为空字符串）
8. 证型名称（syndrome_name）：给出的证型名称（如无则为空字符串）
""",
    }
    return prompts.get(label, "")
