"""Supplementary configuration - latest model versions only."""
import os

BAICHUAN_API_KEY = "sk-5ed3487a4f34288f420f2ddd2b7ac3f3"

# Only the latest models for supplement
MODELS = {
    "deepseek-v4-flash": {
        "type": "tokenhub",
        "label": "DeepSeek-V4-Flash (最新)",
    },
    "glm-5.1": {
        "type": "tokenhub",
        "label": "GLM-5.1 (最新)",
    },
    "kimi-k2.6": {
        "type": "tokenhub",
        "label": "Kimi-K2.6 (最新)",
        "temperature": 1.0,
    },
    "hy3-preview": {
        "type": "tokenhub",
        "label": "腾讯混元 Hy3 (最新)",
    },
}

TEMPERATURE = 0.3
MAX_TOKENS = 4096
N_TEST_CASES = 50
THINKING_BUDGET = 2000
