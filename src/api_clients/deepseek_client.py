"""DeepSeek API client"""
import os
from openai import OpenAI

DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
)


def call_deepseek(messages: list, model: str = "deepseek-chat",
                  temperature: float = 0.3, max_tokens: int = 4096) -> str:
    """Call DeepSeek API and return response content."""
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=False,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    msg = completion.choices[0].message
    result = {
        "content": msg.content or "",
        "reasoning_content": getattr(msg, "reasoning_content", None) or "",
        "model": completion.model,
        "usage": {
            "prompt_tokens": completion.usage.prompt_tokens if completion.usage else 0,
            "completion_tokens": completion.usage.completion_tokens if completion.usage else 0,
        }
    }
    return result
