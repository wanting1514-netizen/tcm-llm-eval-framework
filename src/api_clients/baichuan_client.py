"""Baichuan API client - supports both general and medical endpoints"""
from openai import OpenAI

BAICHUAN_BASE_URL = "https://api.baichuan-ai.com/v1/"

client = OpenAI(
    api_key="sk-5ed3487a4f34288f420f2ddd2b7ac3f3",
    base_url=BAICHUAN_BASE_URL,
)


def call_baichuan(model: str, messages: list, api_type: str = "medical",
                  temperature: float = 0.3, max_tokens: int = 4096,
                  thinking: bool = True) -> str:
    """Call Baichuan API and return the assistant's response text.

    Args:
        model: Model name (e.g., "Baichuan-M3", "Baichuan4-Turbo")
        messages: OpenAI-format message list
        api_type: "medical" for M-series, "general" for Baichuan4 series
        temperature: Sampling temperature
        max_tokens: Max tokens in response
        thinking: Enable thinking mode (M2/M3 only)
    """
    kwargs = dict(
        model=model,
        messages=messages,
        stream=False,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    # Add thinking for medical models that support it
    if api_type == "medical" and thinking:
        kwargs["extra_body"] = {
            "thinking": {"budget_tokens": 2000}
        }

    completion = client.chat.completions.create(**kwargs)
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


def call_baichuan_medical(model: str, messages: list, **kwargs) -> str:
    """Shorthand for medical endpoint models (M2/M3).

    Plus models (M2-Plus, M3-Plus) use the same endpoint but
    don't support the thinking parameter.
    """
    has_thinking = "Plus" not in model and "M" in model
    return call_baichuan(model, messages, api_type="medical",
                         thinking=has_thinking, **kwargs)


def call_baichuan_general(model: str, messages: list, **kwargs) -> str:
    """Shorthand for general endpoint models (Baichuan4 series)."""
    return call_baichuan(model, messages, api_type="general", thinking=False, **kwargs)
