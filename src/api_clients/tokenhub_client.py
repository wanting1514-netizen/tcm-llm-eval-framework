"""Tencent Cloud TokenHub API client - multi-model aggregation platform."""
import ssl
import httpx
from openai import OpenAI

TOKENHUB_BASE_URL = "https://tokenhub.tencentmaas.com/v1"
TOKENHUB_API_KEY = "sk-4GALmfvsHNvregfiy4IAPt6KUNZJsnGxhWVgTNAGICMbXtC0"

# Custom SSL context: TokenHub server has TLS issues with Python's default SSL.
# Using CERT_NONE + TLSv1.2 to avoid UNEXPECTED_EOF_WHILE_READING errors.
# Also use a direct HTTP transport to bypass macOS system proxy (ClashX on :7890).
_ssl_ctx = ssl.create_default_context()
_ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
_ssl_ctx.check_hostname = False
_ssl_ctx.verify_mode = ssl.CERT_NONE
_transport = httpx.HTTPTransport(retries=1)
http_client = httpx.Client(verify=_ssl_ctx, transport=_transport, follow_redirects=True)
client = OpenAI(
    api_key=TOKENHUB_API_KEY,
    base_url=TOKENHUB_BASE_URL,
    http_client=http_client,
)

# TokenHub supports OpenAI-compatible chat completions
AVAILABLE_MODELS = [
    "minimax-m2.7",
    "deepseek-v3.2",
    "deepseek-v4-flash",
    "glm-5",
    "kimi-k2.5",
    "qwen3.5-plus",
    "hy3-preview",
]


def call_tokenhub(model: str, messages: list, **kwargs) -> dict:
    """Call any TokenHub-hosted model and return dict with content + usage."""
    timeout = kwargs.get("timeout", 300)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=kwargs.get("temperature", 0.3),
        max_tokens=kwargs.get("max_tokens", 4096),
        timeout=timeout,
    )
    msg = response.choices[0].message
    return {
        "content": msg.content or "",
        "reasoning_content": getattr(msg, "reasoning_content", None) or "",
        "model": response.model,
        "usage": {
            "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
            "completion_tokens": response.usage.completion_tokens if response.usage else 0,
        }
    }


def call_tokenhub_model(model_name: str, messages: list, **kwargs) -> dict:
    """Shorthand for calling any TokenHub model."""
    return call_tokenhub(model_name, messages, **kwargs)
