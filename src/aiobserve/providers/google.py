"""Extract usage from Google Gemini responses.

Both the new ``google-genai`` SDK and the older ``google-generativeai`` SDK
expose ``response.usage_metadata`` with ``prompt_token_count``,
``candidates_token_count`` and ``total_token_count``.
"""

from __future__ import annotations

from typing import Any

from .base import as_int, attr, normalize


def extract(response: Any) -> dict:
    usage = attr(response, "usage_metadata", "usageMetadata")
    model = attr(response, "model_version", "model")
    input_tokens = attr(usage, "prompt_token_count", "promptTokenCount")
    # "Thoughts" (thinking) tokens are billed at the output rate but are not
    # included in candidates_token_count, so fold them into output_tokens.
    output_tokens = as_int(attr(usage, "candidates_token_count", "candidatesTokenCount"))
    output_tokens += as_int(attr(usage, "thoughts_token_count", "thoughtsTokenCount"))
    total_tokens = attr(usage, "total_token_count", "totalTokenCount")
    return normalize("google", model, input_tokens, output_tokens, total_tokens)
