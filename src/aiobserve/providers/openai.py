"""Extract usage from OpenAI responses.

Handles both the Chat Completions API (``usage.prompt_tokens`` /
``usage.completion_tokens``) and the Responses API (``usage.input_tokens`` /
``usage.output_tokens``).
"""

from __future__ import annotations

from typing import Any

from .base import attr, normalize


def extract(response: Any) -> dict:
    usage = attr(response, "usage")
    model = attr(response, "model")
    input_tokens = attr(usage, "prompt_tokens", "input_tokens")
    output_tokens = attr(usage, "completion_tokens", "output_tokens")
    total_tokens = attr(usage, "total_tokens")
    return normalize("openai", model, input_tokens, output_tokens, total_tokens)
