"""Extract usage from Anthropic (Claude) Messages API responses.

Anthropic reports ``usage.input_tokens`` and ``usage.output_tokens``. Prompt
caching adds ``cache_creation_input_tokens`` / ``cache_read_input_tokens``; we
surface those in the result so callers can record them, but the headline
``input_tokens`` is left as the SDK reports it.
"""

from __future__ import annotations

from typing import Any

from .base import as_int, attr, normalize


def extract(response: Any) -> dict:
    usage = attr(response, "usage")
    model = attr(response, "model")
    input_tokens = attr(usage, "input_tokens")
    output_tokens = attr(usage, "output_tokens")
    result = normalize("anthropic", model, input_tokens, output_tokens)

    cache_write = as_int(attr(usage, "cache_creation_input_tokens"))
    cache_read = as_int(attr(usage, "cache_read_input_tokens"))
    if cache_write:
        result["cache_creation_input_tokens"] = cache_write
    if cache_read:
        result["cache_read_input_tokens"] = cache_read
    return result
