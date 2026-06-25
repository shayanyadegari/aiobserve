"""Shared helpers for reading token usage off provider response objects.

Everything here is duck-typed: we never import a provider SDK, we just read
attributes (or dict keys) off whatever object you hand us. That keeps
``aiobserve`` dependency-free and resilient to SDK version bumps.
"""

from __future__ import annotations

from typing import Any, Optional


def attr(obj: Any, *names: str) -> Any:
    """Return the first present, non-``None`` attribute/key from ``names``."""
    if obj is None:
        return None
    for name in names:
        value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if value is not None:
            return value
    return None


def as_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def normalize(
    provider: Optional[str],
    model: Any,
    input_tokens: Any,
    output_tokens: Any,
    total_tokens: Any = None,
) -> dict:
    """Build the canonical usage dict returned by every extractor."""
    inp = as_int(input_tokens)
    out = as_int(output_tokens)
    tot = as_int(total_tokens) or (inp + out)
    return {
        "provider": provider,
        "model": model,
        "input_tokens": inp,
        "output_tokens": out,
        "total_tokens": tot,
    }
