"""Provider detection and a unified ``extract_usage`` entry point."""

from __future__ import annotations

from typing import Any, Optional

from . import anthropic as _anthropic
from . import google as _google
from . import openai as _openai
from .base import attr, normalize

_EXTRACTORS = {
    "openai": _openai.extract,
    "anthropic": _anthropic.extract,
    "google": _google.extract,
}


def detect_provider(response: Any) -> Optional[str]:
    """Best-effort provider guess from the response object's module path."""
    module = (getattr(type(response), "__module__", "") or "").lower()
    if "anthropic" in module:
        return "anthropic"
    if "openai" in module:
        return "openai"
    if "google" in module or "genai" in module or "generativeai" in module:
        return "google"
    return None


def _generic_extract(response: Any, provider: Optional[str]) -> dict:
    """Fallback for unknown providers: try every common field name."""
    usage = attr(response, "usage", "usage_metadata", "usageMetadata") or response
    input_tokens = attr(usage, "input_tokens", "prompt_tokens", "prompt_token_count")
    output_tokens = attr(usage, "output_tokens", "completion_tokens", "candidates_token_count")
    total_tokens = attr(usage, "total_tokens", "total_token_count")
    model = attr(response, "model", "model_version")
    return normalize(provider, model, input_tokens, output_tokens, total_tokens)


def extract_usage(response: Any, provider: Optional[str] = None) -> dict:
    """Return ``{provider, model, input_tokens, output_tokens, total_tokens}``.

    Pass ``provider`` to skip auto-detection (recommended when you already know
    it). Never raises — returns an empty-ish dict if nothing can be read.
    """
    if response is None:
        return {}
    provider = provider or detect_provider(response)
    extractor = _EXTRACTORS.get(provider) if provider else None
    if extractor is not None:
        return extractor(response)
    return _generic_extract(response, provider)
