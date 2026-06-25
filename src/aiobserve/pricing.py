"""Model pricing table and cost estimation.

Prices are in **USD per 1,000,000 tokens** as ``(input_rate, output_rate)``.

These numbers change often. Treat this table as a starting point and edit it to
match the prices you actually pay (your provider's pricing page, or a negotiated
rate). You can also override it at runtime without touching this file::

    import aiobserve
    aiobserve.configure(pricing={"my-model": (1.0, 2.0)})

Rates are the standard text tier. Long-context tiers (e.g. Gemini above 200k
tokens), audio input, and batch/cached rates differ and aren't modeled here.

Last reviewed: 2026-06. Always verify against the provider's current pricing.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# (input_per_1M, output_per_1M) in USD.
PRICING: Dict[str, Tuple[float, float]] = {
    # ---- OpenAI ----
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4-turbo": (10.00, 30.00),
    "gpt-3.5-turbo": (0.50, 1.50),
    "o3": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
    "o4-mini": (1.10, 4.40),
    "o1": (15.00, 60.00),
    "o1-mini": (1.10, 4.40),
    # ---- Anthropic ----
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "claude-3-opus": (15.00, 75.00),
    "claude-3-haiku": (0.25, 1.25),
    # ---- Google Gemini ----
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-pro": (1.25, 5.00),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-flash-8b": (0.0375, 0.15),
}


def _match(model: str, table: Dict[str, Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """Exact match, else the longest table key the id starts with."""
    if model in table:
        return table[model]
    m = model.lower()
    best: Optional[Tuple[float, float]] = None
    best_len = -1
    for key, rate in table.items():
        kl = key.lower()
        if m.startswith(kl) and len(kl) > best_len:
            best, best_len = rate, len(kl)
    return best


def _lookup(model: str, table: Dict[str, Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    """Find a rate for ``model``.

    Matches exactly, then by the longest table key the id starts with (handles
    dated/suffixed ids like ``gpt-4o-2024-08-06`` or
    ``claude-3-5-sonnet-20241022``). For provider-prefixed ids such as
    ``models/gemini-1.5-flash`` or ``openai/gpt-4o`` it retries on the segment
    after the last ``/``. Unknown models return ``None`` (cost ``0``) rather
    than risk a misleading match against an unrelated substring.
    """
    rate = _match(model, table)
    if rate is None and "/" in model:
        rate = _match(model.rsplit("/", 1)[-1], table)
    return rate


def estimate_cost(
    model: Optional[str],
    input_tokens: int = 0,
    output_tokens: int = 0,
    pricing: Optional[Dict[str, Tuple[float, float]]] = None,
) -> float:
    """Estimate the USD cost of a call.

    Returns ``0.0`` when the model is unknown so usage is still recorded (you
    just won't get a cost figure for it — add it to :data:`PRICING`).
    """
    if not model:
        return 0.0
    table = pricing if pricing is not None else PRICING
    rate = _lookup(model, table)
    if rate is None:
        return 0.0
    input_rate, output_rate = rate
    cost = (input_tokens or 0) / 1_000_000 * input_rate
    cost += (output_tokens or 0) / 1_000_000 * output_rate
    return round(cost, 6)
