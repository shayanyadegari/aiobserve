"""aiobserve — tiny, self-hosted observability for your AI/LLM usage.

Track tokens, cost and latency across OpenAI, Anthropic and Gemini (or anything
else) with a one-line call, then inspect it from the CLI or a local dashboard.

Quick start::

    import aiobserve

    # 1) Hand it a provider response — tokens & cost are read automatically:
    resp = client.chat.completions.create(model="gpt-4o", messages=[...])
    aiobserve.track(resp, provider="openai", feature="chatbot")

    # 2) Or time the call and record it in one go:
    with aiobserve.measure(provider="anthropic", model="claude-sonnet-4") as m:
        m.response = client.messages.create(...)

    # 3) Or decorate the function that makes the call:
    @aiobserve.observe(provider="google", model="gemini-2.5-flash")
    def ask(prompt): ...

    # 4) Or log raw numbers yourself (works with any provider):
    aiobserve.log(provider="openai", model="gpt-4o",
                  input_tokens=120, output_tokens=80)

Then: ``aiobserve stats`` or ``aiobserve dashboard`` from your terminal.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from .core import Tracker, configure, get_tracker
from .models import UsageRecord
from .pricing import PRICING, estimate_cost

__version__ = "0.1.0"

__all__ = [
    "Tracker",
    "UsageRecord",
    "PRICING",
    "estimate_cost",
    "configure",
    "get_tracker",
    "log",
    "track",
    "measure",
    "observe",
    "summary",
    "records",
]


def log(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: Optional[int] = None,
    cost_usd: Optional[float] = None,
    latency_ms: Optional[float] = None,
    success: bool = True,
    session_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **extra: Any,
) -> UsageRecord:
    """Record one call from explicit numbers. See :meth:`Tracker.log`."""
    return get_tracker().log(
        provider=provider,
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        success=success,
        session_id=session_id,
        metadata=metadata,
        **extra,
    )


def track(
    response: Any,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    latency_ms: Optional[float] = None,
    success: bool = True,
    session_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **extra: Any,
) -> UsageRecord:
    """Record one call from a provider response. See :meth:`Tracker.track`."""
    return get_tracker().track(
        response,
        provider=provider,
        model=model,
        latency_ms=latency_ms,
        success=success,
        session_id=session_id,
        metadata=metadata,
        **extra,
    )


def measure(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **extra: Any,
):
    """Context manager that times a block. See :meth:`Tracker.measure`."""
    return get_tracker().measure(
        provider=provider, model=model, session_id=session_id, metadata=metadata, **extra
    )


def observe(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    session_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **extra: Any,
) -> Callable:
    """Decorator for a function returning a provider response. See :meth:`Tracker.observe`."""
    return get_tracker().observe(
        provider=provider, model=model, session_id=session_id, metadata=metadata, **extra
    )


def summary(
    since: Any = None,
    until: Any = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    group_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregated totals (and optional grouped breakdown). See :meth:`Tracker.summary`."""
    return get_tracker().summary(
        since=since, until=until, provider=provider, model=model, group_by=group_by
    )


def records(
    since: Any = None,
    until: Any = None,
    provider: Optional[str] = None,
    model: Optional[str] = None,
    limit: Optional[int] = None,
):
    """Return raw :class:`UsageRecord` rows. See :meth:`Tracker.records`."""
    return get_tracker().records(
        since=since, until=until, provider=provider, model=model, limit=limit
    )
