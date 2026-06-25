"""The Tracker: turns provider responses (or manual numbers) into stored records.

Most users never touch this directly — they call the module-level helpers in
:mod:`aiobserve` (``log``, ``track``, ``measure``, ``observe``, ``summary``),
which delegate to a lazily-created default tracker.
"""

from __future__ import annotations

import functools
import inspect
import os
import time
from typing import Any, Callable, Dict, Optional, Union
from datetime import datetime

from .models import UsageRecord
from .pricing import estimate_cost
from .providers import extract_usage
from .storage import Storage


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


class Tracker:
    """Records AI usage to a :class:`~aiobserve.storage.Storage` backend."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        enabled: bool = True,
        pricing: Optional[Dict[str, tuple]] = None,
    ) -> None:
        self.storage = Storage(db_path)
        self.enabled = enabled
        self.pricing = pricing

    # -- recording -------------------------------------------------------

    def log(
        self,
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
        """Record one call from explicit numbers. Cost is auto-computed from the
        pricing table when ``cost_usd`` is not given."""
        meta: Dict[str, Any] = dict(metadata or {})
        meta.update(extra)

        if total_tokens is None:
            total_tokens = (input_tokens or 0) + (output_tokens or 0)
        if cost_usd is None:
            cost_usd = estimate_cost(model, input_tokens, output_tokens, pricing=self.pricing)

        record = UsageRecord(
            provider=provider,
            model=model,
            input_tokens=input_tokens or 0,
            output_tokens=output_tokens or 0,
            total_tokens=total_tokens or 0,
            cost_usd=cost_usd or 0.0,
            latency_ms=latency_ms,
            success=success,
            session_id=session_id,
            metadata=meta,
        )
        if self.enabled:
            record.id = self.storage.insert(record)
        return record

    def track(
        self,
        response: Any,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        latency_ms: Optional[float] = None,
        success: bool = True,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> UsageRecord:
        """Record one call by extracting tokens straight from a provider response."""
        usage = extract_usage(response, provider=provider) if response is not None else {}
        return self.log(
            provider=provider or usage.get("provider"),
            model=model or usage.get("model"),
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("total_tokens"),
            latency_ms=latency_ms,
            success=success,
            session_id=session_id,
            metadata=metadata,
            **extra,
        )

    # -- timing helpers --------------------------------------------------

    def measure(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> "_Measure":
        """Context manager that times a block and records the response.

        Assign the provider response to ``.response`` inside the block::

            with tracker.measure(provider="openai", model="gpt-4o") as m:
                m.response = client.chat.completions.create(...)
        """
        return _Measure(self, provider, model, session_id, metadata, extra)

    def observe(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> Callable:
        """Decorator: wrap a function whose return value is a provider response.

        Latency is measured automatically and the response's usage is recorded;
        the original return value is passed through unchanged. Works on both
        sync and ``async def`` functions.
        """

        def decorator(func: Callable) -> Callable:
            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    with self.measure(provider, model, session_id, metadata, **extra) as m:
                        m.response = await func(*args, **kwargs)
                    return m.response

                return async_wrapper

            @functools.wraps(func)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                with self.measure(provider, model, session_id, metadata, **extra) as m:
                    m.response = func(*args, **kwargs)
                return m.response

            return wrapper

        return decorator

    # -- reading ---------------------------------------------------------

    def summary(self, **kwargs: Any) -> Dict[str, Any]:
        return self.storage.aggregate(**kwargs)

    def records(self, **kwargs: Any):
        return self.storage.query(**kwargs)

    def clear(self) -> None:
        self.storage.clear()


class _Measure:
    """Internal context manager returned by :meth:`Tracker.measure`."""

    def __init__(self, tracker, provider, model, session_id, metadata, extra):
        self._tracker = tracker
        self._provider = provider
        self._model = model
        self._session_id = session_id
        self._metadata = dict(metadata or {})
        self._extra = extra
        self.response: Any = None
        self.record: Optional[UsageRecord] = None

    def __enter__(self) -> "_Measure":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        latency_ms = (time.perf_counter() - self._start) * 1000.0
        success = exc_type is None
        metadata = dict(self._metadata)
        if not success and exc_type is not None:
            metadata.setdefault("error", exc_type.__name__)
        self.record = self._tracker.track(
            self.response,
            provider=self._provider,
            model=self._model,
            latency_ms=round(latency_ms, 2),
            success=success,
            session_id=self._session_id,
            metadata=metadata,
            **self._extra,
        )
        return False  # never suppress the original exception


# ----------------------------------------------------------------------
# Default tracker management
# ----------------------------------------------------------------------

_default_tracker: Optional[Tracker] = None


def get_tracker() -> Tracker:
    """Return the process-wide default tracker, creating it on first use.

    Honors ``AIOBSERVE_DISABLED`` (set it to turn recording into a no-op).
    """
    global _default_tracker
    if _default_tracker is None:
        _default_tracker = Tracker(enabled=not _truthy_env("AIOBSERVE_DISABLED"))
    return _default_tracker


def configure(
    db_path: Optional[str] = None,
    enabled: Optional[bool] = None,
    pricing: Optional[Dict[str, tuple]] = None,
) -> Tracker:
    """Replace the default tracker with a freshly configured one."""
    global _default_tracker
    if enabled is None:
        enabled = not _truthy_env("AIOBSERVE_DISABLED")
    _default_tracker = Tracker(db_path=db_path, enabled=enabled, pricing=pricing)
    return _default_tracker
