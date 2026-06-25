"""Data model for a single AI/LLM usage record.

Kept in its own module so both :mod:`aiobserve.core` and
:mod:`aiobserve.storage` can import it without a circular dependency.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional


def utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string (always ``+00:00``)."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class UsageRecord:
    """One tracked AI call: who, what model, how many tokens, cost and latency."""

    provider: Optional[str] = None
    model: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: Optional[float] = None
    success: bool = True
    session_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utcnow_iso)
    id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_row(self) -> tuple:
        """Tuple of column values in the order used by the SQL ``INSERT``."""
        return (
            self.timestamp,
            self.provider,
            self.model,
            int(self.input_tokens or 0),
            int(self.output_tokens or 0),
            int(self.total_tokens or 0),
            float(self.cost_usd or 0.0),
            self.latency_ms,
            1 if self.success else 0,
            self.session_id,
            json.dumps(self.metadata or {}),
        )

    @classmethod
    def from_row(cls, row: Any) -> "UsageRecord":
        """Rebuild a record from a ``sqlite3.Row`` (or any mapping)."""
        raw_meta = row["metadata"]
        try:
            meta = json.loads(raw_meta) if raw_meta else {}
        except (TypeError, ValueError):
            meta = {}
        return cls(
            id=row["id"],
            timestamp=row["timestamp"],
            provider=row["provider"],
            model=row["model"],
            input_tokens=row["input_tokens"] or 0,
            output_tokens=row["output_tokens"] or 0,
            total_tokens=row["total_tokens"] or 0,
            cost_usd=row["cost_usd"] or 0.0,
            latency_ms=row["latency_ms"],
            success=bool(row["success"]),
            session_id=row["session_id"],
            metadata=meta,
        )
