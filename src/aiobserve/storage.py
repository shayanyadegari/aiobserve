"""SQLite-backed storage for usage records, plus query/aggregate helpers.

The default database lives at ``~/.aiobserve/usage.db`` so usage aggregates
across all your projects. Override it with the ``AIOBSERVE_DB`` environment
variable or :func:`aiobserve.configure`.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .models import UsageRecord

_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT    NOT NULL,
    provider      TEXT,
    model         TEXT,
    input_tokens  INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    total_tokens  INTEGER DEFAULT 0,
    cost_usd      REAL    DEFAULT 0,
    latency_ms    REAL,
    success       INTEGER DEFAULT 1,
    session_id    TEXT,
    metadata      TEXT
);
CREATE INDEX IF NOT EXISTS idx_usage_timestamp ON usage(timestamp);
CREATE INDEX IF NOT EXISTS idx_usage_model     ON usage(model);
CREATE INDEX IF NOT EXISTS idx_usage_provider  ON usage(provider);
"""

_DURATION_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks"}


def default_db_path() -> str:
    """Path to the usage DB (``AIOBSERVE_DB`` env var or ``~/.aiobserve/usage.db``)."""
    return os.environ.get("AIOBSERVE_DB") or str(Path.home() / ".aiobserve" / "usage.db")


def parse_since(value: Union[str, datetime, None]) -> Optional[datetime]:
    """Turn a time spec into a timezone-aware UTC datetime cutoff.

    Accepts a relative duration (``"7d"``, ``"24h"``, ``"30m"``, ``"2w"``),
    ``"all"``/``None`` (no cutoff), or an ISO date/datetime (``"2026-01-01"``).
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)

    text = str(value).strip()
    if text == "" or text.lower() == "all":
        return None

    unit = text[-1].lower()
    if unit in _DURATION_UNITS and text[:-1].isdigit():
        amount = int(text[:-1])
        return datetime.now(timezone.utc) - timedelta(**{_DURATION_UNITS[unit]: amount})

    # Python 3.9/3.10's fromisoformat() rejects a trailing "Z"; normalize it.
    iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(iso_text)
    except ValueError as exc:
        raise ValueError(
            f"Could not parse time spec {value!r}. "
            "Use e.g. '7d', '24h', '30m', 'all', or an ISO date like '2026-01-01'."
        ) from exc
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _summarize(records: List[UsageRecord]) -> Dict[str, Any]:
    calls = len(records)
    input_tokens = sum(r.input_tokens for r in records)
    output_tokens = sum(r.output_tokens for r in records)
    total_tokens = sum(r.total_tokens for r in records)
    cost = sum(r.cost_usd for r in records)
    latencies = [r.latency_ms for r in records if r.latency_ms is not None]
    successes = sum(1 for r in records if r.success)
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_usd": round(cost, 6),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
        "success_rate": round(successes / calls, 4) if calls else None,
    }


def _group_key(record: UsageRecord, group_by: str) -> Any:
    if group_by == "model":
        return record.model
    if group_by == "provider":
        return record.provider
    if group_by == "day":
        return record.timestamp[:10]
    if group_by == "session":
        return record.session_id
    # Any other key is looked up in metadata (e.g. "feature", "user").
    return record.metadata.get(group_by)


class Storage:
    """Thin SQLite wrapper. A fresh connection is opened per operation, which
    keeps it safe to use from threads and async tasks."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = os.path.expanduser(db_path or default_db_path())
        self._lock = threading.Lock()
        self._shared: Optional[sqlite3.Connection] = None
        if self.db_path == ":memory:":
            # Each new connection to ":memory:" is a *separate* empty database,
            # so an in-memory store must keep one long-lived connection and
            # reuse it for every operation.
            self._shared = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared.row_factory = sqlite3.Row
        else:
            parent = os.path.dirname(self.db_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._init()

    def _connect(self) -> sqlite3.Connection:
        if self._shared is not None:
            return self._shared
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(_SCHEMA)

    def insert(self, record: UsageRecord) -> int:
        sql = (
            "INSERT INTO usage (timestamp, provider, model, input_tokens, "
            "output_tokens, total_tokens, cost_usd, latency_ms, success, "
            "session_id, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        with self._lock, self._connect() as conn:
            cursor = conn.execute(sql, record.to_row())
            return int(cursor.lastrowid)

    def _cutoff_iso(self, value: Union[str, datetime, None]) -> Optional[str]:
        dt = parse_since(value)
        if dt is None:
            return None
        return dt.astimezone(timezone.utc).isoformat()

    def query(
        self,
        since: Union[str, datetime, None] = None,
        until: Union[str, datetime, None] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        success: Optional[bool] = None,
        limit: Optional[int] = None,
    ) -> List[UsageRecord]:
        where: List[str] = []
        params: List[Any] = []

        since_iso = self._cutoff_iso(since)
        if since_iso:
            where.append("timestamp >= ?")
            params.append(since_iso)

        until_iso = self._cutoff_iso(until)
        if until_iso:
            where.append("timestamp <= ?")
            params.append(until_iso)

        if provider:
            where.append("provider = ?")
            params.append(provider)
        if model:
            where.append("model = ?")
            params.append(model)
        if success is not None:
            where.append("success = ?")
            params.append(1 if success else 0)

        sql = "SELECT * FROM usage"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._lock, self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [UsageRecord.from_row(row) for row in rows]

    def aggregate(
        self,
        since: Union[str, datetime, None] = None,
        until: Union[str, datetime, None] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        group_by: Optional[str] = None,
    ) -> Dict[str, Any]:
        records = self.query(since=since, until=until, provider=provider, model=model)
        result: Dict[str, Any] = {
            "totals": _summarize(records),
            "group_by": group_by,
            "groups": [],
        }
        if group_by:
            buckets: Dict[Any, List[UsageRecord]] = {}
            for record in records:
                buckets.setdefault(_group_key(record, group_by), []).append(record)
            groups = []
            for key, items in buckets.items():
                summary = _summarize(items)
                summary["key"] = key if key is not None else "(none)"
                groups.append(summary)
            groups.sort(key=lambda g: g["cost_usd"], reverse=True)
            result["groups"] = groups
        return result

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM usage").fetchone()[0])

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM usage")
