from datetime import datetime, timedelta, timezone

import pytest

from aiobserve.models import UsageRecord
from aiobserve.storage import Storage, parse_since


@pytest.fixture
def storage(tmp_path):
    return Storage(str(tmp_path / "usage.db"))


def _rec(**kw):
    defaults = dict(provider="openai", model="gpt-4o", input_tokens=100,
                    output_tokens=50, total_tokens=150, cost_usd=0.001, latency_ms=120.0)
    defaults.update(kw)
    return UsageRecord(**defaults)


def test_insert_and_query_roundtrip(storage):
    rid = storage.insert(_rec(metadata={"feature": "demo"}))
    assert rid >= 1
    records = storage.query()
    assert len(records) == 1
    r = records[0]
    assert r.provider == "openai"
    assert r.model == "gpt-4o"
    assert r.total_tokens == 150
    assert r.metadata == {"feature": "demo"}
    assert r.success is True


def test_count_and_clear(storage):
    storage.insert(_rec())
    storage.insert(_rec())
    assert storage.count() == 2
    storage.clear()
    assert storage.count() == 0


def test_filters(storage):
    storage.insert(_rec(provider="openai", model="gpt-4o"))
    storage.insert(_rec(provider="anthropic", model="claude-sonnet-4"))
    assert len(storage.query(provider="openai")) == 1
    assert len(storage.query(model="claude-sonnet-4")) == 1


def test_limit(storage):
    for _ in range(5):
        storage.insert(_rec())
    assert len(storage.query(limit=3)) == 3


def test_aggregate_totals(storage):
    storage.insert(_rec(input_tokens=100, output_tokens=50, total_tokens=150, cost_usd=0.01, latency_ms=100.0))
    storage.insert(_rec(input_tokens=200, output_tokens=100, total_tokens=300, cost_usd=0.02, latency_ms=200.0))
    totals = storage.aggregate()["totals"]
    assert totals["calls"] == 2
    assert totals["input_tokens"] == 300
    assert totals["total_tokens"] == 450
    assert totals["cost_usd"] == pytest.approx(0.03)
    assert totals["avg_latency_ms"] == 150.0
    assert totals["success_rate"] == 1.0


def test_aggregate_group_by_model(storage):
    storage.insert(_rec(model="gpt-4o", cost_usd=0.05))
    storage.insert(_rec(model="gpt-4o", cost_usd=0.05))
    storage.insert(_rec(model="claude-sonnet-4", cost_usd=0.01))
    groups = storage.aggregate(group_by="model")["groups"]
    assert groups[0]["key"] == "gpt-4o"  # sorted by cost desc
    assert groups[0]["calls"] == 2
    assert groups[0]["cost_usd"] == pytest.approx(0.10)


def test_aggregate_group_by_metadata_key(storage):
    storage.insert(_rec(metadata={"feature": "search"}))
    storage.insert(_rec(metadata={"feature": "chat"}))
    storage.insert(_rec(metadata={}))  # missing key -> "(none)"
    groups = storage.aggregate(group_by="feature")["groups"]
    keys = {g["key"] for g in groups}
    assert keys == {"search", "chat", "(none)"}


def test_since_filter(storage):
    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    storage.insert(_rec(timestamp=old))
    storage.insert(_rec())  # now
    assert len(storage.query(since="7d")) == 1
    assert len(storage.query(since="all")) == 2


def test_parse_since_variants():
    assert parse_since(None) is None
    assert parse_since("all") is None
    now = datetime.now(timezone.utc)
    one_day_ago = parse_since("1d")
    assert abs((now - one_day_ago) - timedelta(days=1)) < timedelta(seconds=5)
    iso = parse_since("2026-01-01")
    assert iso.year == 2026 and iso.tzinfo is not None


def test_parse_since_invalid_raises():
    with pytest.raises(ValueError):
        parse_since("nonsense")


def test_parse_since_accepts_z_suffix():
    dt = parse_since("2026-01-01T00:00:00Z")
    assert dt.year == 2026 and dt.tzinfo is not None


def test_in_memory_database_works():
    s = Storage(":memory:")
    s.insert(_rec())
    s.insert(_rec())
    assert s.count() == 2
    assert len(s.query()) == 2
    assert s.aggregate()["totals"]["calls"] == 2
