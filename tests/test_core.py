import asyncio
from types import SimpleNamespace

import pytest

from aiobserve.core import Tracker


@pytest.fixture
def tracker(tmp_path):
    return Tracker(db_path=str(tmp_path / "usage.db"))


def _openai_resp(model="gpt-4o", prompt=100, completion=40):
    return SimpleNamespace(
        model=model,
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion,
                              total_tokens=prompt + completion),
    )


def test_log_computes_cost(tracker):
    rec = tracker.log(provider="openai", model="gpt-4o", input_tokens=1_000_000, output_tokens=0)
    assert rec.cost_usd == 2.50
    assert rec.id is not None
    assert tracker.storage.count() == 1


def test_log_extra_kwargs_become_metadata(tracker):
    rec = tracker.log(provider="openai", model="gpt-4o", feature="search", user="bob")
    assert rec.metadata == {"feature": "search", "user": "bob"}


def test_log_explicit_cost_overrides_estimate(tracker):
    rec = tracker.log(provider="x", model="gpt-4o", input_tokens=1_000_000, cost_usd=0.0)
    assert rec.cost_usd == 0.0


def test_track_extracts_from_response(tracker):
    rec = tracker.track(_openai_resp(), provider="openai", feature="demo")
    assert rec.input_tokens == 100
    assert rec.output_tokens == 40
    assert rec.total_tokens == 140
    assert rec.model == "gpt-4o"
    assert rec.metadata == {"feature": "demo"}


def test_measure_records_latency(tracker):
    with tracker.measure(provider="openai", model="gpt-4o") as m:
        m.response = _openai_resp()
    assert m.record.latency_ms is not None
    assert m.record.latency_ms >= 0
    assert m.record.input_tokens == 100
    assert m.record.success is True


def test_measure_records_failure_with_error(tracker):
    with pytest.raises(RuntimeError):
        with tracker.measure(provider="openai", model="gpt-4o") as m:
            raise RuntimeError("boom")
    records = tracker.records()
    assert len(records) == 1
    assert records[0].success is False
    assert records[0].metadata.get("error") == "RuntimeError"


def test_observe_decorator_sync(tracker):
    @tracker.observe(provider="openai", model="gpt-4o", feature="wrapped")
    def call():
        return _openai_resp()

    resp = call()
    assert resp.model == "gpt-4o"  # original return value passes through
    rec = tracker.records()[0]
    assert rec.total_tokens == 140
    assert rec.metadata["feature"] == "wrapped"


def test_observe_decorator_async(tracker):
    @tracker.observe(provider="openai", model="gpt-4o")
    async def call():
        return _openai_resp()

    resp = asyncio.run(call())
    assert resp.model == "gpt-4o"
    assert tracker.storage.count() == 1


def test_disabled_tracker_does_not_store(tmp_path):
    t = Tracker(db_path=str(tmp_path / "u.db"), enabled=False)
    rec = t.log(provider="openai", model="gpt-4o", input_tokens=10)
    assert rec.id is None
    assert t.storage.count() == 0


def test_summary_via_tracker(tracker):
    tracker.log(provider="openai", model="gpt-4o", input_tokens=100, output_tokens=50)
    tracker.log(provider="anthropic", model="claude-sonnet-4", input_tokens=200, output_tokens=100)
    summary = tracker.summary(group_by="provider")
    assert summary["totals"]["calls"] == 2
    assert {g["key"] for g in summary["groups"]} == {"openai", "anthropic"}
