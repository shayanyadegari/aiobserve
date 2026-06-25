"""Streamlit dashboard for AI usage. Run it with ``aiobserve dashboard``.

Requires the ``[dashboard]`` extra (streamlit + pandas). It reads the same
database the rest of aiobserve writes to (``$AIOBSERVE_DB`` or the default).
"""

from __future__ import annotations

import os

try:
    import pandas as pd
    import streamlit as st
except ImportError as exc:  # pragma: no cover - only hit without the extra
    raise SystemExit(
        "The dashboard needs streamlit and pandas. Install with: "
        "pip install 'aiobserve[dashboard]'"
    ) from exc

from aiobserve.storage import Storage, default_db_path


def load_dataframe(db_path: str) -> "pd.DataFrame":
    records = Storage(db_path).query()
    rows = []
    for r in records:
        data = r.to_dict()
        meta = data.pop("metadata", {}) or {}
        data["feature"] = meta.get("feature")
        rows.append(data)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["date"] = df["timestamp"].dt.date
    return df


def main() -> None:
    st.set_page_config(page_title="AI Usage Observe", page_icon="📊", layout="wide")
    st.title("📊 AI Usage Observe")

    db_path = os.environ.get("AIOBSERVE_DB") or default_db_path()
    st.caption(f"Database: `{db_path}`")

    df = load_dataframe(db_path)
    if df.empty:
        st.info(
            "No usage recorded yet. Track a call from your code, e.g.\n\n"
            "```python\nimport aiobserve\n"
            "aiobserve.log(provider='openai', model='gpt-4o', "
            "input_tokens=120, output_tokens=80)\n```"
        )
        return

    # --- filters ---
    with st.sidebar:
        st.header("Filters")
        providers = sorted(p for p in df["provider"].dropna().unique())
        chosen = st.multiselect("Provider", providers, default=providers)
        min_date, max_date = df["date"].min(), df["date"].max()
        date_range = st.date_input("Date range", value=(min_date, max_date))

    view = df.copy()
    if chosen:
        view = view[view["provider"].isin(chosen)]
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start, end = date_range
        view = view[(view["date"] >= start) & (view["date"] <= end)]

    if view.empty:
        st.warning("No records match the current filters.")
        return

    # --- KPIs ---
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Calls", f"{len(view):,}")
    c2.metric("Total tokens", f"{int(view['total_tokens'].sum()):,}")
    c3.metric("Cost (USD)", f"${view['cost_usd'].sum():,.4f}")
    avg_latency = view["latency_ms"].dropna()
    c4.metric("Avg latency", f"{avg_latency.mean():,.0f} ms" if not avg_latency.empty else "-")

    # --- charts ---
    st.subheader("Cost over time")
    by_day = view.groupby("date")["cost_usd"].sum()
    st.bar_chart(by_day)

    left, right = st.columns(2)
    with left:
        st.subheader("Cost by model")
        st.bar_chart(view.groupby("model")["cost_usd"].sum().sort_values(ascending=False))
    with right:
        st.subheader("Tokens by provider")
        st.bar_chart(view.groupby("provider")["total_tokens"].sum().sort_values(ascending=False))

    # --- recent calls ---
    st.subheader("Recent calls")
    recent = view.sort_values("timestamp", ascending=False).head(200)
    st.dataframe(
        recent[
            ["timestamp", "provider", "model", "input_tokens", "output_tokens",
             "cost_usd", "latency_ms", "success", "feature"]
        ],
        use_container_width=True,
        hide_index=True,
    )


main()
