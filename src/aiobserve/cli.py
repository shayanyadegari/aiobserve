"""``aiobserve`` command-line interface.

    aiobserve stats [--since 7d] [--group-by model|provider|day|feature]
    aiobserve list  [--limit 20] [--since 24h]
    aiobserve export --format csv|jsonl [--out FILE] [--since 30d]
    aiobserve clear [--yes]
    aiobserve path
    aiobserve dashboard [--port 8501]

Pure standard library — no third-party dependencies required for everything
except ``dashboard`` (which needs the ``[dashboard]`` extra).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .storage import Storage, default_db_path


def _fmt_int(value: Optional[int]) -> str:
    return f"{value:,}" if value is not None else "-"


def _fmt_cost(value: Optional[float]) -> str:
    return f"${value:,.4f}" if value is not None else "-"


def _fmt_latency(value: Optional[float]) -> str:
    return f"{value:,.0f} ms" if value is not None else "-"


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        print("  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row)))


def _cmd_stats(storage: Storage, args: argparse.Namespace) -> int:
    data = storage.aggregate(
        since=args.since, provider=args.provider, model=args.model, group_by=args.group_by
    )
    totals = data["totals"]
    since_label = args.since or "all time"
    print(f"AI usage  (since: {since_label})")
    print(f"db: {storage.db_path}")
    print("-" * 40)
    print(f"Calls:          {_fmt_int(totals['calls'])}")
    print(f"Input tokens:   {_fmt_int(totals['input_tokens'])}")
    print(f"Output tokens:  {_fmt_int(totals['output_tokens'])}")
    print(f"Total tokens:   {_fmt_int(totals['total_tokens'])}")
    print(f"Cost (USD):     {_fmt_cost(totals['cost_usd'])}")
    print(f"Avg latency:    {_fmt_latency(totals['avg_latency_ms'])}")
    rate = totals["success_rate"]
    print(f"Success rate:   {f'{rate * 100:.1f}%' if rate is not None else '-'}")

    if args.group_by and data["groups"]:
        print()
        print(f"By {args.group_by}:")
        headers = [args.group_by, "calls", "in", "out", "total", "cost", "avg ms"]
        rows = [
            [
                str(g["key"]),
                _fmt_int(g["calls"]),
                _fmt_int(g["input_tokens"]),
                _fmt_int(g["output_tokens"]),
                _fmt_int(g["total_tokens"]),
                _fmt_cost(g["cost_usd"]),
                _fmt_latency(g["avg_latency_ms"]),
            ]
            for g in data["groups"]
        ]
        _print_table(headers, rows)
    return 0


def _cmd_list(storage: Storage, args: argparse.Namespace) -> int:
    records = storage.query(
        since=args.since, provider=args.provider, model=args.model, limit=args.limit
    )
    if not records:
        print("No usage recorded yet.")
        return 0
    headers = ["time (utc)", "provider", "model", "in", "out", "cost", "latency", "ok"]
    rows = []
    for r in records:
        rows.append(
            [
                r.timestamp[:19].replace("T", " "),
                r.provider or "-",
                r.model or "-",
                _fmt_int(r.input_tokens),
                _fmt_int(r.output_tokens),
                _fmt_cost(r.cost_usd),
                _fmt_latency(r.latency_ms),
                "ok" if r.success else "ERR",
            ]
        )
    _print_table(headers, rows)
    return 0


def _cmd_export(storage: Storage, args: argparse.Namespace) -> int:
    records = storage.query(since=args.since, provider=args.provider, model=args.model)
    out = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
    try:
        if args.format == "jsonl":
            for r in records:
                out.write(json.dumps(r.to_dict()) + "\n")
        else:  # csv
            fields = [
                "id", "timestamp", "provider", "model", "input_tokens",
                "output_tokens", "total_tokens", "cost_usd", "latency_ms",
                "success", "session_id", "metadata",
            ]
            writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for r in records:
                row = r.to_dict()
                row["metadata"] = json.dumps(row.get("metadata") or {})
                writer.writerow(row)
    finally:
        if args.out:
            out.close()
    if args.out:
        print(f"Exported {len(records)} record(s) to {args.out}")
    return 0


def _cmd_clear(storage: Storage, args: argparse.Namespace) -> int:
    count = storage.count()
    if count == 0:
        print("Nothing to clear.")
        return 0
    if not args.yes:
        reply = input(f"Delete all {count} record(s) from {storage.db_path}? [y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            print("Aborted.")
            return 1
    storage.clear()
    print(f"Cleared {count} record(s).")
    return 0


def _cmd_path(storage: Storage, args: argparse.Namespace) -> int:
    print(storage.db_path)
    return 0


def _cmd_dashboard(storage: Storage, args: argparse.Namespace) -> int:
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        print(
            "The dashboard needs Streamlit. Install it with:\n"
            "    pip install 'aiobserve[dashboard]'\n"
            "    # or: pip install streamlit pandas",
            file=sys.stderr,
        )
        return 1

    dashboard_path = os.path.join(os.path.dirname(__file__), "dashboard.py")
    env = dict(os.environ)
    env["AIOBSERVE_DB"] = storage.db_path
    cmd = [
        sys.executable, "-m", "streamlit", "run", dashboard_path,
        "--server.port", str(args.port),
    ]
    print(f"Launching dashboard on http://localhost:{args.port} (Ctrl+C to stop)")
    return subprocess.call(cmd, env=env)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiobserve",
        description="Observe and track your AI/LLM usage (tokens, cost, latency).",
    )
    parser.add_argument("--version", action="version", version=f"aiobserve {__version__}")
    parser.add_argument(
        "--db", default=None, help="Path to the usage database (default: $AIOBSERVE_DB or ~/.aiobserve/usage.db)"
    )
    sub = parser.add_subparsers(dest="command")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--since", help="Time window: 7d, 24h, 30m, 2w, all, or ISO date")
    common.add_argument("--provider", help="Filter by provider (openai, anthropic, google)")
    common.add_argument("--model", help="Filter by exact model id")

    p_stats = sub.add_parser("stats", parents=[common], help="Show aggregated usage totals")
    p_stats.add_argument(
        "--group-by", dest="group_by",
        help="Break down by: model, provider, day, session, or any metadata key (e.g. feature)",
    )
    p_stats.set_defaults(func=_cmd_stats)

    p_list = sub.add_parser("list", parents=[common], help="List recent calls")
    p_list.add_argument("--limit", type=int, default=20, help="Max rows (default: 20)")
    p_list.set_defaults(func=_cmd_list)

    p_export = sub.add_parser("export", parents=[common], help="Export records to CSV or JSONL")
    p_export.add_argument("--format", choices=["csv", "jsonl"], default="csv")
    p_export.add_argument("--out", help="Output file (default: stdout)")
    p_export.set_defaults(func=_cmd_export)

    p_clear = sub.add_parser("clear", help="Delete all recorded usage")
    p_clear.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    p_clear.set_defaults(func=_cmd_clear)

    p_path = sub.add_parser("path", help="Print the database path")
    p_path.set_defaults(func=_cmd_path)

    p_dash = sub.add_parser("dashboard", help="Launch the local web dashboard")
    p_dash.add_argument("--port", type=int, default=8501)
    p_dash.set_defaults(func=_cmd_dashboard)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    storage = Storage(args.db or default_db_path())
    try:
        return args.func(storage, args)
    except ValueError as exc:  # e.g. a bad --since spec
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
