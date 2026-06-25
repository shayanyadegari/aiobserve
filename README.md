# aiobserve

**Tiny, self-hosted observability for your AI/LLM usage.** Track tokens, cost
and latency across OpenAI, Anthropic and Gemini (or anything else) with a
one-line call — then inspect it from your terminal or a local dashboard.

No accounts, no servers, no telemetry leaving your machine. Just a small SQLite
file and a handful of helpers. Use it as a starting template and make it yours.

```python
import aiobserve

resp = client.chat.completions.create(model="gpt-4o", messages=[...])
aiobserve.track(resp, provider="openai", feature="chatbot")
```

```console
$ aiobserve stats --group-by model
AI usage  (since: all time)
db: /Users/you/.aiobserve/usage.db
----------------------------------------
Calls:          142
Input tokens:   1,204,330
Output tokens:  233,910
Total tokens:   1,438,240
Cost (USD):     $4.7821
Avg latency:    868 ms
Success rate:   99.3%

By model:
model            calls  in         out      total      cost      avg ms
---------------  -----  ---------  -------  ---------  --------  -------
gpt-4o           60     800,000    120,000  920,000    $3.2000   910 ms
claude-sonnet-4  42     300,000    90,000   390,000    $1.2500   780 ms
gemini-2.5-flash 40     104,330    23,910   128,240    $0.3321   820 ms
```

---

## Why

Every platform has its own heavyweight tracing now. `aiobserve` is the opposite:
a single dependency-free file you drop into any Python project to answer the
everyday questions — *how many tokens am I burning? what's it costing me? which
feature/model is the expensive one?* — without signing up for anything.

- **Zero core dependencies** — the tracking library is pure standard library.
- **Provider-aware** — auto-reads usage from OpenAI, Anthropic and Gemini SDK
  responses; falls back to a generic extractor for anything else.
- **Handy** — one import, four ways to record, a CLI, and an optional dashboard.
- **Yours** — local SQLite file you fully control; export to CSV/JSONL anytime.

## Install

```bash
pip install aiobserve            # core (CLI + tracking)
pip install "aiobserve[dashboard]"   # + the web dashboard (streamlit, pandas)
```

Working from this repo:

```bash
pip install -e ".[dev,dashboard]"
```

## Record usage — four ways

**1. Track a provider response** (tokens & cost read automatically):

```python
import aiobserve

resp = client.chat.completions.create(model="gpt-4o", messages=[...])
aiobserve.track(resp, provider="openai", feature="chatbot")
```

**2. Measure latency too** (context manager):

```python
with aiobserve.measure(provider="anthropic", model="claude-sonnet-4") as m:
    m.response = client.messages.create(...)
# latency, tokens and cost recorded on exit
```

**3. Decorate the calling function** (sync or async):

```python
@aiobserve.observe(provider="google", model="gemini-2.5-flash")
def ask(prompt):
    return client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
```

**4. Log raw numbers** (works with any provider, local models, anything):

```python
aiobserve.log(
    provider="openai", model="gpt-4o",
    input_tokens=1500, output_tokens=300,
    feature="summarizer", user="alice",   # extra kwargs are stored as metadata
)
```

Any extra keyword arguments (`feature`, `user`, `request_id`, …) are stored as
metadata and can be grouped on later.

## Inspect it

```bash
aiobserve stats                       # totals for all time
aiobserve stats --since 7d            # last 7 days (24h, 30m, 2w, ISO date, all)
aiobserve stats --group-by model      # break down by model
aiobserve stats --group-by feature    # ...or by any metadata key
aiobserve list --limit 20             # recent calls
aiobserve export --format csv --out usage.csv
aiobserve path                        # where the database lives
aiobserve clear                       # wipe it (asks first)
aiobserve dashboard                   # open the local web dashboard
```

You can also read it from Python:

```python
aiobserve.summary(since="30d", group_by="provider")
aiobserve.records(provider="openai", limit=50)
```

## Dashboard

```bash
pip install "aiobserve[dashboard]"
aiobserve dashboard
```

Opens a local Streamlit page with cost-over-time, per-model and per-provider
breakdowns, filters, and a recent-calls table. Nothing leaves your machine.

## Configuration

| What | How |
| --- | --- |
| Where data is stored | `AIOBSERVE_DB` env var, or `aiobserve.configure(db_path=...)`. Default: `~/.aiobserve/usage.db` |
| Turn tracking off | `AIOBSERVE_DISABLED=1`, or `aiobserve.configure(enabled=False)` |
| Custom prices | Edit [`pricing.py`](src/aiobserve/pricing.py), or `aiobserve.configure(pricing={"model": (in_per_1M, out_per_1M)})` |

```python
import aiobserve
aiobserve.configure(db_path="./project_usage.db", pricing={"my-local-model": (0.0, 0.0)})
```

## A note on pricing

Costs are estimated from the table in [`pricing.py`](src/aiobserve/pricing.py)
(USD per 1M tokens). **Prices change often — treat the table as a starting
point and update it to match what you actually pay.** Unknown models are still
recorded; they just show a `$0` cost until you add them.

## How it works

```
your code ──► track()/log()/measure()/observe()
                     │
            extract tokens (providers/)  ──► estimate cost (pricing.py)
                     │
                 SQLite (storage.py)  ──►  CLI (cli.py) / dashboard.py
```

Everything is small and readable on purpose. Start here:

- [`src/aiobserve/__init__.py`](src/aiobserve/__init__.py) — the public API
- [`src/aiobserve/core.py`](src/aiobserve/core.py) — the `Tracker`
- [`src/aiobserve/providers/`](src/aiobserve/providers/) — per-SDK token extraction
- [`src/aiobserve/storage.py`](src/aiobserve/storage.py) — SQLite + queries
- [`examples/`](examples/) — runnable examples for each provider

## Development

```bash
pip install -e ".[dev,dashboard]"
pytest -q
```

## License

MIT — see [LICENSE](LICENSE). Built as a template; fork it, rename it, ship it.
