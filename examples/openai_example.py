"""Track an OpenAI call with aiobserve.

    pip install aiobserve openai
    export OPENAI_API_KEY=...
    python examples/openai_example.py

Then inspect it: `aiobserve stats` or `aiobserve dashboard`.
"""

from openai import OpenAI

import aiobserve

client = OpenAI()

# Option A — track the response directly (tokens & cost read automatically):
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Say hi in five words."}],
)
record = aiobserve.track(resp, provider="openai", feature="demo")
print(resp.choices[0].message.content)
print(f"recorded: {record.total_tokens} tokens, ${record.cost_usd:.6f}")


# Option B — measure latency too:
with aiobserve.measure(provider="openai", model="gpt-4o-mini", feature="demo") as m:
    m.response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Name one color."}],
    )
print(f"latency: {m.record.latency_ms:.0f} ms")
