"""Track a Google Gemini call with aiobserve.

    pip install aiobserve google-genai
    export GOOGLE_API_KEY=...
    python examples/gemini_example.py
"""

from google import genai

import aiobserve

client = genai.Client()

with aiobserve.measure(provider="google", model="gemini-2.5-flash", feature="demo") as m:
    m.response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents="Summarize the water cycle in one sentence.",
    )

print(m.response.text)
print(f"recorded: {m.record.total_tokens} tokens, ${m.record.cost_usd:.6f}")
