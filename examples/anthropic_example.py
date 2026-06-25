"""Track an Anthropic (Claude) call with aiobserve.

    pip install aiobserve anthropic
    export ANTHROPIC_API_KEY=...
    python examples/anthropic_example.py
"""

import anthropic

import aiobserve

client = anthropic.Anthropic()

# Decorate the function that makes the call — latency and usage are recorded,
# and the original response is returned unchanged.
@aiobserve.observe(provider="anthropic", model="claude-3-5-haiku-latest", feature="demo")
def ask(question: str):
    return client.messages.create(
        model="claude-3-5-haiku-latest",
        max_tokens=128,
        messages=[{"role": "user", "content": question}],
    )


resp = ask("Give me a one-line productivity tip.")
print(resp.content[0].text)
print("Tracked! Run `aiobserve stats --group-by model` to see it.")
