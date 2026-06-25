"""Log usage manually — works with ANY provider or local model.

No SDK required. Just hand aiobserve the numbers you already have.

    python examples/manual_logging.py
"""

import aiobserve

# A plain manual log:
aiobserve.log(
    provider="openai",
    model="gpt-4o",
    input_tokens=1500,
    output_tokens=300,
    feature="summarizer",   # any extra kwargs are stored as metadata
    user="alice",
)

# A local / self-hosted model with a price you set yourself:
aiobserve.log(
    provider="ollama",
    model="llama3.1",
    input_tokens=800,
    output_tokens=200,
    cost_usd=0.0,           # free to run locally
    feature="chat",
)

print("Logged two calls. Try:")
print("  aiobserve stats --group-by feature")
print("  aiobserve list")
