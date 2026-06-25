from aiobserve.pricing import estimate_cost


def test_exact_match_input_and_output():
    # gpt-4o = $2.50 / $10.00 per 1M tokens
    assert estimate_cost("gpt-4o", 1_000_000, 0) == 2.50
    assert estimate_cost("gpt-4o", 0, 1_000_000) == 10.00
    assert estimate_cost("gpt-4o", 1_000_000, 1_000_000) == 12.50


def test_prefix_match_for_dated_model_ids():
    # Dated/suffixed ids should resolve to their base model's rate.
    assert estimate_cost("gpt-4o-2024-08-06", 1_000_000, 0) == 2.50
    assert estimate_cost("claude-3-5-sonnet-20241022", 1_000_000, 0) == 3.00


def test_longest_prefix_wins():
    # "gpt-4o-mini" must not be mistaken for "gpt-4o".
    assert estimate_cost("gpt-4o-mini", 1_000_000, 0) == 0.15


def test_provider_prefixed_ids_match_after_slash():
    # google-genai returns "models/gemini-1.5-flash"; some routers use "openai/...".
    assert estimate_cost("models/gemini-1.5-flash", 1_000_000, 0) == 0.075
    assert estimate_cost("openai/gpt-4o", 1_000_000, 0) == 2.50


def test_short_keys_do_not_false_match():
    # o1/o3 are 2-char keys; unrelated ids must NOT pick them up via substring.
    assert estimate_cost("azure-o1-deployment", 1_000_000, 0) == 0.0
    assert estimate_cost("router-o3-fast", 1_000_000, 0) == 0.0
    assert estimate_cost("my-gpt-4o-clone", 1_000_000, 0) == 0.0


def test_o_series_prefix_still_matches():
    assert estimate_cost("o1", 1_000_000, 0) == 15.00
    assert estimate_cost("o3-mini-2025-01-31", 1_000_000, 0) == 1.10


def test_gemini_flash_8b_has_its_own_rate():
    assert estimate_cost("gemini-1.5-flash-8b", 1_000_000, 0) == 0.0375


def test_unknown_model_returns_zero():
    assert estimate_cost("totally-made-up-model", 1000, 1000) == 0.0


def test_missing_model_returns_zero():
    assert estimate_cost(None, 1000, 1000) == 0.0


def test_custom_pricing_override():
    custom = {"my-model": (1.0, 2.0)}
    assert estimate_cost("my-model", 1_000_000, 1_000_000, pricing=custom) == 3.0
    # Built-in models are not visible when a custom table is supplied.
    assert estimate_cost("gpt-4o", 1_000_000, 0, pricing=custom) == 0.0
