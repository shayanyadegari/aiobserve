from types import SimpleNamespace

from aiobserve.providers import detect_provider, extract_usage


def test_openai_chat_completions_shape():
    resp = SimpleNamespace(
        model="gpt-4o",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40, total_tokens=140),
    )
    usage = extract_usage(resp, provider="openai")
    assert usage == {
        "provider": "openai",
        "model": "gpt-4o",
        "input_tokens": 100,
        "output_tokens": 40,
        "total_tokens": 140,
    }


def test_openai_responses_api_shape():
    resp = SimpleNamespace(
        model="gpt-4.1",
        usage=SimpleNamespace(input_tokens=200, output_tokens=50, total_tokens=250),
    )
    usage = extract_usage(resp, provider="openai")
    assert usage["input_tokens"] == 200
    assert usage["output_tokens"] == 50
    assert usage["total_tokens"] == 250


def test_anthropic_shape_with_cache_tokens():
    resp = SimpleNamespace(
        model="claude-sonnet-4",
        usage=SimpleNamespace(
            input_tokens=300,
            output_tokens=80,
            cache_read_input_tokens=128,
            cache_creation_input_tokens=0,
        ),
    )
    usage = extract_usage(resp, provider="anthropic")
    assert usage["input_tokens"] == 300
    assert usage["output_tokens"] == 80
    assert usage["total_tokens"] == 380
    assert usage["cache_read_input_tokens"] == 128
    assert "cache_creation_input_tokens" not in usage  # zero values omitted


def test_google_gemini_shape():
    resp = SimpleNamespace(
        model_version="gemini-2.5-flash",
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=30,
            total_token_count=150,
        ),
    )
    usage = extract_usage(resp, provider="google")
    assert usage["model"] == "gemini-2.5-flash"
    assert usage["input_tokens"] == 120
    assert usage["output_tokens"] == 30
    assert usage["total_tokens"] == 150


def test_google_includes_thinking_tokens_in_output():
    resp = SimpleNamespace(
        model_version="gemini-2.5-pro",
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=40,
            thoughts_token_count=25,
            total_token_count=165,
        ),
    )
    usage = extract_usage(resp, provider="google")
    assert usage["input_tokens"] == 100
    assert usage["output_tokens"] == 65  # 40 candidates + 25 thinking tokens
    assert usage["total_tokens"] == 165


def test_dict_response_works():
    resp = {"model": "gpt-4o", "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
    usage = extract_usage(resp, provider="openai")
    assert usage["input_tokens"] == 10
    assert usage["output_tokens"] == 5
    assert usage["total_tokens"] == 15  # computed when not provided


def test_total_tokens_computed_when_missing():
    resp = SimpleNamespace(model="x", usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3))
    usage = extract_usage(resp, provider="openai")
    assert usage["total_tokens"] == 10


def test_none_response_returns_empty():
    assert extract_usage(None) == {}


def test_generic_fallback_unknown_provider():
    resp = SimpleNamespace(model="mystery", usage=SimpleNamespace(input_tokens=5, output_tokens=2))
    usage = extract_usage(resp, provider="someprovider")
    assert usage["input_tokens"] == 5
    assert usage["output_tokens"] == 2


def test_detect_provider_by_module():
    class FakeOpenAIResp:
        pass

    FakeOpenAIResp.__module__ = "openai.types.chat.chat_completion"
    assert detect_provider(FakeOpenAIResp()) == "openai"
