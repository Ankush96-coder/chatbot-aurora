import anthropic
import pytest

from aurora.llm import FORBIDDEN_PARAMS, build_params, classify_error
from tests.conftest import connection_error, make_settings, status_error

MSGS = [{"role": "user", "content": "hi"}]


def test_default_params_follow_fable_rules(tmp_path):
    s = make_settings(tmp_path)
    p = build_params(s, system="SYS", messages=MSGS, max_tokens=32000, effort="medium")
    assert p["model"] == "claude-fable-5-1"
    assert not FORBIDDEN_PARAMS & p.keys()  # no thinking / temperature / top_p / top_k
    assert p["output_config"] == {"effort": "medium"}
    assert p["system"] == [{"type": "text", "text": "SYS", "cache_control": {"type": "ephemeral"}}]
    assert p["cache_control"] == {"type": "ephemeral"}  # automatic caching of the history prefix
    assert p["betas"] == ["server-side-fallback-2026-07-01"]
    assert p["fallbacks"] == "default"
    assert "tools" not in p and "tool_choice" not in p


def test_model_is_configurable(tmp_path):
    s = make_settings(tmp_path, model="claude-fable-5-1-custom", effort="high")
    p = build_params(s, system="S", messages=MSGS, max_tokens=2000, effort=s.effort)
    assert p["model"] == "claude-fable-5-1-custom"
    assert p["output_config"]["effort"] == "high"


def test_fallbacks_and_caching_can_be_disabled(tmp_path):
    s = make_settings(tmp_path, enable_fallbacks=False, enable_prompt_caching=False)
    p = build_params(s, system="S", messages=MSGS, max_tokens=2000, effort="low")
    assert "betas" not in p and "fallbacks" not in p and "cache_control" not in p
    assert "cache_control" not in p["system"][0]


def test_forced_tool_choice_rejected(tmp_path):
    s = make_settings(tmp_path)
    tools = [{"name": "t", "description": "d", "input_schema": {"type": "object"}}]
    with pytest.raises(ValueError):
        build_params(s, system="S", messages=MSGS, max_tokens=2000, effort="low", tools=tools, tool_choice={"type": "any"})
    with pytest.raises(ValueError):
        build_params(s, system="S", messages=MSGS, max_tokens=2000, effort="low", tools=tools, tool_choice={"type": "tool", "name": "t"})
    p = build_params(s, system="S", messages=MSGS, max_tokens=2000, effort="low", tools=tools, tool_choice={"type": "none"})
    assert p["tool_choice"] == {"type": "none"}


def test_assistant_prefill_rejected(tmp_path):
    s = make_settings(tmp_path)
    with pytest.raises(ValueError):
        build_params(s, system="S", messages=MSGS + [{"role": "assistant", "content": "Sure"}], max_tokens=2000, effort="low")


def test_structured_output_format(tmp_path):
    s = make_settings(tmp_path)
    fmt = {"type": "json_schema", "schema": {"type": "object"}}
    p = build_params(s, system="S", messages=MSGS, max_tokens=2000, effort="low", output_format=fmt)
    assert p["output_config"] == {"effort": "low", "format": fmt}


@pytest.mark.parametrize(
    "exc,code,retryable",
    [
        (status_error(anthropic.RateLimitError, 429), "upstream_rate_limited", True),
        (status_error(anthropic.AuthenticationError, 401), "upstream_auth", False),
        (status_error(anthropic.BadRequestError, 400), "upstream_bad_request", False),
        (status_error(anthropic.InternalServerError, 500), "upstream_unavailable", True),
        (connection_error(), "upstream_unavailable", True),
        (RuntimeError("x"), "internal_error", False),
    ],
)
def test_error_classification(exc, code, retryable):
    c, msg, r = classify_error(exc)
    assert c == code and r is retryable and msg
