"""OpenAI-compatible backend tests, fully offline (fake streaming client)."""

import json
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletionChunk

from aurora.api.app import create_app
from aurora.config import Settings
from aurora.db import Store
from aurora.engine import ChatEngine
from aurora.llm import make_client
from aurora.metrics import Metrics
from aurora.openai_llm import trim_history
from aurora.tools import KnowledgeBase, ToolRegistry
from tests.conftest import H, collect, make_settings, parse_sse

USER = "owner-openai-01"


def chunk(delta: dict | None = None, finish: str | None = None, usage: dict | None = None, choices: bool = True):
    body: dict[str, Any] = {
        "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "fake-model",
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else [],
    }
    if usage:
        body["usage"] = usage
    return ChatCompletionChunk.model_validate(body)


def text_chunks(*parts: str, finish: str = "stop", usage: bool = True):
    out = [chunk({"role": "assistant", "content": ""})]
    out += [chunk({"content": p}) for p in parts]
    out.append(chunk(finish=finish))
    if usage:
        out.append(chunk(choices=False, usage={"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}))
    return out


def tool_chunks(name: str, args: dict, call_id: str = "call_1"):
    a = json.dumps(args)
    return [
        chunk({"role": "assistant", "tool_calls": [
            {"index": 0, "id": call_id, "type": "function", "function": {"name": name, "arguments": ""}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": a[:8]}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": a[8:]}}]}),
        chunk(finish="tool_calls"),
    ]


class _Stream:
    def __init__(self, chunks):
        self.chunks = chunks

    def __aiter__(self):
        return self._it()

    async def _it(self):
        for c in self.chunks:
            yield c


class FakeOpenAI:
    """Replays scripted responses: a list of chunks, an Exception, or a title string."""

    def __init__(self, script: list[Any] | None = None, title: str = "Refund question"):
        self.script = list(script or [])
        self.title = title
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **params):
        self.calls.append(params)
        if not params.get("stream"):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.title))])
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return _Stream(item)

    @property
    def stream_calls(self):
        return [c for c in self.calls if c.get("stream")]


def oa_settings(tmp_path, **kw):
    kw.setdefault("llm_backend", "openai")
    kw.setdefault("openai_api_key", "sk-test")
    return make_settings(tmp_path, **kw)


@pytest.fixture
def oa_engine(tmp_path, persona):
    created = []

    def _make(client, **kw):
        s = oa_settings(tmp_path, **kw)
        st = Store(s.database_path)
        created.append(st)
        eng = ChatEngine(s, st, client, ToolRegistry(KnowledgeBase.from_file(s.knowledge_base_path)), Metrics())
        conv = st.create_conversation(USER, persona.build_system_prompt(True), persona.version)
        return eng, st, conv

    yield _make
    for st in created:
        st.close()


def names(events):
    return [e[0] for e in events]


def api_error(cls, status):
    req = httpx2.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return cls("boom", response=httpx2.Response(status, request=req), body=None)


# ---------------------------------------------------------------- streaming
async def test_plain_stream(oa_engine):
    client = FakeOpenAI([text_chunks("Hello ", "**there**!")])
    eng, st, conv = oa_engine(client)
    events = await collect(eng.stream_reply(conv, "Hi"))
    assert names(events) == ["meta", "delta", "delta", "done", "title"]
    assert "".join(d["text"] for n, d in events if n == "delta") == "Hello **there**!"
    done = dict(events)["done"]
    assert done["stop_reason"] == "end_turn" and done["usage"] == {"input_tokens": 11, "output_tokens": 5}
    assert dict(events)["title"]["title"] == "Refund question"
    rows = st.messages(conv.id)
    assert [(r.role, r.kind) for r in rows] == [("user", "chat"), ("assistant", "chat")]
    assert rows[1].content == [{"type": "text", "text": "Hello **there**!"}]
    p = client.stream_calls[0]
    assert p["model"] == "gpt-4o-mini" and p["stream"] is True
    assert p["stream_options"] == {"include_usage": True}
    assert p["messages"][0]["role"] == "system" and p["messages"][1] == {"role": "user", "content": "Hi"}
    for forbidden in ("cache_control", "output_config", "thinking", "betas", "temperature"):
        assert forbidden not in p
    assert all(t["type"] == "function" and "parameters" in t["function"] for t in p["tools"])


async def test_usage_absent_is_tolerated(oa_engine):
    eng, st, conv = oa_engine(FakeOpenAI([text_chunks("ok", usage=False)]))
    events = await collect(eng.stream_reply(conv, "Hi"))
    assert dict(events)["done"]["usage"] == {}


async def test_tool_call_loop(oa_engine):
    client = FakeOpenAI([
        tool_chunks("get_current_time", {"timezone": "Asia/Tokyo"}),
        text_chunks("It is evening in Tokyo."),
    ])
    eng, st, conv = oa_engine(client)
    events = await collect(eng.stream_reply(conv, "time in Tokyo?"))
    tool_events = [d for n, d in events if n == "tool"]
    assert [t["status"] for t in tool_events] == ["requested", "running", "done"]
    assert names(events)[-2:] == ["done", "title"]
    second = client.stream_calls[1]["messages"]
    assistant = [m for m in second if m["role"] == "assistant"][0]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"timezone": "Asia/Tokyo"}
    tool_msg = [m for m in second if m["role"] == "tool"][0]
    assert tool_msg["tool_call_id"] == "call_1" and "Asia/Tokyo" in tool_msg["content"]
    rows = st.messages(conv.id)
    assert [r.role for r in rows] == ["user", "assistant", "user", "assistant"]
    # next turn replays the persisted tool exchange to the provider
    client.script.append(text_chunks("Anytime"))
    await collect(eng.stream_reply(st.get_conversation(conv.id, USER), "thanks"))
    roles = [m["role"] for m in client.stream_calls[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]


async def test_tool_loop_guard(oa_engine):
    turns = [tool_chunks("get_current_time", {"timezone": "UTC"}, f"c{i}") for i in range(2)] + [text_chunks("Final.")]
    client = FakeOpenAI(turns)
    eng, st, conv = oa_engine(client, max_tool_rounds=2)
    events = await collect(eng.stream_reply(conv, "loop"))
    assert "done" in names(events)
    assert "tool_choice" not in client.stream_calls[0]
    assert client.stream_calls[2]["tool_choice"] == "none"


async def test_tool_loop_exhausted(oa_engine):
    turns = [tool_chunks("get_current_time", {"timezone": "UTC"}, f"c{i}") for i in range(3)]
    eng, st, conv = oa_engine(FakeOpenAI(turns), max_tool_rounds=2)
    events = await collect(eng.stream_reply(conv, "loop"))
    assert events[-1][0] == "error" and events[-1][1]["code"] == "tool_loop_exhausted"


async def test_parallel_tool_calls_by_index(oa_engine):
    parts = [
        chunk({"tool_calls": [{"index": 0, "id": "a", "type": "function", "function": {"name": "get_current_time", "arguments": '{"timezone":'}},
                              {"index": 1, "id": "b", "type": "function", "function": {"name": "get_current_time", "arguments": '{"timezone":'}}]}),
        chunk({"tool_calls": [{"index": 1, "function": {"arguments": ' "Asia/Tokyo"}'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "UTC"}'}}]}),
        chunk(finish="tool_calls"),
    ]
    client = FakeOpenAI([parts, text_chunks("done")])
    eng, st, conv = oa_engine(client)
    await collect(eng.stream_reply(conv, "two times"))
    msgs = client.stream_calls[1]["messages"]
    calls = [m for m in msgs if m["role"] == "assistant"][0]["tool_calls"]
    assert [json.loads(c["function"]["arguments"])["timezone"] for c in calls] == ["UTC", "Asia/Tokyo"]
    assert [m["tool_call_id"] for m in msgs if m["role"] == "tool"] == ["a", "b"]


# ---------------------------------------------------------------- finish reasons / errors
async def test_content_filter_is_refusal(oa_engine):
    eng, st, conv = oa_engine(FakeOpenAI([text_chunks("par", finish="content_filter")]))
    events = await collect(eng.stream_reply(conv, "bad"))
    assert names(events)[-1] == "refusal"
    assert [(r.role, r.kind) for r in st.messages(conv.id)] == [("user", "chat"), ("assistant", "notice")]


async def test_length_gives_notice_and_keeps_text(oa_engine):
    eng, st, conv = oa_engine(FakeOpenAI([text_chunks("A long answ", finish="length")]))
    events = await collect(eng.stream_reply(conv, "long"))
    assert names(events)[:4] == ["meta", "delta", "notice", "done"]
    assert dict(events)["notice"]["code"] == "max_tokens"
    assert dict(events)["done"]["stop_reason"] == "max_tokens"


@pytest.mark.parametrize(
    "exc,code,retryable",
    [
        (lambda: api_error(openai.RateLimitError, 429), "upstream_rate_limited", True),
        (lambda: api_error(openai.InternalServerError, 503), "upstream_unavailable", True),
        (lambda: api_error(openai.AuthenticationError, 401), "upstream_auth", False),
        (lambda: openai.APIConnectionError(request=httpx2.Request("POST", "https://x/v1")), "upstream_unavailable", True),
    ],
)
async def test_errors_are_classified(oa_engine, exc, code, retryable):
    eng, st, conv = oa_engine(FakeOpenAI([exc()]))
    events = await collect(eng.stream_reply(conv, "hi"))
    err = dict(events)["error"]
    assert err["code"] == code and err["retryable"] is retryable
    assert "groq.com" not in err["message"]
    assert [(r.role, r.kind) for r in st.messages(conv.id)] == [("user", "chat"), ("assistant", "notice")]


async def test_stream_options_rejected_is_retried_without(oa_engine):
    # A generic 400 surfaces as an error event...
    eng, st, conv = oa_engine(FakeOpenAI([api_error(openai.BadRequestError, 400)]))
    events = await collect(eng.stream_reply(conv, "hi"))
    assert dict(events)["error"]["code"] == "upstream_bad_request"

    # ...but a 400 about stream_options retries once without usage.
    bad = openai.BadRequestError("Unknown parameter: stream_options", response=httpx2.Response(
        400, request=httpx2.Request("POST", "https://x/v1")), body=None)
    client2 = FakeOpenAI([bad, text_chunks("ok", usage=False)])
    eng2, st2, conv2 = oa_engine(client2)
    events = await collect(eng2.stream_reply(conv2, "hi"))
    assert "done" in names(events)
    assert "stream_options" in client2.stream_calls[0] and "stream_options" not in client2.stream_calls[1]


# ---------------------------------------------------------------- history trimming
def test_trim_history_keeps_turn_boundaries_and_last_turn():
    big = "x" * 4000
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": big}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "n", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": big}]},
        {"role": "assistant", "content": [{"type": "text", "text": big}]},
        {"role": "user", "content": [{"type": "text", "text": "latest"}]},
    ]
    out = trim_history(msgs, 500)
    assert out == msgs[4:]
    assert trim_history(msgs, 100_000) == msgs
    out = trim_history(msgs + [{"role": "assistant", "content": [{"type": "text", "text": "a"}]}], 100)
    assert out[0]["content"][0]["text"] == "latest"


async def test_old_turns_trimmed_by_budget(oa_engine):
    client = FakeOpenAI([text_chunks("a1"), text_chunks("a2")])
    eng, st, conv = oa_engine(client, openai_history_token_budget=1000)
    await collect(eng.stream_reply(conv, "first " + "y" * 6000))
    await collect(eng.stream_reply(st.get_conversation(conv.id, USER), "second"))
    msgs = client.stream_calls[1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[1]["content"] == "second"


# ---------------------------------------------------------------- provider selection / config
def test_provider_selection(tmp_path, monkeypatch):
    for k in ("OPENAI_API_KEY", "AURORA_OPENAI_API_KEY", "OPENAI_BASE_URL", "AURORA_LLM_BACKEND", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = Settings(_env_file=None)
    assert s.llm_backend == "openai" and s.openai_base_url == "https://api.openai.com/v1"
    assert s.openai_model == "gpt-4o-mini" and s.model == "gpt-4o-mini" and not s.llm_configured

    monkeypatch.setenv("OPENAI_API_KEY", "gsk_plain")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("AURORA_OPENAI_MODEL", "llama-3.3-70b-versatile")
    s = Settings(_env_file=None)
    assert s.llm_configured and s.openai_api_key.get_secret_value() == "gsk_plain"
    assert s.model == "llama-3.3-70b-versatile"
    c = make_client(s)
    assert isinstance(c, openai.AsyncOpenAI) and str(c.base_url).startswith("https://api.groq.com/openai/v1")

    monkeypatch.setenv("AURORA_OPENAI_API_KEY", "gsk_prefixed")
    assert Settings(_env_file=None).openai_api_key.get_secret_value() == "gsk_prefixed"

    monkeypatch.setenv("AURORA_LLM_BACKEND", "anthropic")
    s = Settings(_env_file=None)
    assert s.model == "claude-fable-5-1" and not s.llm_configured
    monkeypatch.setenv("AURORA_LLM_BACKEND", "demo")
    assert Settings(_env_file=None).llm_configured


async def test_missing_key_gives_llm_not_configured(oa_engine, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client = FakeOpenAI([])
    eng, st, conv = oa_engine(client, openai_api_key=None)
    events = await collect(eng.stream_reply(conv, "hi"))
    err = dict(events)["error"]
    assert err["code"] == "llm_not_configured" and err["retryable"] is False
    assert "OPENAI_API_KEY" in err["message"] and client.calls == []


def test_health_is_truthful(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AURORA_OPENAI_API_KEY", raising=False)
    with TestClient(create_app(oa_settings(tmp_path, openai_api_key=None), client=FakeOpenAI())) as c:
        body = c.get("/health").json()
        assert body["backend"] == "openai" and body["llm_configured"] is False and body["model"] == "gpt-4o-mini"
    (tmp_path / "b").mkdir()
    with TestClient(create_app(oa_settings(tmp_path / "b"), client=FakeOpenAI())) as c:
        assert c.get("/health").json()["llm_configured"] is True


def test_sse_over_http_has_same_event_names(tmp_path):
    client = FakeOpenAI([text_chunks("Hi ", "there")])
    with TestClient(create_app(oa_settings(tmp_path), client=client)) as c:
        cid = c.post("/api/conversations", headers=H).json()["id"]
        r = c.post(f"/api/conversations/{cid}/messages", headers=H, json={"content": "hello"})
        events = parse_sse(r.text)
    assert [n for n, _ in events] == ["meta", "delta", "delta", "done", "title"]
