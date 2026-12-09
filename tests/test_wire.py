"""Wire-level tests: the *real* ``anthropic.AsyncAnthropic`` client talks to an
in-process HTTP transport that replays SSE streams in the Messages API shape.
This checks the exact JSON body and beta header the SDK puts on the wire, and
that the engine parses genuine SDK stream events (text, tool_use, refusal)
end to end - no network, no API key."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2

from aurora.db import Store
from aurora.engine import ChatEngine
from aurora.llm import FORBIDDEN_PARAMS
from aurora.metrics import Metrics
from aurora.tools import KnowledgeBase, ToolRegistry

from .conftest import collect

SYSTEM = "You are Aurora, a helpful assistant."


def _sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def message_stream(blocks: list[dict[str, Any]], stop_reason: str, stop_details: Any = None) -> bytes:
    ev: list[dict[str, Any]] = [{
        "type": "message_start",
        "message": {"id": "msg_wire", "type": "message", "role": "assistant", "model": "claude-fable-5-1",
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": 50, "output_tokens": 1}},
    }]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            ev.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            half = len(b["text"]) // 2
            for part in (b["text"][:half], b["text"][half:]):
                ev.append({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": part}})
        elif b["type"] == "thinking":
            ev.append({"type": "content_block_start", "index": i,
                       "content_block": {"type": "thinking", "thinking": "", "signature": ""}})
            ev.append({"type": "content_block_delta", "index": i,
                       "delta": {"type": "signature_delta", "signature": b["signature"]}})
        elif b["type"] == "tool_use":
            ev.append({"type": "content_block_start", "index": i,
                       "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
            ev.append({"type": "content_block_delta", "index": i,
                       "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}})
        ev.append({"type": "content_block_stop", "index": i})
    ev.append({"type": "message_delta",
               "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details},
               "usage": {"output_tokens": 30}})
    ev.append({"type": "message_stop"})
    return _sse(ev)


def title_json(title: str = "Refund policy question") -> bytes:
    return json.dumps({
        "id": "msg_t", "type": "message", "role": "assistant", "model": "claude-fable-5-1",
        "content": [{"type": "text", "text": json.dumps({"title": title})}],
        "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 20, "output_tokens": 8},
    }).encode()


class Recorder:
    """httpx transport handler: records each request and replays the next canned response."""

    def __init__(self, responses: list[bytes]):
        self.responses = list(responses)
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append((dict(request.headers), json.loads(request.content)))
        body = self.responses.pop(0)
        ctype = "application/json" if body.startswith(b"{") else "text/event-stream"
        return httpx2.Response(200, content=body, headers={"content-type": ctype})


def make_engine(settings, recorder: Recorder) -> tuple[ChatEngine, Store]:
    client = anthropic.AsyncAnthropic(
        api_key="sk-ant-test", max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )
    store = Store(settings.database_path)
    tools = ToolRegistry(KnowledgeBase.from_file(settings.knowledge_base_path))
    return ChatEngine(settings, store, client, tools, Metrics()), store


async def run_turns(settings, rec: Recorder, owner: str, texts: list[str]):
    engine, store = make_engine(settings, rec)
    try:
        conv = store.create_conversation(owner, SYSTEM, "v1")
        results = [await collect(engine.stream_reply(conv, t)) for t in texts]
        rows = store.messages(conv.id)
    finally:
        await engine.client.close()
        store.close()
    return results, rows


async def test_real_sdk_tool_loop_on_the_wire(settings):
    rec = Recorder([
        message_stream([{"type": "thinking", "signature": "sig1"},
                        {"type": "tool_use", "id": "toolu_1", "name": "search_knowledge_base",
                         "input": {"query": "refund policy", "max_results": 2}}], "tool_use"),
        message_stream([{"type": "thinking", "signature": "sig2"},
                        {"type": "text", "text": "Refunds are available within 30 days."}], "end_turn"),
        title_json(),
    ])
    [events], _ = await run_turns(settings, rec, "owner-wire-01", ["What is the refund policy?"])

    names = [e[0] for e in events]
    assert names[-2:] == ["done", "title"], names
    assert "".join(d["text"] for n, d in events if n == "delta") == "Refunds are available within 30 days."
    assert events[-1][1]["title"] == "Refund policy question"
    assert len(rec.requests) == 3

    headers, body = rec.requests[0]
    assert body["model"] == "claude-fable-5-1"
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in headers.get("anthropic-beta", "")
    assert body["output_config"] == {"effort": "medium"}
    assert body["stream"] is True
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert not FORBIDDEN_PARAMS & body.keys()
    assert "tool_choice" not in body
    assert body["tools"] and all(t["strict"] is True for t in body["tools"])

    # Round 2 replays the assistant turn verbatim (thinking + tool_use), then the tool_result.
    _, body2 = rec.requests[1]
    msgs = body2["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig1"}
    assert msgs[1]["content"][1]["type"] == "tool_use"
    assert msgs[2]["content"][0]["type"] == "tool_result"
    assert msgs[2]["content"][0]["tool_use_id"] == "toolu_1"
    # The round-1 messages are an exact prefix of round 2 (append-only => cache + thinking safe).
    assert msgs[: len(body["messages"])] == body["messages"]

    # Title call: structured output, low effort, non-streaming.
    _, tbody = rec.requests[2]
    assert tbody["output_config"]["format"]["type"] == "json_schema"
    assert tbody["output_config"]["effort"] == "low"
    assert not tbody.get("stream")


async def test_real_sdk_refusal_mid_stream(settings):
    rec = Recorder([
        message_stream([{"type": "text", "text": "Partial answer that"}], "refusal",
                       {"type": "refusal", "category": "cyber"}),
    ])
    [events], rows = await run_turns(settings, rec, "owner-wire-02", ["something"])
    assert events[-1][0] == "refusal"
    assert events[-1][1]["category"] == "cyber"
    # Refused partial output is never persisted as an assistant turn.
    assert not [r for r in rows if r.role == "assistant" and r.kind == "chat"]


async def test_failed_turn_is_not_replayed(settings):
    """A refused turn's user message is not sent again, so it cannot poison later turns."""
    rec = Recorder([
        message_stream([], "refusal", None),
        message_stream([{"type": "text", "text": "Hello again!"}], "end_turn"),
        title_json("Greeting"),
    ])
    (_, second), _ = await run_turns(settings, rec, "owner-wire-03", ["refused question", "hi"])
    assert second[-2][0] == "done"
    _, body = rec.requests[1]
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]


async def test_second_turn_prefix_is_byte_stable(settings):
    rec = Recorder([
        message_stream([{"type": "thinking", "signature": "s1"}, {"type": "text", "text": "First answer."}], "end_turn"),
        title_json("First"),
        message_stream([{"type": "thinking", "signature": "s2"}, {"type": "text", "text": "Second answer."}], "end_turn"),
    ])
    await run_turns(settings, rec, "owner-wire-05", ["one", "two"])
    _, b1 = rec.requests[0]
    _, b3 = rec.requests[2]
    assert b3["messages"][0] == b1["messages"][0]
    assert b3["messages"][1] == {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "", "signature": "s1"}, {"type": "text", "text": "First answer."}]}
    assert b3["system"] == b1["system"]


async def test_fallbacks_and_caching_toggle_off_on_the_wire(settings):
    s = settings.model_copy(update={"enable_fallbacks": False, "enable_prompt_caching": False})
    rec = Recorder([message_stream([{"type": "text", "text": "ok"}], "end_turn"), title_json("Ok")])
    await run_turns(s, rec, "owner-wire-04", ["hi"])
    headers, body = rec.requests[0]
    assert "fallbacks" not in body
    assert "server-side-fallback" not in headers.get("anthropic-beta", "")
    assert "cache_control" not in body and "cache_control" not in body["system"][0]
