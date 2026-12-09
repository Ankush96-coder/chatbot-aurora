"""Engine tests: streaming, the tool loop, stop-reason handling, compaction and titles."""

import json

import anthropic

from aurora.context import SUMMARY_PREFIX
from aurora.demo_llm import ScriptedAnthropic, Turn, make_message
from aurora.llm import FORBIDDEN_PARAMS
from tests.conftest import collect, connection_error, status_error

USER = "owner-test-01"


def new_conv(store, persona):
    return store.create_conversation(USER, persona.build_system_prompt(True), persona.version)


def names(events):
    return [e[0] for e in events]


async def test_simple_streamed_reply_is_persisted(engine_factory, persona):
    client = ScriptedAnthropic([Turn.text("Hello **there**!", chunks=["Hello ", "**there**!"])])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "Hi"))
    assert names(events) == ["meta", "delta", "delta", "done", "title"]
    assert "".join(d["text"] for n, d in events if n == "delta") == "Hello **there**!"
    rows = store.messages(conv.id)
    assert [(r.role, r.kind) for r in rows] == [("user", "chat"), ("assistant", "chat")]
    assert rows[1].content[0]["type"] == "thinking"  # thinking block kept verbatim for replay
    done = dict(events)["done"]
    assert done["message_id"] == rows[1].id and done["stop_reason"] == "end_turn"


async def test_request_shape_for_fable(engine_factory, persona):
    client = ScriptedAnthropic([Turn.text("ok")])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    await collect(engine.stream_reply(conv, "Hi"))
    call = client.stream_calls[0]
    assert call["model"] == "claude-fable-5-1"
    assert not FORBIDDEN_PARAMS & call.keys()
    assert call["output_config"] == {"effort": "medium"}
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["system"][0]["text"] == conv.system_prompt
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert [t["name"] for t in call["tools"]] == ["get_current_time", "search_knowledge_base"]
    assert "tool_choice" not in call  # default auto
    # title call uses structured outputs, not prefill or forced tools
    tcall = client.create_calls[0]
    assert tcall["output_config"]["format"]["type"] == "json_schema"
    assert tcall["output_config"]["effort"] == "low"
    assert not FORBIDDEN_PARAMS & tcall.keys() and "tools" not in tcall


async def test_tool_loop_runs_tools_and_replays_content_unchanged(engine_factory, persona):
    client = ScriptedAnthropic([
        Turn.tool("search_knowledge_base", {"query": "refund annual plan", "max_results": 2}, tool_id="toolu_1"),
        Turn.text("Annual plans are refundable within 14 days."),
    ])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "Can I get a refund?"))
    tool_events = [d for n, d in events if n == "tool"]
    assert [t["status"] for t in tool_events] == ["requested", "running", "done"]

    second = client.stream_calls[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    first_assistant = client.stream_calls[0]  # noqa: F841 - for readability
    assistant_blocks = second[1]["content"]
    assert assistant_blocks[0]["type"] == "thinking" and assistant_blocks[0]["signature"].startswith("sig-")
    assert assistant_blocks[1] == {"type": "tool_use", "id": "toolu_1", "name": "search_knowledge_base",
                                   "input": {"query": "refund annual plan", "max_results": 2}}
    result = second[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "toolu_1" and "is_error" not in result
    assert json.loads(result["content"])["results"][0]["id"] == "refunds"

    rows = store.messages(conv.id)
    assert [(r.role, r.stop_reason) for r in rows] == [
        ("user", None), ("assistant", "tool_use"), ("user", None), ("assistant", "end_turn")]
    assert engine.metrics.snapshot()["tool_calls"] == {"search_knowledge_base": 1}


async def test_next_turn_replays_full_history_byte_stable(engine_factory, persona):
    client = ScriptedAnthropic([
        Turn.tool("get_current_time", {"timezone": "UTC"}, tool_id="toolu_t"),
        Turn.text("It is noon."),
        Turn.text("You're welcome."),
    ])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    await collect(engine.stream_reply(conv, "What time is it?"))
    conv = store.get_conversation(conv.id, USER)
    await collect(engine.stream_reply(conv, "Thanks"))
    turn1_last_request = client.stream_calls[1]["messages"]
    turn2_request = client.stream_calls[2]["messages"]
    # Append-only: everything sent before is a byte-identical prefix of the new request.
    assert json.dumps(turn2_request[: len(turn1_last_request)]) == json.dumps(turn1_last_request)
    assert turn2_request[len(turn1_last_request)]["role"] == "assistant"
    assert turn2_request[-1] == {"role": "user", "content": [{"type": "text", "text": "Thanks"}]}
    assert client.stream_calls[2]["system"] == client.stream_calls[0]["system"]


async def test_tool_error_is_reported_to_model(engine_factory, persona):
    client = ScriptedAnthropic([
        Turn.tool("get_current_time", {"timezone": "Nowhere/Land"}, tool_id="toolu_bad"),
        Turn.text("Sorry, which city?"),
    ])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "time?"))
    assert {"name": "get_current_time", "status": "error"} in [d for n, d in events if n == "tool"]
    result = client.stream_calls[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True


async def test_last_round_forbids_tools(engine_factory, persona):
    turns = [Turn.tool("get_current_time", {"timezone": "UTC"}) for _ in range(2)] + [Turn.text("Final answer.")]
    client = ScriptedAnthropic(turns)
    engine, store = engine_factory(client, max_tool_rounds=2)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "loop"))
    assert "done" in names(events)
    assert "tool_choice" not in client.stream_calls[0]
    assert client.stream_calls[2]["tool_choice"] == {"type": "none"}


async def test_refusal_mid_stream_discards_partial(engine_factory, persona):
    client = ScriptedAnthropic([
        Turn(content=[{"type": "text", "text": "Partial ans"}], stop_reason="refusal",
             stop_details={"type": "refusal", "category": "cyber", "explanation": None}),
    ])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "bad request"))
    assert names(events)[-1] == "refusal"
    assert dict(events)["refusal"]["category"] == "cyber"
    rows = store.messages(conv.id)
    assert [(r.role, r.kind) for r in rows] == [("user", "chat"), ("assistant", "notice")]
    assert engine.metrics.snapshot()["counters"]["refusals_total"] == 1
    # The refused partial is never replayed to the model on the next turn.
    client.turns.append(Turn.text("Happy to help with something else."))
    await collect(engine.stream_reply(store.get_conversation(conv.id, USER), "ok, something else"))
    assert "Partial ans" not in json.dumps(client.stream_calls[-1]["messages"])


async def test_refusal_before_output(engine_factory, persona):
    client = ScriptedAnthropic([Turn(content=[], stop_reason="refusal", stop_details=None)])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "x"))
    assert names(events) == ["meta", "refusal"]
    assert dict(events)["refusal"]["category"] is None


async def test_max_tokens_text_is_kept_with_notice(engine_factory, persona):
    client = ScriptedAnthropic([Turn.text("A long answer that got cut", stop_reason="max_tokens")])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "essay"))
    assert ("notice" in names(events)) and dict(events)["notice"]["code"] == "max_tokens"
    assert dict(events)["done"]["stop_reason"] == "max_tokens"


async def test_max_tokens_inside_tool_call_is_error(engine_factory, persona):
    t = Turn.tool("search_knowledge_base", {"query": "trunc", "max_results": 1})
    t.stop_reason = "max_tokens"
    client = ScriptedAnthropic([t])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "x"))
    assert names(events)[-1] == "error" and dict(events)["error"]["code"] == "max_tokens"
    assert [r.kind for r in store.messages(conv.id)] == ["chat", "notice"]  # no half tool round persisted


async def test_pause_turn_is_resumed(engine_factory, persona):
    client = ScriptedAnthropic([
        Turn(content=[{"type": "text", "text": "Working"}], stop_reason="pause_turn"),
        Turn.text(" done."),
    ])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "x"))
    assert "done" in names(events)
    resumed = client.stream_calls[1]["messages"]
    assert resumed[-1]["role"] == "assistant" and resumed[-1]["content"][0]["text"] == "Working"
    # pause_turn requests are not prefill: we never *author* assistant text; but the
    # resumed history legitimately ends with the paused assistant turn.


async def test_upstream_errors_become_clean_error_events(engine_factory, persona):
    for exc, code in [
        (status_error(anthropic.RateLimitError, 429), "upstream_rate_limited"),
        (status_error(anthropic.InternalServerError, 500), "upstream_unavailable"),
        (connection_error(), "upstream_unavailable"),
        (status_error(anthropic.AuthenticationError, 401), "upstream_auth"),
    ]:
        client = ScriptedAnthropic([Turn(raise_on_enter=exc)])
        engine, store = engine_factory(client)
        conv = new_conv(store, persona)
        events = await collect(engine.stream_reply(conv, "hi"))
        assert names(events) == ["meta", "error"], code
        assert dict(events)["error"]["code"] == code
        assert "api.anthropic.com" not in dict(events)["error"]["message"]


async def test_error_mid_stream_after_partial_output(engine_factory, persona):
    client = ScriptedAnthropic([Turn.text("Half of an answer", raise_after_chunks=connection_error())])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "hi"))
    assert "delta" in names(events) and names(events)[-1] == "error"
    assert [r.kind for r in store.messages(conv.id)] == ["chat", "notice"]


async def test_fallback_block_notice_and_sanitized_persistence(engine_factory, persona):
    content = [
        {"type": "thinking", "thinking": "", "signature": "fable-sig"},
        {"type": "text", "text": "Part one. "},
        {"type": "fallback", "from": {"model": "claude-fable-5-1"}, "to": {"model": "claude-opus-4-8"},
         "trigger": {"type": "refusal", "category": "cyber"}},
        {"type": "text", "text": "Part two."},
    ]
    client = ScriptedAnthropic([Turn(content=content, stop_reason="end_turn")])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "hi"))
    assert any(n == "notice" and d["code"] == "fallback" for n, d in events)
    saved = store.messages(conv.id)[1].content
    assert [b["type"] for b in saved] == ["text", "fallback", "text"]
    assert saved[1]["from"] == {"model": "claude-fable-5-1"}  # serialized with API names


async def test_missing_api_key(engine_factory, persona, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    client = ScriptedAnthropic([])
    engine, store = engine_factory(client, anthropic_api_key=None)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "hi"))
    assert dict(events)["error"]["code"] == "llm_not_configured"
    assert client.stream_calls == []


async def test_compaction_summarizes_and_starts_new_window(engine_factory, persona):
    big = {"input_tokens": 500, "cache_read_input_tokens": 1500, "cache_creation_input_tokens": 0, "output_tokens": 100}
    client = ScriptedAnthropic(
        [Turn.text("First answer.", usage=big), Turn.text("Second answer.")],
        create_responses=[
            make_message([{"type": "text", "text": json.dumps({"title": "Refund help"})}]),
            make_message([{"type": "text", "text": "- Customer wants a refund for an annual plan."}]),
        ],
    )
    engine, store = engine_factory(client, compact_threshold_tokens=1000)
    conv = new_conv(store, persona)
    await collect(engine.stream_reply(conv, "First question"))
    events = await collect(engine.stream_reply(store.get_conversation(conv.id, USER), "Second question"))
    assert events[0] == ("status", {"state": "compacting", "message": "Summarizing earlier conversation..."})
    summary_call = client.create_calls[1]
    assert "Customer: First question" in summary_call["messages"][0]["content"]
    assert not FORBIDDEN_PARAMS & summary_call.keys()
    req = client.stream_calls[1]["messages"]
    assert len(req) == 1 and req[0]["role"] == "user"
    assert req[0]["content"][0]["text"].startswith(SUMMARY_PREFIX)
    assert req[0]["content"][1]["text"] == "Second question"
    assert "First answer." not in json.dumps(req)
    kinds = [r.kind for r in store.messages(conv.id)]
    assert kinds == ["chat", "chat", "summary", "chat", "chat"]


async def test_compaction_falls_back_to_transcript_tail(engine_factory, persona):
    big = {"input_tokens": 5000, "output_tokens": 10}
    client = ScriptedAnthropic(
        [Turn.text("Answer one.", usage=big), Turn.text("Answer two.")],
        create_responses=[make_message([{"type": "text", "text": "{\"title\": \"T\"}"}]), connection_error()],
    )
    engine, store = engine_factory(client, compact_threshold_tokens=1000)
    conv = new_conv(store, persona)
    await collect(engine.stream_reply(conv, "Q1"))
    await collect(engine.stream_reply(store.get_conversation(conv.id, USER), "Q2"))
    summary_row = [r for r in store.messages(conv.id) if r.kind == "summary"][0]
    assert "Answer one." in summary_row.content["text"]


async def test_title_generation_and_fallback(engine_factory, persona):
    client = ScriptedAnthropic(
        [Turn.text("a"), Turn.text("b")],
        create_responses=[make_message([{"type": "text", "text": json.dumps({"title": "\"Billing questions.\""})}])],
    )
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "billing"))
    assert dict(events)["title"]["title"] == "Billing questions"
    # Second turn: title already generated -> no extra title call
    await collect(engine.stream_reply(store.get_conversation(conv.id, USER), "more"))
    assert len(client.create_calls) == 1

    client2 = ScriptedAnthropic([Turn.text("a")], create_responses=[status_error(anthropic.InternalServerError, 500)])
    engine2, store2 = engine_factory(client2)
    conv2 = new_conv(store2, persona)
    events = await collect(engine2.stream_reply(conv2, "How do I reset my password on mobile please"))
    assert dict(events)["title"]["title"] == "How do I reset my password"


async def test_title_refusal_uses_heuristic(engine_factory, persona):
    client = ScriptedAnthropic([Turn.text("a")], create_responses=[make_message([], stop_reason="refusal")])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "Storage limits"))
    assert dict(events)["title"]["title"] == "Storage limits"


async def test_tools_disabled(engine_factory, persona):
    client = ScriptedAnthropic([Turn.text("No tools here.")])
    engine, store = engine_factory(client, enable_tools=False)
    conv = new_conv(store, persona)
    await collect(engine.stream_reply(conv, "hi"))
    assert "tools" not in client.stream_calls[0]


async def test_usage_metrics_accumulate(engine_factory, persona):
    u = {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 7}
    client = ScriptedAnthropic([Turn.text("x", usage=u)],
                               create_responses=[make_message([{"type": "text", "text": "{\"title\":\"t\"}"}], usage=u)])
    engine, store = engine_factory(client)
    conv = new_conv(store, persona)
    events = await collect(engine.stream_reply(conv, "hi"))
    assert dict(events)["done"]["usage"] == u
    assert engine.metrics.snapshot()["tokens"] == {"input_tokens": 20, "output_tokens": 10,
                                                   "cache_read_input_tokens": 200, "cache_creation_input_tokens": 14}
