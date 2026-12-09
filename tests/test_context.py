import json

from aurora.context import (
    SUMMARY_PREFIX,
    build_api_messages,
    needs_compaction,
    render_transcript,
    sanitize_assistant_content,
    usage_context_tokens,
)
from aurora.db import MessageRow

THINK = {"type": "thinking", "thinking": "", "signature": "sig-abc"}


def row(i, role, content, kind="chat", usage=None, turn="t"):
    return MessageRow(id=i, conversation_id="c", turn_id=turn, role=role, kind=kind, content=content,
                      stop_reason=None, model=None, usage=usage, created_at=0.0)


def test_history_replays_blocks_verbatim():
    rows = [
        row(1, "user", [{"type": "text", "text": "hi"}]),
        row(2, "assistant", [THINK, {"type": "text", "text": "hello"}]),
    ]
    msgs = build_api_messages(rows)
    assert msgs == [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {"role": "assistant", "content": [THINK, {"type": "text", "text": "hello"}]},
    ]


def test_history_prefix_is_byte_stable_when_appending():
    rows = [row(1, "user", [{"type": "text", "text": "q1"}]), row(2, "assistant", [THINK, {"type": "text", "text": "a1"}])]
    before = json.dumps(build_api_messages(rows), sort_keys=True)
    rows += [row(3, "user", [{"type": "text", "text": "q2"}]), row(4, "assistant", [{"type": "text", "text": "a2"}])]
    after = build_api_messages(rows)
    assert json.dumps(after[:2], sort_keys=True) == before


def test_notices_are_not_sent_to_the_model():
    rows = [row(1, "user", [{"type": "text", "text": "q"}]), row(2, "assistant", {"code": "refusal", "text": "no"}, kind="notice")]
    assert build_api_messages(rows) == [{"role": "user", "content": [{"type": "text", "text": "q"}]}]


def test_summary_starts_new_window_and_drops_old_turns():
    rows = [
        row(1, "user", [{"type": "text", "text": "old question"}]),
        row(2, "assistant", [THINK, {"type": "text", "text": "old answer"}]),
        row(3, "user", {"text": "- customer asked about refunds"}, kind="summary"),
        row(4, "user", [{"type": "text", "text": "new question"}]),
    ]
    msgs = build_api_messages(rows)
    assert len(msgs) == 1
    first = msgs[0]["content"]
    assert first[0]["text"].startswith(SUMMARY_PREFIX) and "refunds" in first[0]["text"]
    assert first[1] == {"type": "text", "text": "new question"}
    assert "old answer" not in json.dumps(msgs) and "sig-abc" not in json.dumps(msgs)


def test_needs_compaction_uses_last_usage():
    usage = {"input_tokens": 100, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 0, "output_tokens": 50}
    assert usage_context_tokens(usage) == 1050
    rows = [row(1, "user", "q"), row(2, "assistant", "a", usage=usage)]
    assert needs_compaction(rows, 1000)
    assert not needs_compaction(rows, 2000)
    assert not needs_compaction([], 10)


def test_needs_compaction_estimates_without_usage():
    rows = [row(1, "user", "x" * 8000)]
    assert needs_compaction(rows, 1000)


def test_transcript_excludes_thinking_and_includes_tools():
    rows = [
        row(1, "user", [{"type": "text", "text": "What time is it?"}]),
        row(2, "assistant", [THINK, {"type": "tool_use", "id": "tu1", "name": "get_current_time", "input": {"timezone": "UTC"}}]),
        row(3, "user", [{"type": "tool_result", "tool_use_id": "tu1", "content": "{\"time\": \"10:00\"}"}]),
        row(4, "assistant", [{"type": "text", "text": "It is 10:00."}]),
    ]
    t = render_transcript(rows)
    assert "Customer: What time is it?" in t and "Assistant: It is 10:00." in t
    assert "get_current_time" in t and "sig-abc" not in t
    assert render_transcript(rows, max_chars=20).startswith("...")


def test_sanitize_drops_pre_fallback_internal_blocks():
    blocks = [
        {"type": "thinking", "thinking": "", "signature": "a"},
        {"type": "text", "text": "partial "},
        {"type": "tool_use", "id": "x", "name": "n", "input": {}},
        {"type": "fallback", "from": {"model": "claude-fable-5-1"}, "to": {"model": "claude-opus-4-8"}},
        {"type": "thinking", "thinking": "", "signature": "b"},
        {"type": "text", "text": "continued"},
    ]
    out = sanitize_assistant_content(blocks)
    assert [b["type"] for b in out] == ["text", "fallback", "thinking", "text"]
    assert out[2]["signature"] == "b"


def test_sanitize_is_noop_without_fallback():
    blocks = [THINK, {"type": "text", "text": "x"}]
    assert sanitize_assistant_content(blocks) is blocks
