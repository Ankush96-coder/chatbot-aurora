"""Context-window management and API-history construction.

Strategy: **client-side simple compaction** (the shape recommended for Claude
Fable 5.1's preserved-thinking check).

* History is append-only. Every request replays the persisted turns verbatim -
  including thinking blocks - so the cached prefix and thinking signatures stay
  valid.
* Each assistant row records the request's total context size from ``usage``.
  When that exceeds ``compact_threshold_tokens``, before the next user turn we
  ask the model for a summary and append a ``summary`` row.
* From then on the API history starts at the summary: the first user turn after
  it carries the summary text, and *nothing* before it (no earlier turns, no
  earlier thinking) is replayed. Nothing carried over is bound to the old
  transcript, so no thinking block is ever invalidated.
"""

from __future__ import annotations

import json
from typing import Any

from aurora.db import MessageRow

SUMMARY_PREFIX = (
    "<conversation_summary>\nThe earlier part of this conversation was compacted. "
    "Summary of everything so far:\n"
)
SUMMARY_SUFFIX = "\n</conversation_summary>"

SUMMARIZER_INSTRUCTIONS = (
    "You are compacting a customer-support chat transcript so the conversation can continue "
    "in a fresh context window. Write a faithful summary for the assistant that will continue "
    "the chat. Retain: the customer's goals and open questions, facts they shared about their "
    "situation (plan, platform, errors), answers and policies already given (with exact numbers), "
    "commitments or next steps, and the tone/language of the conversation. Omit pleasantries. "
    "Use concise bullet points under short headings. Output only the summary."
)


def usage_context_tokens(usage: dict[str, Any] | None) -> int:
    """Total tokens the request occupied in the context window (input incl. cache + output)."""
    if not usage:
        return 0
    return int(
        (usage.get("input_tokens") or 0)
        + (usage.get("cache_read_input_tokens") or 0)
        + (usage.get("cache_creation_input_tokens") or 0)
        + (usage.get("output_tokens") or 0)
    )


def active_rows(rows: list[MessageRow]) -> tuple[MessageRow | None, list[MessageRow]]:
    """Return (latest summary row or None, chat rows after it)."""
    last_summary_idx = -1
    for i, r in enumerate(rows):
        if r.kind == "summary":
            last_summary_idx = i
    summary = rows[last_summary_idx] if last_summary_idx >= 0 else None
    window = rows[last_summary_idx + 1 :]
    # A turn that ended in a notice (refusal / error) and produced no assistant reply is
    # not replayed: its user message could otherwise poison later turns.
    answered = {r.turn_id for r in window if r.kind == "chat" and r.role == "assistant"}
    failed = {r.turn_id for r in window if r.kind == "notice"} - answered
    chat = [r for r in window if r.kind == "chat"]
    last_turn = chat[-1].turn_id if chat else None
    tail = [r for r in chat if r.turn_id not in failed or r.turn_id == last_turn]
    return summary, tail


def _as_blocks(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content)


def build_api_messages(rows: list[MessageRow]) -> list[dict[str, Any]]:
    """Deterministically rebuild the API ``messages`` array from persisted rows.

    The output for a given set of rows never changes when new rows are appended
    (append-only => byte-stable prefix => prompt-cache hits + valid thinking).
    """
    summary, tail = active_rows(rows)
    messages: list[dict[str, Any]] = [{"role": r.role, "content": _as_blocks(r.content)} for r in tail]
    if summary is not None:
        summary_text = summary.content.get("text", "") if isinstance(summary.content, dict) else str(summary.content)
        block = {"type": "text", "text": SUMMARY_PREFIX + summary_text + SUMMARY_SUFFIX}
        if messages and messages[0]["role"] == "user":
            messages[0] = {"role": "user", "content": [block, *messages[0]["content"]]}
        else:
            messages.insert(0, {"role": "user", "content": [block]})
    return messages


def needs_compaction(rows: list[MessageRow], threshold: int) -> bool:
    summary, tail = active_rows(rows)
    if not tail:
        return False
    for r in reversed(tail):
        if r.role == "assistant" and r.usage:
            return usage_context_tokens(r.usage) >= threshold
    # No usage recorded (e.g. older rows): fall back to a rough 4-chars/token estimate.
    approx = sum(len(json.dumps(r.content)) for r in tail) // 4
    return approx >= threshold


def render_transcript(rows: list[MessageRow], max_chars: int | None = None) -> str:
    """Render the active window as plain text for the summarizer (thinking is never included)."""
    summary, tail = active_rows(rows)
    lines: list[str] = []
    if summary is not None:
        text = summary.content.get("text", "") if isinstance(summary.content, dict) else str(summary.content)
        lines.append(f"[Earlier summary]\n{text}")
    for r in tail:
        for b in _as_blocks(r.content):
            t = b.get("type")
            if t == "text" and b.get("text", "").strip():
                who = "Customer" if r.role == "user" else "Assistant"
                lines.append(f"{who}: {b['text'].strip()}")
            elif t == "tool_use":
                lines.append(f"[Assistant used tool {b.get('name')} with {json.dumps(b.get('input'), ensure_ascii=False)}]")
            elif t == "tool_result":
                c = b.get("content")
                c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
                lines.append(f"[Tool result: {c[:1500]}]")
    text = "\n\n".join(lines)
    if max_chars is not None and len(text) > max_chars:
        text = "...\n" + text[-max_chars:]
    return text


def sanitize_assistant_content(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply the echo rule for server-side refusal fallbacks.

    After a mid-output fallback, thinking / redacted_thinking / tool_use blocks
    (and unpaired server_tool_use) that appear *before* the final ``fallback``
    block must be omitted when the turn is sent back. Everything else is kept
    verbatim (thinking blocks after the boundary are passed back unchanged).
    """
    last_fb = -1
    for i, b in enumerate(blocks):
        if b.get("type") == "fallback":
            last_fb = i
    if last_fb < 0:
        return blocks
    paired = {b.get("tool_use_id") for b in blocks if str(b.get("type", "")).endswith("_tool_result")}
    out = []
    for i, b in enumerate(blocks):
        t = b.get("type")
        if i < last_fb:
            if t in {"thinking", "redacted_thinking", "tool_use"}:
                continue
            if t == "server_tool_use" and b.get("id") not in paired:
                continue
        out.append(b)
    return out


def text_of(blocks: Any) -> str:
    return "".join(b.get("text", "") for b in _as_blocks(blocks) if b.get("type") == "text")
