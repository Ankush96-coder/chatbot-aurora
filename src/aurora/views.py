"""Convert persisted rows into UI-friendly messages and exports."""

from __future__ import annotations

import time
from typing import Any

from aurora import markdown
from aurora.context import text_of
from aurora.db import Conversation, MessageRow


def display_messages(rows: list[MessageRow]) -> list[dict[str, Any]]:
    """Collapse a turn's assistant/tool rows into one assistant bubble.

    The bubble's ``id`` is the turn's final assistant row - the one feedback attaches to.
    """
    out: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for r in rows:
        if r.kind == "summary":
            out.append({"id": r.id, "role": "system", "kind": "summary", "text": "Earlier messages were summarized to keep the conversation going."})
            current = None
            continue
        if r.kind == "notice":
            c = r.content if isinstance(r.content, dict) else {}
            out.append({"id": r.id, "role": "notice", "code": c.get("code"), "text": c.get("text", ""), "created_at": r.created_at})
            current = None
            continue
        if r.role == "user":
            text = text_of(r.content)
            if text:
                out.append({"id": r.id, "role": "user", "text": text, "created_at": r.created_at})
                current = None
            continue
        if current is None or current["turn_id"] != r.turn_id:
            current = {"id": r.id, "role": "assistant", "text": "", "tools": [], "turn_id": r.turn_id,
                       "feedback": None, "created_at": r.created_at, "stop_reason": None}
            out.append(current)
        current["id"] = r.id
        current["feedback"] = {1: "up", -1: "down"}.get(r.feedback) if r.feedback else None
        current["stop_reason"] = r.stop_reason
        t = text_of(r.content)
        if t:
            current["text"] = (current["text"] + "\n\n" + t) if current["text"] else t
        for b in r.content if isinstance(r.content, list) else []:
            if b.get("type") == "tool_use" and b.get("name") not in current["tools"]:
                current["tools"].append(b.get("name"))
    return out


def export_markdown(conv: Conversation, rows: list[MessageRow], assistant_name: str) -> str:
    lines = [f"# {conv.title}", "", f"_Exported {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}_", ""]
    for m in display_messages(rows):
        if m["role"] == "user":
            lines += ["**You:**", "", m["text"], ""]
        elif m["role"] == "assistant":
            lines += [f"**{assistant_name}:**", "", m["text"], ""]
        else:
            lines += [f"> {m['text']}", ""]
    return "\n".join(lines)


def export_html(conv: Conversation, rows: list[MessageRow], assistant_name: str) -> str:
    parts = []
    for m in display_messages(rows):
        if m["role"] in ("user", "assistant"):
            who = "You" if m["role"] == "user" else assistant_name
            parts.append(
                f'<section class="msg {m["role"]}"><h3>{markdown.escape_html(who)}</h3>'
                f'<div class="body">{markdown.render(m["text"])}</div></section>'
            )
        else:
            parts.append(f'<p class="notice">{markdown.escape_html(m["text"])}</p>')
    title = markdown.escape_html(conv.title)
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>{title}</title><style>"
        "body{font:16px/1.6 system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 16px;color:#1d2433;background:#fff}"
        ".msg{border-bottom:1px solid #e5e7ef;padding:.5rem 0}.msg h3{margin:.2rem 0;font-size:.85rem;color:#6b7280}"
        "pre{background:#f4f5f9;padding:.75rem;overflow:auto;border-radius:8px}code{font-family:ui-monospace,monospace}"
        ".notice{color:#9a3412;font-style:italic}table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:4px 8px}"
        f"</style></head><body><h1>{title}</h1>{''.join(parts)}</body></html>"
    )
