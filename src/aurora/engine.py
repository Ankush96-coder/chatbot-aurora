"""Chat engine: streaming turn execution with a tool loop, persistence,
compaction and title generation. Yields transport-neutral ``(event, data)`` tuples
that the API layer turns into Server-Sent Events.

Event types: ``meta``, ``status``, ``delta``, ``tool``, ``notice``, ``refusal``,
``error``, ``done``, ``title``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from typing import Any, AsyncIterator

import anthropic
import openai

from aurora.config import Settings
from aurora.context import (
    SUMMARIZER_INSTRUCTIONS,
    build_api_messages,
    needs_compaction,
    render_transcript,
    sanitize_assistant_content,
    text_of,
)
from aurora.db import Conversation, Store
from aurora.llm import build_params, classify_error
from aurora.metrics import Metrics
from aurora.openai_llm import OpenAIChat, classify_openai_error, to_openai_tools
from aurora.tools import ToolRegistry

log = logging.getLogger("aurora.engine")

Event = tuple[str, dict[str, Any]]

TITLE_SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string", "description": "2-6 word conversation title"}},
    "required": ["title"],
    "additionalProperties": False,
}
TITLE_SYSTEM = (
    "You name customer-support conversations. Given the first exchange, return a short, specific "
    "title of 2 to 6 words in the user's language, without quotes or trailing punctuation."
)
DEFAULT_TITLE = "New chat"


def _dump(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "to_dict"):
        return obj.to_dict(mode="json")
    if isinstance(obj, dict):
        return obj
    return json.loads(json.dumps(obj, default=lambda o: getattr(o, "__dict__", str(o))))


def heuristic_title(text: str) -> str:
    words = re.sub(r"\s+", " ", text).strip().split(" ")
    title = " ".join(words[:6])
    if len(title) > 60:
        title = title[:57].rstrip() + "..."
    return title or DEFAULT_TITLE


def clean_title(raw: str) -> str:
    t = re.sub(r"[\r\n\t]+", " ", raw).strip().strip("\"'`*#").strip()
    t = t.rstrip(".!?:;")
    return t[:80] if t else DEFAULT_TITLE


class ChatEngine:
    def __init__(self, settings: Settings, store: Store, client: Any, tools: ToolRegistry | None, metrics: Metrics):
        self.s = settings
        self.store = store
        self.client = client
        self.tools = tools if settings.enable_tools else None
        self.metrics = metrics
        self.oa = OpenAIChat(settings, client) if settings.llm_backend == "openai" else None

    # ------------------------------------------------------------ helpers
    def tool_definitions(self) -> list[dict[str, Any]] | None:
        return self.tools.definitions() if self.tools else None

    async def _notice(self, cid: str, turn_id: str, code: str, message: str) -> None:
        await self.store.a(
            "append_messages", cid,
            [{"turn_id": turn_id, "role": "assistant", "kind": "notice", "content": {"code": code, "text": message}}],
        )

    # ------------------------------------------------------------ main turn
    async def stream_reply(self, conv: Conversation, user_text: str) -> AsyncIterator[Event]:
        turn_id = uuid.uuid4().hex
        t0 = time.monotonic()
        self.metrics.inc("chat_turns_total")

        rows = await self.store.a("messages", conv.id)
        if self.oa is None and needs_compaction(rows, self.s.compact_threshold_tokens):
            yield "status", {"state": "compacting", "message": "Summarizing earlier conversation..."}
            summary = await self._summarize(conv, rows)
            await self.store.a(
                "append_messages", conv.id,
                [{"turn_id": turn_id, "role": "user", "kind": "summary", "content": {"text": summary}}],
            )
            self.metrics.inc("compactions_total")
            log.info("conversation compacted", extra={"conversation_id": conv.id, "summary_chars": len(summary)})

        [user_id] = await self.store.a(
            "append_messages", conv.id,
            [{"turn_id": turn_id, "role": "user", "kind": "chat", "content": [{"type": "text", "text": user_text}]}],
        )
        yield "meta", {"conversation_id": conv.id, "turn_id": turn_id, "user_message_id": user_id, "model": self.s.model}

        if not self.s.llm_configured:
            msg = f"The assistant is not configured (missing {self.s.missing_key_name})."
            await self._notice(conv.id, turn_id, "llm_not_configured", msg)
            self.metrics.inc("errors_total")
            yield "error", {"code": "llm_not_configured", "message": msg, "retryable": False}
            return

        history = build_api_messages(await self.store.a("messages", conv.id))
        if self.oa is not None:
            async for ev in self._openai_turn(conv, turn_id, t0, user_text, history):
                yield ev
            return
        pending: list[dict[str, Any]] = []  # new rows for this turn, persisted atomically on success
        total_usage: dict[str, int] = {}
        tools = self.tool_definitions()
        reply_text_parts: list[str] = []

        for round_no in range(1, self.s.max_tool_rounds + 2):
            last_round = round_no > self.s.max_tool_rounds
            params = build_params(
                self.s,
                system=conv.system_prompt,
                messages=history + [{"role": p["role"], "content": p["content"]} for p in pending],
                max_tokens=self.s.max_tokens,
                effort=self.s.effort,
                tools=tools,
                # On the final allowed round, forbid further tool calls so the model must answer.
                tool_choice={"type": "none"} if (tools and last_round) else None,
                resume_paused=bool(pending) and pending[-1].get("stop_reason") == "pause_turn",
            )
            try:
                async with self.client.beta.messages.stream(**params) as stream:
                    async for ev in stream:
                        etype = getattr(ev, "type", None)
                        if etype == "text":
                            reply_text_parts.append(ev.text)
                            yield "delta", {"text": ev.text}
                        elif etype == "content_block_start":
                            cb = ev.content_block
                            if cb.type == "tool_use":
                                yield "tool", {"name": cb.name, "status": "requested"}
                            elif cb.type == "fallback":
                                self.metrics.inc("fallbacks_total")
                                yield "notice", {"code": "fallback", "message": "Switched to a fallback model for this reply."}
                    final = await stream.get_final_message()
            except asyncio.CancelledError:
                self.metrics.inc("streams_cancelled_total")
                log.info("stream cancelled by client", extra={"conversation_id": conv.id, "turn_id": turn_id})
                raise
            except (anthropic.AnthropicError, TypeError) as exc:
                code, message, retryable = classify_error(exc)
                self.metrics.inc("errors_total")
                self.metrics.inc(f"error_{code}")
                log.warning(
                    "llm call failed",
                    extra={"conversation_id": conv.id, "code": code, "error": type(exc).__name__,
                           "status": getattr(exc, "status_code", None), "upstream_request_id": getattr(exc, "request_id", None)},
                )
                await self._notice(conv.id, turn_id, code, message)
                yield "error", {"code": code, "message": message, "retryable": retryable}
                return

            usage = _dump(final.usage) or {}
            self.metrics.add_usage(usage)
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                total_usage[k] = total_usage.get(k, 0) + int(usage.get(k) or 0)
            content = sanitize_assistant_content([_dump(b) for b in final.content])
            stop = final.stop_reason

            if stop == "refusal":
                details = _dump(getattr(final, "stop_details", None)) or {}
                category = details.get("category")
                self.metrics.inc("refusals_total")
                msg = "I'm sorry, but I can't help with that request. If you think this is a mistake, please rephrase or contact support."
                log.info("refusal", extra={"conversation_id": conv.id, "category": category})
                await self._notice(conv.id, turn_id, "refusal", msg)
                yield "refusal", {"category": category, "message": msg}
                return

            assistant_row = {
                "turn_id": turn_id, "role": "assistant", "kind": "chat", "content": content,
                "stop_reason": stop, "model": getattr(final, "model", self.s.model), "usage": usage,
            }

            if stop == "pause_turn":
                pending.append(assistant_row)
                continue

            tool_uses = [b for b in content if b.get("type") == "tool_use"]
            if tool_uses and stop == "max_tokens":
                msg = "The reply was too long and got cut off. Please try a more specific question."
                self.metrics.inc("errors_total")
                await self._notice(conv.id, turn_id, "max_tokens", msg)
                yield "error", {"code": "max_tokens", "message": msg, "retryable": True}
                return

            if tool_uses and stop == "tool_use":
                if last_round or not self.tools:
                    msg = "I couldn't finish looking that up. Please try again."
                    await self._notice(conv.id, turn_id, "tool_loop_exhausted", msg)
                    yield "error", {"code": "tool_loop_exhausted", "message": msg, "retryable": True}
                    return
                pending.append(assistant_row)
                results: list[dict[str, Any]] = []
                for tu in tool_uses:
                    yield "tool", {"name": tu["name"], "status": "running"}
                    out, is_error = await self.tools.execute(tu["name"], tu.get("input"), timeout_s=self.s.tool_timeout_s)
                    self.metrics.tool(tu["name"])
                    log.info("tool executed", extra={"tool": tu["name"], "is_error": is_error, "conversation_id": conv.id})
                    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tu["id"], "content": out}
                    if is_error:
                        block["is_error"] = True
                    results.append(block)
                    yield "tool", {"name": tu["name"], "status": "error" if is_error else "done"}
                pending.append({"turn_id": turn_id, "role": "user", "kind": "chat", "content": results})
                continue

            # ---- final answer (end_turn / stop_sequence / max_tokens text) ----
            pending.append(assistant_row)
            ids = await self.store.a("append_messages", conv.id, pending)
            final_id = ids[-1]
            if stop == "max_tokens":
                yield "notice", {"code": "max_tokens", "message": "The reply reached the length limit and may be incomplete."}
            elapsed = round(time.monotonic() - t0, 3)
            log.info(
                "turn complete",
                extra={"conversation_id": conv.id, "turn_id": turn_id, "rounds": round_no, "stop_reason": stop,
                       "elapsed_s": elapsed, **{f"usage_{k}": v for k, v in total_usage.items()}},
            )
            yield "done", {"message_id": final_id, "stop_reason": stop, "usage": total_usage, "elapsed_s": elapsed}

            if not conv.title_generated:
                reply = text_of(content) or "".join(reply_text_parts)
                title = await self.generate_title(user_text, reply)
                await self.store.a("set_title", conv.id, conv.owner, title, True)
                conv.title_generated = True
                conv.title = title
                yield "title", {"conversation_id": conv.id, "title": title}
            return

    # ------------------------------------------------------------ OpenAI-compatible turn
    async def _openai_turn(self, conv: Conversation, turn_id: str, t0: float, user_text: str,
                           history: list[dict[str, Any]]) -> AsyncIterator[Event]:
        oa = self.oa
        assert oa is not None
        pending: list[dict[str, Any]] = []
        total_usage: dict[str, int] = {}
        tools = to_openai_tools(self.tool_definitions())
        reply_parts: list[str] = []

        for round_no in range(1, self.s.max_tool_rounds + 2):
            last_round = round_no > self.s.max_tool_rounds
            messages = history + [{"role": p["role"], "content": p["content"]} for p in pending]
            res = None
            try:
                async for kind, val in oa.stream_round(
                    conv.system_prompt, messages, tools, "none" if (tools and last_round) else None
                ):
                    if kind == "delta":
                        reply_parts.append(val)
                        yield "delta", {"text": val}
                    elif kind == "tool_requested":
                        yield "tool", {"name": val, "status": "requested"}
                    else:
                        res = val
            except asyncio.CancelledError:
                self.metrics.inc("streams_cancelled_total")
                log.info("stream cancelled by client", extra={"conversation_id": conv.id, "turn_id": turn_id})
                raise
            except (openai.OpenAIError, TypeError) as exc:
                code, message, retryable = classify_openai_error(exc)
                self.metrics.inc("errors_total")
                self.metrics.inc(f"error_{code}")
                log.warning("llm call failed", extra={"conversation_id": conv.id, "code": code,
                                                      "error": type(exc).__name__, "status": getattr(exc, "status_code", None)})
                await self._notice(conv.id, turn_id, code, message)
                yield "error", {"code": code, "message": message, "retryable": retryable}
                return

            usage = res.usage
            self.metrics.add_usage(usage)
            for k, v in usage.items():
                total_usage[k] = total_usage.get(k, 0) + int(v or 0)
            content = res.content_blocks()
            stop = res.stop_reason

            if stop == "refusal":
                self.metrics.inc("refusals_total")
                msg = "I'm sorry, but I can't help with that request. If you think this is a mistake, please rephrase or contact support."
                log.info("refusal", extra={"conversation_id": conv.id, "category": "content_filter"})
                await self._notice(conv.id, turn_id, "refusal", msg)
                yield "refusal", {"category": "content_filter", "message": msg}
                return

            assistant_row = {
                "turn_id": turn_id, "role": "assistant", "kind": "chat",
                "content": content or [{"type": "text", "text": ""}],
                "stop_reason": stop, "model": res.model or self.s.model, "usage": usage,
            }

            if res.tool_calls and stop == "max_tokens":
                msg = "The reply was too long and got cut off. Please try a more specific question."
                self.metrics.inc("errors_total")
                await self._notice(conv.id, turn_id, "max_tokens", msg)
                yield "error", {"code": "max_tokens", "message": msg, "retryable": True}
                return

            if res.tool_calls and stop == "tool_use":
                if last_round or not self.tools:
                    msg = "I couldn't finish looking that up. Please try again."
                    await self._notice(conv.id, turn_id, "tool_loop_exhausted", msg)
                    yield "error", {"code": "tool_loop_exhausted", "message": msg, "retryable": True}
                    return
                pending.append(assistant_row)
                results: list[dict[str, Any]] = []
                for tc in res.tool_calls:
                    yield "tool", {"name": tc["name"], "status": "running"}
                    out, is_error = await self.tools.execute(tc["name"], tc["input"], timeout_s=self.s.tool_timeout_s)
                    self.metrics.tool(tc["name"])
                    log.info("tool executed", extra={"tool": tc["name"], "is_error": is_error, "conversation_id": conv.id})
                    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tc["id"], "content": out}
                    if is_error:
                        block["is_error"] = True
                    results.append(block)
                    yield "tool", {"name": tc["name"], "status": "error" if is_error else "done"}
                pending.append({"turn_id": turn_id, "role": "user", "kind": "chat", "content": results})
                continue

            pending.append(assistant_row)
            ids = await self.store.a("append_messages", conv.id, pending)
            final_id = ids[-1]
            if stop == "max_tokens":
                yield "notice", {"code": "max_tokens", "message": "The reply reached the length limit and may be incomplete."}
            elapsed = round(time.monotonic() - t0, 3)
            log.info("turn complete", extra={"conversation_id": conv.id, "turn_id": turn_id, "rounds": round_no,
                                             "stop_reason": stop, "elapsed_s": elapsed})
            yield "done", {"message_id": final_id, "stop_reason": stop, "usage": total_usage, "elapsed_s": elapsed}

            if not conv.title_generated:
                reply = res.text or "".join(reply_parts)
                title = await self.generate_title(user_text, reply)
                await self.store.a("set_title", conv.id, conv.owner, title, True)
                conv.title_generated = True
                conv.title = title
                yield "title", {"conversation_id": conv.id, "title": title}
            return

    # ------------------------------------------------------------ side calls
    async def generate_title(self, user_text: str, reply_text: str) -> str:
        if self.oa is not None:
            prompt = (
                f"<first_message>\n{user_text[:2000]}\n</first_message>\n"
                f"<first_reply>\n{reply_text[:2000]}\n</first_reply>\n"
                "Return only the title, nothing else."
            )
            try:
                return clean_title(await self.oa.title(TITLE_SYSTEM, prompt))
            except (openai.OpenAIError, TypeError, ValueError, IndexError, AttributeError) as exc:
                log.warning("title generation failed", extra={"error": type(exc).__name__})
                return heuristic_title(user_text)
        prompt = (
            f"<first_message>\n{user_text[:2000]}\n</first_message>\n"
            f"<first_reply>\n{reply_text[:2000]}\n</first_reply>\n"
            "Return the title."
        )
        try:
            params = build_params(
                self.s, system=TITLE_SYSTEM, messages=[{"role": "user", "content": prompt}],
                max_tokens=self.s.title_max_tokens, effort=self.s.title_effort,
                output_format={"type": "json_schema", "schema": TITLE_SCHEMA},
            )
            resp = await self.client.beta.messages.create(**params)
            self.metrics.add_usage(_dump(resp.usage))
            if resp.stop_reason != "end_turn":
                return heuristic_title(user_text)
            data = json.loads(text_of([_dump(b) for b in resp.content]))
            return clean_title(str(data.get("title", "")))
        except (anthropic.AnthropicError, TypeError, ValueError, json.JSONDecodeError) as exc:
            log.warning("title generation failed", extra={"error": type(exc).__name__})
            return heuristic_title(user_text)

    async def _summarize(self, conv: Conversation, rows: list[Any]) -> str:
        transcript = render_transcript(rows, max_chars=600_000)
        try:
            params = build_params(
                self.s, system=SUMMARIZER_INSTRUCTIONS,
                messages=[{"role": "user", "content": f"<transcript>\n{transcript}\n</transcript>"}],
                max_tokens=self.s.summary_max_tokens, effort="medium",
            )
            resp = await self.client.beta.messages.create(**params)
            self.metrics.add_usage(_dump(resp.usage))
            if resp.stop_reason in ("end_turn", "max_tokens"):
                text = text_of([_dump(b) for b in resp.content]).strip()
                if text:
                    return text
            log.warning("summary call returned no usable text", extra={"stop_reason": resp.stop_reason})
        except (anthropic.AnthropicError, TypeError) as exc:
            log.warning("summary call failed; using transcript tail", extra={"error": type(exc).__name__})
        # Deterministic fallback: keep the most recent part of the transcript verbatim.
        return "(Automatic summary unavailable; most recent transcript excerpt follows.)\n" + render_transcript(
            rows, max_chars=self.s.compact_tail_chars
        )
