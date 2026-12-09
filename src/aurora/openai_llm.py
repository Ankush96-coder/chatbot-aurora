"""OpenAI-compatible chat-completions backend (OpenAI, Groq, Gemini, OpenRouter, ...).

Mirrors what the engine needs from an LLM: streamed text deltas, function-tool
calls accumulated by index, finish-reason mapping, usage (when the provider
sends it), titles and history trimming. Nothing Anthropic-specific is sent
(no cache_control, effort, betas, thinking).

Persisted history stays in the provider-neutral block format the rest of Aurora
uses (``text`` / ``tool_use`` / ``tool_result``); it is converted to OpenAI
``messages`` on every request.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import openai

from aurora.config import Settings

log = logging.getLogger("aurora.openai_llm")

FINISH_MAP = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def make_openai_client(settings: Settings) -> Any:
    key = settings.openai_api_key.get_secret_value().strip() if settings.openai_api_key else ""
    return openai.AsyncOpenAI(
        api_key=key or "missing-key",  # llm_configured guards real use; the SDK refuses None
        base_url=settings.openai_base_url,
        timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )


def classify_openai_error(exc: BaseException) -> tuple[str, str, bool]:
    """Map openai SDK exceptions to (code, user-facing message, retryable)."""
    if isinstance(exc, openai.RateLimitError):
        return "upstream_rate_limited", "Aurora is getting a lot of requests right now. Please try again in a moment.", True
    if isinstance(exc, openai.AuthenticationError):
        return "upstream_auth", "The assistant is not configured correctly. Please contact support.", False
    if isinstance(exc, openai.PermissionDeniedError):
        return "upstream_permission", "The assistant is not configured correctly. Please contact support.", False
    if isinstance(exc, openai.NotFoundError):
        return "upstream_not_found", "The configured model is unavailable. Please contact support.", False
    if isinstance(exc, openai.BadRequestError):
        return "upstream_bad_request", "The request could not be processed. Please start a new conversation if this persists.", False
    if isinstance(exc, openai.APITimeoutError):
        return "upstream_timeout", "The assistant took too long to respond. Please try again.", True
    if isinstance(exc, openai.APIConnectionError):
        return "upstream_unavailable", "Could not reach the assistant service. Please try again.", True
    if isinstance(exc, openai.APIStatusError):
        if exc.status_code >= 500:
            return "upstream_unavailable", "The assistant service is temporarily unavailable. Please try again.", True
        return "upstream_error", "The assistant service returned an error.", False
    return "internal_error", "Something went wrong while generating the reply.", False


# ---------------------------------------------------------------- conversion
def to_openai_tools(definitions: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not definitions:
        return None
    return [
        {"type": "function",
         "function": {"name": d["name"], "description": d.get("description", ""), "parameters": d["input_schema"]}}
        for d in definitions
    ]


def _blocks(content: Any) -> list[dict[str, Any]]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else list(content)


def _has_tool_result(msg: dict[str, Any]) -> bool:
    return msg["role"] == "user" and any(b.get("type") == "tool_result" for b in _blocks(msg["content"]))


def _est_tokens(msg: dict[str, Any]) -> int:
    return len(json.dumps(msg["content"], ensure_ascii=False, default=str)) // 4 + 4


def trim_history(messages: list[dict[str, Any]], budget_tokens: int, system_text: str = "") -> list[dict[str, Any]]:
    """Drop the oldest whole turns until the estimate fits the budget.

    Cuts only at the start of a user turn (never between a tool call and its
    result) and always keeps the most recent turn.
    """
    starts = [i for i, m in enumerate(messages) if m["role"] == "user" and not _has_tool_result(m)]
    total = len(system_text) // 4 + sum(_est_tokens(m) for m in messages)
    start = 0
    for nxt in starts[1:]:
        if total <= budget_tokens:
            break
        total -= sum(_est_tokens(m) for m in messages[start:nxt])
        start = nxt
    return messages[start:]


def to_openai_messages(system: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for m in messages:
        blocks = _blocks(m["content"])
        if m["role"] == "user":
            for b in blocks:
                if b.get("type") == "tool_result":
                    c = b.get("content")
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                "content": c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)})
            text = "\n\n".join(b.get("text", "") for b in blocks if b.get("type") == "text" and b.get("text"))
            if text:
                out.append({"role": "user", "content": text})
        else:
            text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            calls = [
                {"id": b["id"], "type": "function",
                 "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}}
                for b in blocks if b.get("type") == "tool_use"
            ]
            if not text and not calls:
                continue
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    return out


# ---------------------------------------------------------------- streaming
@dataclass
class RoundResult:
    text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # {id, name, input}
    finish_reason: str | None = None
    stop_reason: str = "end_turn"
    usage: dict[str, int] = field(default_factory=dict)
    model: str | None = None

    def content_blocks(self) -> list[dict[str, Any]]:
        blocks: list[dict[str, Any]] = []
        if self.text:
            blocks.append({"type": "text", "text": self.text})
        blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["input"] or {}} for c in self.tool_calls]
        return blocks


def _g(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class OpenAIChat:
    def __init__(self, settings: Settings, client: Any):
        self.s = settings
        self.client = client
        self._include_usage = True

    def build_params(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                     tool_choice: str | None, max_tokens: int | None = None, stream: bool = True) -> dict[str, Any]:
        trimmed = trim_history(messages, self.s.openai_history_token_budget, system)
        params: dict[str, Any] = {
            "model": self.s.openai_model,
            "messages": to_openai_messages(system, trimmed),
            "max_tokens": max_tokens or self.s.openai_max_tokens,
            "stream": stream,
        }
        if stream and self._include_usage:
            params["stream_options"] = {"include_usage": True}
        if tools:
            params["tools"] = tools
            if tool_choice:
                params["tool_choice"] = tool_choice
        return params

    async def _open(self, params: dict[str, Any]) -> Any:
        try:
            return await self.client.chat.completions.create(**params)
        except openai.BadRequestError as exc:
            text = str(exc).lower()
            if params.get("stream_options") and ("stream_options" in text or "include_usage" in text):
                log.info("provider rejected stream_options; retrying without usage")
                self._include_usage = False
                params = {k: v for k, v in params.items() if k != "stream_options"}
                return await self.client.chat.completions.create(**params)
            raise

    async def stream_round(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None,
                           tool_choice: str | None = None) -> AsyncIterator[tuple[str, Any]]:
        """Yields ("delta", text), ("tool_requested", name) and finally ("final", RoundResult)."""
        params = self.build_params(system, messages, tools, tool_choice)
        stream = await self._open(params)
        res = RoundResult()
        slots: dict[int, dict[str, Any]] = {}
        order: list[int] = []
        text_parts: list[str] = []
        async for chunk in stream:
            res.model = _g(chunk, "model") or res.model
            usage = _g(chunk, "usage")
            if usage:
                pt, ct = _g(usage, "prompt_tokens"), _g(usage, "completion_tokens")
                res.usage = {"input_tokens": int(pt or 0), "output_tokens": int(ct or 0)}
            for choice in _g(chunk, "choices") or []:
                delta = _g(choice, "delta")
                if delta is not None:
                    content = _g(delta, "content")
                    if content:
                        text_parts.append(content)
                        yield "delta", content
                    for tc in _g(delta, "tool_calls") or []:
                        idx = _g(tc, "index")
                        tid = _g(tc, "id")
                        fn = _g(tc, "function")
                        if idx is None:  # some providers omit the index
                            idx = order[-1] if (order and not tid) else len(order)
                        if idx not in slots:
                            slots[idx] = {"id": "", "name": "", "args": ""}
                            order.append(idx)
                        slot = slots[idx]
                        if tid:
                            slot["id"] = tid
                        if fn is not None:
                            if _g(fn, "name"):
                                first = not slot["name"]
                                slot["name"] += _g(fn, "name")
                                if first:
                                    yield "tool_requested", slot["name"]
                            if _g(fn, "arguments"):
                                slot["args"] += _g(fn, "arguments")
                fr = _g(choice, "finish_reason")
                if fr:
                    res.finish_reason = fr
        res.text = "".join(text_parts)
        for idx in order:
            slot = slots[idx]
            if not slot["name"]:
                continue
            try:
                parsed = json.loads(slot["args"]) if slot["args"].strip() else {}
            except json.JSONDecodeError:
                parsed = None
            res.tool_calls.append({"id": slot["id"] or f"call_{uuid.uuid4().hex[:16]}", "name": slot["name"],
                                   "input": parsed if isinstance(parsed, dict) else None})
        stop = FINISH_MAP.get(res.finish_reason or "stop", "end_turn")
        if res.tool_calls and stop in {"end_turn", "tool_use"}:
            stop = "tool_use"
        res.stop_reason = stop
        yield "final", res

    async def title(self, system: str, prompt: str) -> str:
        params = self.build_params(system, [{"role": "user", "content": prompt}], None, None,
                                   max_tokens=256, stream=False)
        resp = await self.client.chat.completions.create(**params)
        return (resp.choices[0].message.content or "").strip()
