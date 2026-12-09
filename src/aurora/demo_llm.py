"""Offline stand-ins for ``anthropic.AsyncAnthropic``.

* :class:`ScriptedAnthropic` replays pre-scripted turns - used by the test suite.
* :class:`DemoAnthropic` produces canned replies (and exercises the real tool
  loop) so the UI can be tried with ``AURORA_LLM_BACKEND=demo`` and no API key.

Both build real ``anthropic.types.beta.BetaMessage`` objects for final
messages so the engine is exercised against genuine SDK shapes.
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

from anthropic.types.beta import BetaMessage


def make_message(
    content: list[dict[str, Any]],
    stop_reason: str = "end_turn",
    usage: dict[str, Any] | None = None,
    stop_details: dict[str, Any] | None = None,
    model: str = "claude-fable-5-1",
) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": f"msg_{uuid.uuid4().hex[:20]}",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "stop_details": stop_details,
            "usage": usage or {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        }
    )


@dataclass
class Turn:
    """One scripted streaming response."""

    content: list[dict[str, Any]] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: dict[str, Any] | None = None
    stop_details: dict[str, Any] | None = None
    chunks: list[str] | None = None  # text deltas to stream; default = text blocks split in 2
    raise_on_enter: BaseException | None = None
    raise_after_chunks: BaseException | None = None
    delay_s: float = 0.0

    @staticmethod
    def text(text: str, **kw: Any) -> "Turn":
        return Turn(content=[{"type": "thinking", "thinking": "", "signature": "sig-" + uuid.uuid4().hex[:8]}, {"type": "text", "text": text}], **kw)

    @staticmethod
    def tool(name: str, input: dict[str, Any], tool_id: str | None = None, preface: str = "") -> "Turn":
        blocks: list[dict[str, Any]] = [{"type": "thinking", "thinking": "", "signature": "sig-" + uuid.uuid4().hex[:8]}]
        if preface:
            blocks.append({"type": "text", "text": preface})
        blocks.append({"type": "tool_use", "id": tool_id or f"toolu_{uuid.uuid4().hex[:12]}", "name": name, "input": input})
        return Turn(content=blocks, stop_reason="tool_use")


class _FakeStream:
    def __init__(self, turn: Turn):
        self._turn = turn

    async def __aenter__(self) -> "_FakeStream":
        if self._turn.raise_on_enter is not None:
            raise self._turn.raise_on_enter
        return self

    async def __aexit__(self, *exc: Any) -> bool:
        return False

    def _events(self) -> list[Any]:
        evs: list[Any] = [SimpleNamespace(type="message_start")]
        for b in self._turn.content:
            evs.append(SimpleNamespace(type="content_block_start", content_block=SimpleNamespace(**{k: v for k, v in b.items() if k != "from"})))
            if b["type"] == "text":
                chunks = self._turn.chunks
                if chunks is None:
                    t = b["text"]
                    mid = len(t) // 2
                    chunks = [c for c in (t[:mid], t[mid:]) if c]
                for c in chunks:
                    evs.append(SimpleNamespace(type="text", text=c))
            evs.append(SimpleNamespace(type="content_block_stop"))
        evs.append(SimpleNamespace(type="message_stop"))
        return evs

    async def __aiter__(self):  # type: ignore[override]
        streamed_text = False
        for ev in self._events():
            if self._turn.delay_s:
                await asyncio.sleep(self._turn.delay_s)
            yield ev
            if ev.type == "text":
                streamed_text = True
            if streamed_text and self._turn.raise_after_chunks is not None and ev.type == "content_block_stop":
                raise self._turn.raise_after_chunks

    async def get_final_message(self) -> BetaMessage:
        return make_message(self._turn.content, self._turn.stop_reason, self._turn.usage, self._turn.stop_details)


class _Messages:
    def __init__(self, owner: "ScriptedAnthropic"):
        self._o = owner

    def stream(self, **kwargs: Any) -> _FakeStream:
        self._o.stream_calls.append(_snapshot(kwargs))
        if not self._o.turns:
            raise AssertionError("ScriptedAnthropic: no scripted turns left")
        turn = self._o.turns.pop(0)
        if callable(turn):
            turn = turn(kwargs)
        return _FakeStream(turn)

    async def create(self, **kwargs: Any) -> BetaMessage:
        self._o.create_calls.append(_snapshot(kwargs))
        if self._o.create_responses:
            r = self._o.create_responses.pop(0)
            if isinstance(r, BaseException):
                raise r
            if callable(r):
                return r(kwargs)
            return r
        return make_message([{"type": "text", "text": json.dumps({"title": "Test conversation"})}])


def _snapshot(kwargs: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(kwargs, default=str))


class ScriptedAnthropic:
    """Records every call and replays scripted turns in order."""

    def __init__(self, turns: list[Turn | Callable[[dict[str, Any]], Turn]] | None = None, create_responses: list[Any] | None = None):
        self.turns = list(turns or [])
        self.create_responses = list(create_responses or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.create_calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=_Messages(self))


# --------------------------------------------------------------------------- demo
_TIME_RE = re.compile(r"\b(time|date|today|clock)\b", re.I)
_CITY_TZ = {
    "tokyo": "Asia/Tokyo", "london": "Europe/London", "new york": "America/New_York", "paris": "Europe/Paris",
    "india": "Asia/Kolkata", "mumbai": "Asia/Kolkata", "delhi": "Asia/Kolkata", "sydney": "Australia/Sydney",
    "berlin": "Europe/Berlin", "san francisco": "America/Los_Angeles", "singapore": "Asia/Singapore",
}


class DemoAnthropic(ScriptedAnthropic):
    """Generates plausible replies offline. Uses the real tool loop."""

    def __init__(self) -> None:
        super().__init__()
        self.beta = SimpleNamespace(messages=_DemoMessages(self))


class _DemoMessages(_Messages):
    def stream(self, **kwargs: Any) -> _FakeStream:
        msgs = kwargs["messages"]
        last = msgs[-1]
        blocks = last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}]
        results = [b for b in blocks if b.get("type") == "tool_result"]
        if results:
            answer = self._answer_from_tool(msgs, results[0])
            return _FakeStream(Turn.text(answer, chunks=_words(answer), delay_s=0.01))
        user_text = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        user_text = re.sub(r"<conversation_summary>.*?</conversation_summary>", "", user_text, flags=re.S).strip()
        tools = {t["name"] for t in kwargs.get("tools", [])}
        allow_tools = kwargs.get("tool_choice", {}).get("type") != "none"
        if allow_tools and "get_current_time" in tools and _TIME_RE.search(user_text):
            tz = next((v for k, v in _CITY_TZ.items() if k in user_text.lower()), "UTC")
            return _FakeStream(Turn.tool("get_current_time", {"timezone": tz}))
        if allow_tools and "search_knowledge_base" in tools and len(user_text.split()) >= 3:
            return _FakeStream(Turn.tool("search_knowledge_base", {"query": user_text[:200], "max_results": 2}))
        reply = (
            "**Demo mode** - I'm running without an API key, so this is a canned reply.\n\n"
            f"You said: _{user_text[:300]}_\n\n"
            "Set `OPENAI_API_KEY` (plus `OPENAI_BASE_URL` for Groq/Gemini/OpenRouter) and `AURORA_LLM_BACKEND=openai`, or `ANTHROPIC_API_KEY` and `AURORA_LLM_BACKEND=anthropic`."
        )
        return _FakeStream(Turn.text(reply, chunks=_words(reply), delay_s=0.01))

    @staticmethod
    def _answer_from_tool(msgs: list[dict[str, Any]], result: dict[str, Any]) -> str:
        try:
            data = json.loads(result.get("content") or "{}")
        except (TypeError, json.JSONDecodeError):
            data = {}
        if "iso" in data:
            return f"It's currently **{data['time']}** on {data['date']} in `{data['timezone']}` (UTC{data['utc_offset']})."
        hits = data.get("results") or []
        if not hits:
            return ("I couldn't find that in the Acme Cloud help center. You can reach the support team at "
                    "support@acme-cloud.example - they'll be happy to help.")
        top = hits[0]
        return f"### {top['title']}\n\n{top['content']}\n\n_(Demo mode: answer taken verbatim from the knowledge base.)_"

    async def create(self, **kwargs: Any) -> BetaMessage:
        fmt = (kwargs.get("output_config") or {}).get("format")
        if fmt:
            text = kwargs["messages"][0]["content"]
            text = text if isinstance(text, str) else json.dumps(text)
            m = re.search(r"<first_message>\s*(.*?)\s*</first_message>", text, re.S)
            words = (m.group(1) if m else "New chat").split()[:5]
            return make_message([{"type": "text", "text": json.dumps({"title": " ".join(words) or "New chat"})}])
        return make_message([{"type": "text", "text": "- Demo summary of the earlier conversation."}])


def _words(text: str) -> list[str]:
    return re.findall(r"\S+\s*", text)
