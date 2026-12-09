"""Client-side tools exposed to Claude: knowledge-base search and current time.

Tool definitions are static, sorted by name and use ``strict: true`` with
``additionalProperties: false`` (Claude Fable 5.1 rejects forced ``tool_choice``,
so schema validity comes from strict tool use under ``auto``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger("aurora.tools")

MAX_TOOL_RESULT_CHARS = 8000
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = {
    "a", "an", "the", "and", "or", "to", "of", "in", "on", "for", "is", "are", "do", "does", "i",
    "my", "me", "you", "your", "can", "how", "what", "with", "it", "be", "at", "by", "this", "that",
}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP]


class KBEntry(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    tags: list[str] = Field(default_factory=list)
    content: str = Field(min_length=1, max_length=20_000)


class KnowledgeBase:
    """Tiny in-memory BM25 index over a JSON file of articles."""

    def __init__(self, entries: list[KBEntry]):
        self.entries = entries
        self._docs = [
            _tokens(f"{e.title} {e.title} {' '.join(e.tags)} {' '.join(e.tags)} {e.content}") for e in entries
        ]
        self._tf = [Counter(d) for d in self._docs]
        n = len(self._docs) or 1
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(set(d))
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._avgdl = sum(len(d) for d in self._docs) / n if self._docs else 1.0

    @classmethod
    def from_file(cls, path: Path) -> "KnowledgeBase":
        if not path.is_file():
            log.warning("knowledge base file missing", extra={"path": str(path)})
            return cls([])
        if path.stat().st_size > 5 * 1024 * 1024:
            raise ValueError("knowledge base file too large (max 5 MB)")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("knowledge base must be a JSON array")
        return cls([KBEntry.model_validate(x) for x in raw])

    def search(self, query: str, k: int = 3) -> list[dict[str, Any]]:
        q = _tokens(query)
        if not q or not self.entries:
            return []
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            dl = len(self._docs[i])
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self._idf.get(t, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self._avgdl))
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out = []
        for s, i in scored[:k]:
            e = self.entries[i]
            out.append({"id": e.id, "title": e.title, "score": round(s, 3), "content": e.content})
        return out


class ToolError(Exception):
    """A tool failed in a way the model should see (returned as is_error)."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[[dict[str, Any]], Any]

    def definition(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "strict": True,
        }


class _KBArgs(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    max_results: int = 3


class _TimeArgs(BaseModel):
    timezone: str = Field(min_length=1, max_length=64)


class ToolRegistry:
    def __init__(self, kb: KnowledgeBase, now: Callable[[], datetime] | None = None):
        self.kb = kb
        self._now = now or (lambda: datetime.now(tz=ZoneInfo("UTC")))
        specs = [
            ToolSpec(
                name="get_current_time",
                description=(
                    "Get the current date and time in a given IANA timezone (for example "
                    "'UTC', 'America/New_York', 'Asia/Kolkata', 'Asia/Tokyo'). Use whenever the user "
                    "asks about the current time or date, or when a relative date matters."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "timezone": {"type": "string", "description": "IANA timezone name, e.g. 'Europe/London'. Use 'UTC' if unknown."}
                    },
                    "required": ["timezone"],
                    "additionalProperties": False,
                },
                fn=self._get_current_time,
            ),
            ToolSpec(
                name="search_knowledge_base",
                description=(
                    "Search the Acme Cloud help-center knowledge base. Returns the most relevant "
                    "articles (title and full text). Use before answering any question about plans, "
                    "prices, billing, refunds, security, storage, sharing, integrations, privacy or support."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Natural-language search query."},
                        "max_results": {"type": "integer", "description": "How many articles to return, 1-5. Use 3 by default."},
                    },
                    "required": ["query", "max_results"],
                    "additionalProperties": False,
                },
                fn=self._search_kb,
            ),
        ]
        self._specs = {s.name: s for s in sorted(specs, key=lambda s: s.name)}

    # ---- definitions (stable, deterministic order => cache-friendly) ----
    def definitions(self) -> list[dict[str, Any]]:
        return [s.definition() for s in self._specs.values()]

    @property
    def names(self) -> list[str]:
        return list(self._specs)

    # ---- tool implementations -------------------------------------------
    def _search_kb(self, args: dict[str, Any]) -> dict[str, Any]:
        a = _KBArgs.model_validate(args)
        k = max(1, min(5, a.max_results))
        results = self.kb.search(a.query, k)
        if not results:
            return {"results": [], "note": "No matching knowledge base articles. Tell the user and offer human support."}
        return {"results": results}

    def _get_current_time(self, args: dict[str, Any]) -> dict[str, Any]:
        a = _TimeArgs.model_validate(args)
        try:
            tz = ZoneInfo(a.timezone.strip())
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ToolError(f"Unknown timezone '{a.timezone}'. Use an IANA name such as 'Europe/Paris'.") from exc
        now = self._now().astimezone(tz)
        return {
            "timezone": a.timezone.strip(),
            "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%A, %d %B %Y"),
            "time": now.strftime("%H:%M"),
            "utc_offset": now.strftime("%z"),
        }

    # ---- execution -------------------------------------------------------
    async def execute(self, name: str, args: Any, timeout_s: float = 10.0) -> tuple[str, bool]:
        """Run a tool. Returns (content, is_error). Never raises for tool-level failures."""
        spec = self._specs.get(name)
        if spec is None:
            return json.dumps({"error": f"Unknown tool '{name}'."}), True
        if not isinstance(args, dict):
            return json.dumps({"error": "Tool input must be a JSON object."}), True
        try:
            result = await asyncio.wait_for(asyncio.to_thread(spec.fn, args), timeout=timeout_s)
        except ValidationError as exc:
            msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            return json.dumps({"error": f"Invalid input: {msg}"}), True
        except ToolError as exc:
            return json.dumps({"error": str(exc)}), True
        except asyncio.TimeoutError:
            return json.dumps({"error": "Tool timed out."}), True
        except Exception:  # pragma: no cover - defensive
            log.exception("tool crashed", extra={"tool": name})
            return json.dumps({"error": "Tool failed unexpectedly."}), True
        text = json.dumps(result, ensure_ascii=False)
        if len(text) > MAX_TOOL_RESULT_CHARS:
            text = text[:MAX_TOOL_RESULT_CHARS] + "...[truncated]"
        return text, False
