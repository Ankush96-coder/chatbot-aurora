"""Persona loading (YAML or JSON) and system-prompt assembly."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError


class PersonaError(RuntimeError):
    """Raised when the persona file is missing or invalid."""


class Persona(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    company: str = Field(default="", max_length=120)
    tagline: str = Field(default="", max_length=200)
    greeting: str = Field(default="Hi! How can I help?", max_length=2000)
    suggestions: list[str] = Field(default_factory=list, max_length=8)
    system_prompt: str = Field(min_length=20, max_length=50_000)
    style: str = Field(default="", max_length=10_000)

    def build_system_prompt(self, tools_enabled: bool) -> str:
        """Return the frozen system prompt text.

        Deliberately contains no timestamps, ids or other per-request values: the
        prompt is cached and, on Claude Fable 5.1, bound into thinking-block
        signatures, so it must be byte-identical for the life of a conversation.
        """
        parts = [self.system_prompt.strip()]
        if self.style.strip():
            parts.append(self.style.strip())
        if not tools_enabled:
            parts.append(
                "Tools are currently unavailable. If a question needs the knowledge base "
                "or the current time, say you cannot check right now and suggest contacting support."
            )
        return "\n\n".join(parts)

    @property
    def version(self) -> str:
        raw = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:12]


def load_persona(path: Path) -> Persona:
    if not path.is_file():
        raise PersonaError(f"persona file not found: {path}")
    if path.stat().st_size > 256 * 1024:
        raise PersonaError("persona file too large (max 256 KB)")
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise PersonaError(f"cannot parse persona file {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise PersonaError("persona file must contain a mapping/object")
    try:
        return Persona.model_validate(data)
    except ValidationError as exc:
        raise PersonaError(f"invalid persona: {exc}") from exc
