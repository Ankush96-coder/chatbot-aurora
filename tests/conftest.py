from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient

from aurora.api.app import create_app
from aurora.config import PROJECT_ROOT, Settings
from aurora.db import Store
from aurora.demo_llm import ScriptedAnthropic, Turn
from aurora.engine import ChatEngine
from aurora.metrics import Metrics
from aurora.persona import load_persona
from aurora.tools import KnowledgeBase, ToolRegistry

CLIENT_ID = "test-client-0001"
H = {"X-Client-Id": CLIENT_ID}


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = dict(
        llm_backend="anthropic",
        anthropic_api_key="sk-ant-test-key",
        database_path=tmp_path / "test.db",
        persona_path=PROJECT_ROOT / "config" / "persona.yaml",
        knowledge_base_path=PROJECT_ROOT / "config" / "knowledge_base.json",
        log_json=False,
        log_level="WARNING",
        rate_limit_ip_per_minute=1000,
        rate_limit_session_per_minute=1000,
        rate_limit_api_per_minute=1000,
    )
    base.update(overrides)
    return Settings(_env_file=None, **base)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def scripted() -> ScriptedAnthropic:
    return ScriptedAnthropic()


@pytest.fixture
def app_client(settings: Settings, scripted: ScriptedAnthropic):
    app = create_app(settings, client=scripted)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def store(tmp_path: Path) -> Store:
    s = Store(tmp_path / "unit.db")
    yield s
    s.close()


@pytest.fixture
def engine_factory(settings: Settings):
    created: list[Store] = []

    def _make(client: ScriptedAnthropic, **overrides: Any) -> tuple[ChatEngine, Store]:
        s = settings.model_copy(update=overrides) if overrides else settings
        st = Store(s.database_path)
        created.append(st)
        tools = ToolRegistry(KnowledgeBase.from_file(s.knowledge_base_path))
        return ChatEngine(s, st, client, tools, Metrics()), st

    yield _make
    for st in created:
        st.close()


@pytest.fixture
def persona():
    return load_persona(PROJECT_ROOT / "config" / "persona.yaml")


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for chunk in text.replace("\r\n", "\n").split("\n\n"):
        name, data = "message", []
        for line in chunk.split("\n"):
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events


async def collect(agen) -> list[tuple[str, dict[str, Any]]]:
    return [e async for e in agen]


def status_error(cls: type, status: int, message: str = "error") -> Exception:
    req = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    return cls(message, response=httpx2.Response(status, request=req), body=None)


def connection_error() -> Exception:
    return anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))


__all__ = ["H", "CLIENT_ID", "Turn", "parse_sse", "collect", "status_error", "connection_error", "make_settings"]
