import json

import pytest

from aurora.db import MessageRow
from aurora.persona import PersonaError, load_persona
from aurora.views import display_messages


def test_persona_yaml_loads_and_prompt_is_stable(persona):
    assert persona.name == "Aurora" and len(persona.suggestions) == 4
    p1 = persona.build_system_prompt(True)
    assert p1 == persona.build_system_prompt(True)  # deterministic => cacheable
    assert "search_knowledge_base" in p1 and "Communication style" in p1
    assert "unavailable" in persona.build_system_prompt(False)
    assert len(persona.version) == 12


def test_persona_json_supported(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"name": "Nova", "system_prompt": "You are Nova, a helpful assistant for testing."}))
    assert load_persona(p).name == "Nova"


@pytest.mark.parametrize("content", ["just a string", "name: X\n", "{{{ not yaml"])
def test_persona_invalid(tmp_path, content):
    p = tmp_path / "bad.yaml"
    p.write_text(content)
    with pytest.raises(PersonaError):
        load_persona(p)


def test_persona_missing(tmp_path):
    with pytest.raises(PersonaError):
        load_persona(tmp_path / "nope.yaml")


def _r(i, role, content, kind="chat", turn="t1", feedback=None, stop=None):
    return MessageRow(id=i, conversation_id="c", turn_id=turn, role=role, kind=kind, content=content,
                      stop_reason=stop, model=None, usage=None, created_at=float(i), feedback=feedback)


def test_display_collapses_tool_rounds_into_one_bubble():
    rows = [
        _r(1, "user", [{"type": "text", "text": "time?"}]),
        _r(2, "assistant", [{"type": "thinking", "thinking": "", "signature": "s"},
                            {"type": "tool_use", "id": "a", "name": "get_current_time", "input": {}}], stop="tool_use"),
        _r(3, "user", [{"type": "tool_result", "tool_use_id": "a", "content": "{}"}]),
        _r(4, "assistant", [{"type": "text", "text": "It's noon."}], feedback=1, stop="end_turn"),
        _r(5, "user", [{"type": "text", "text": "bad"}], turn="t2"),
        _r(6, "assistant", {"code": "refusal", "text": "Can't help."}, kind="notice", turn="t2"),
    ]
    out = display_messages(rows)
    assert [m["role"] for m in out] == ["user", "assistant", "user", "notice"]
    assert out[1]["id"] == 4 and out[1]["text"] == "It's noon." and out[1]["tools"] == ["get_current_time"]
    assert out[1]["feedback"] == "up"
    assert out[3]["text"] == "Can't help."
