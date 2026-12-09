import json
from datetime import datetime, timezone

import pytest

from aurora.config import PROJECT_ROOT
from aurora.tools import KBEntry, KnowledgeBase, ToolRegistry


@pytest.fixture
def registry():
    kb = KnowledgeBase.from_file(PROJECT_ROOT / "config" / "knowledge_base.json")
    fixed = datetime(2026, 1, 15, 12, 30, tzinfo=timezone.utc)
    return ToolRegistry(kb, now=lambda: fixed)


def test_definitions_are_strict_sorted_and_stable(registry):
    defs = registry.definitions()
    assert [d["name"] for d in defs] == ["get_current_time", "search_knowledge_base"]
    for d in defs:
        assert d["strict"] is True
        assert d["input_schema"]["additionalProperties"] is False
        assert set(d["input_schema"]["required"]) == set(d["input_schema"]["properties"])
    assert json.dumps(defs) == json.dumps(registry.definitions())


@pytest.mark.parametrize(
    "query,expected",
    [
        ("how much does the business plan cost", "plans"),
        ("refund for annual subscription", "refunds"),
        ("enable two-factor authenticator", "2fa"),
        ("forgot my password", "password-reset"),
        ("export all my data as zip", "export"),
    ],
)
def test_kb_search_ranks_relevant_article_first(registry, query, expected):
    assert registry.kb.search(query, 3)[0]["id"] == expected


def test_kb_search_empty_and_nonsense():
    kb = KnowledgeBase([KBEntry(id="a", title="Alpha", content="alpha beta")])
    assert kb.search("", 3) == []
    assert kb.search("zzzz qqqq", 3) == []
    assert KnowledgeBase([]).search("anything", 3) == []


async def test_execute_search_tool(registry):
    out, is_error = await registry.execute("search_knowledge_base", {"query": "refund policy", "max_results": 1})
    data = json.loads(out)
    assert not is_error and len(data["results"]) == 1 and data["results"][0]["id"] == "refunds"


async def test_max_results_is_clamped(registry):
    out, _ = await registry.execute("search_knowledge_base", {"query": "plan storage price support", "max_results": 99})
    assert len(json.loads(out)["results"]) <= 5


async def test_get_current_time_converts_timezone(registry):
    out, is_error = await registry.execute("get_current_time", {"timezone": "Asia/Kolkata"})
    data = json.loads(out)
    assert not is_error
    assert data["time"] == "18:00" and data["utc_offset"] == "+0530"
    assert data["iso"].startswith("2026-01-15T18:00:00")


async def test_invalid_timezone_is_tool_error(registry):
    out, is_error = await registry.execute("get_current_time", {"timezone": "Mars/Olympus"})
    assert is_error and "Unknown timezone" in json.loads(out)["error"]


async def test_path_like_timezone_rejected(registry):
    out, is_error = await registry.execute("get_current_time", {"timezone": "../../etc/passwd"})
    assert is_error


async def test_unknown_tool_and_bad_input(registry):
    out, is_error = await registry.execute("rm_rf", {})
    assert is_error and "Unknown tool" in out
    out, is_error = await registry.execute("search_knowledge_base", {"query": ""})
    assert is_error and "Invalid input" in out
    out, is_error = await registry.execute("search_knowledge_base", "not an object")
    assert is_error
