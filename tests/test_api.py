"""HTTP API integration tests using FastAPI's TestClient and a scripted fake Anthropic client."""

import json

import pytest
from fastapi.testclient import TestClient

from aurora.api.app import create_app
from aurora.demo_llm import ScriptedAnthropic, Turn
from tests.conftest import CLIENT_ID, H, make_settings, parse_sse

OTHER = {"X-Client-Id": "other-client-99"}


def new_conv(c, headers=H):
    r = c.post("/api/conversations", headers=headers, json={})
    assert r.status_code == 201
    return r.json()["id"]


def chat(c, cid, text, headers=H):
    return c.post(f"/api/conversations/{cid}/messages", headers=headers, json={"content": text})


def test_health_and_config(app_client):
    h = app_client.get("/health").json()
    assert h["status"] == "ok" and h["model"] == "claude-fable-5-1" and h["database"] == "ok"
    assert h["tools"] == ["get_current_time", "search_knowledge_base"]
    cfg = app_client.get("/api/config").json()
    assert cfg["name"] == "Aurora" and cfg["suggestions"] and cfg["auth_required"] is False


def test_index_served_with_csp(app_client):
    r = app_client.get("/")
    assert r.status_code == 200 and "Aurora" in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert app_client.get("/static/js/markdown.js").status_code == 200


def test_request_id_echo_and_generation(app_client):
    r = app_client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"
    r = app_client.get("/health", headers={"X-Request-ID": "bad id with spaces<>"})
    assert r.headers["x-request-id"] != "bad id with spaces<>" and len(r.headers["x-request-id"]) == 32


def test_full_chat_flow_streams_sse(app_client, scripted):
    scripted.turns += [
        Turn.tool("search_knowledge_base", {"query": "plans", "max_results": 2}),
        Turn.text("We have **three** plans.", chunks=["We have ", "**three** plans."]),
    ]
    cid = new_conv(app_client)
    r = chat(app_client, cid, "What plans do you have?")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    kinds = [e[0] for e in events]
    assert kinds[0] == "meta" and kinds[-2:] == ["done", "title"]
    assert "".join(d["text"] for n, d in events if n == "delta") == "We have **three** plans."
    assert [d["status"] for n, d in events if n == "tool"] == ["requested", "running", "done"]

    conv = app_client.get(f"/api/conversations/{cid}", headers=H).json()
    assert conv["title"] == "Test conversation"
    msgs = conv["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["tools"] == ["search_knowledge_base"] and msgs[1]["text"] == "We have **three** plans."
    done = dict(events)["done"]
    assert msgs[1]["id"] == done["message_id"]


def test_conversation_crud_and_owner_isolation(app_client):
    cid = new_conv(app_client)
    assert [c["id"] for c in app_client.get("/api/conversations", headers=H).json()["conversations"]] == [cid]
    assert app_client.get("/api/conversations", headers=OTHER).json()["conversations"] == []
    assert app_client.get(f"/api/conversations/{cid}", headers=OTHER).status_code == 404
    assert app_client.delete(f"/api/conversations/{cid}", headers=OTHER).status_code == 404
    r = app_client.patch(f"/api/conversations/{cid}", headers=H, json={"title": "Renamed"})
    assert r.status_code == 200 and r.json()["title"] == "Renamed"
    assert app_client.delete(f"/api/conversations/{cid}", headers=H).status_code == 204
    assert app_client.get(f"/api/conversations/{cid}", headers=H).status_code == 404


def test_malformed_ids_are_404_not_500(app_client):
    for bad in ["../../etc/passwd", "x" * 40, "'; DROP TABLE conversations; --"]:
        r = app_client.get(f"/api/conversations/{bad}", headers=H)
        assert r.status_code == 404, bad
    assert app_client.post("/api/messages/999999/feedback", headers=H, json={"rating": "up"}).status_code == 404


def test_invalid_client_id(app_client):
    r = app_client.get("/api/conversations", headers={"X-Client-Id": "bad id!"})
    assert r.status_code == 400 and r.json()["error"] == "invalid_client_id"


def test_input_validation(app_client, settings):
    cid = new_conv(app_client)
    r = chat(app_client, cid, "   ")
    assert r.status_code == 422 and r.json()["error"] == "validation_error"
    r = chat(app_client, cid, "x" * (settings.max_input_chars + 1))
    assert r.status_code == 413 and r.json()["error"] == "message_too_long"
    r = app_client.post(f"/api/conversations/{cid}/messages", headers=H, content=b"not json",
                        )
    assert r.status_code == 422


def test_body_size_limit(tmp_path):
    s = make_settings(tmp_path, max_body_bytes=2048, max_input_chars=100_000)
    with TestClient(create_app(s, client=ScriptedAnthropic())) as c:
        cid = new_conv(c)
        r = chat(c, cid, "y" * 5000)
        assert r.status_code == 413 and r.json()["error"] == "payload_too_large"


def test_feedback_flow_and_metrics(app_client, scripted):
    scripted.turns.append(Turn.text("Answer", usage={"input_tokens": 11, "output_tokens": 7,
                                                     "cache_read_input_tokens": 3, "cache_creation_input_tokens": 2}))
    cid = new_conv(app_client)
    done = dict(parse_sse(chat(app_client, cid, "hello").text))["done"]
    mid = done["message_id"]
    r = app_client.post(f"/api/messages/{mid}/feedback", headers=H, json={"rating": "down", "comment": "too short"})
    assert r.status_code == 200
    assert app_client.post(f"/api/messages/{mid}/feedback", headers=H, json={"rating": "meh"}).status_code == 422
    assert app_client.post(f"/api/messages/{mid}/feedback", headers=OTHER, json={"rating": "up"}).status_code == 404
    conv = app_client.get(f"/api/conversations/{cid}", headers=H).json()
    assert conv["messages"][1]["feedback"] == "down"

    m = app_client.get("/metrics").json()
    assert m["feedback"] == {"up": 0, "down": 1}
    assert m["tokens"]["input_tokens"] >= 11 and m["tokens"]["cache_read_input_tokens"] >= 3
    assert m["counters"]["chat_turns_total"] == 1
    prom = app_client.get("/metrics?format=prometheus").text
    assert 'aurora_tokens_total{type="output_tokens"}' in prom and "aurora_feedback_down_total 1" in prom


def test_export_markdown_and_html_are_safe(app_client, scripted):
    scripted.turns.append(Turn.text("Try <script>alert(1)</script> and [x](javascript:alert(1))"))
    cid = new_conv(app_client)
    chat(app_client, cid, "<img src=x onerror=alert(1)>")
    md = app_client.get(f"/api/conversations/{cid}/export?format=md", headers=H)
    assert md.status_code == 200 and "attachment" in md.headers["content-disposition"]
    html = app_client.get(f"/api/conversations/{cid}/export?format=html", headers=H)
    body = html.text
    assert "<script>" not in body and "<img" not in body
    assert 'href="javascript' not in body.lower()  # unsafe link left as inert, escaped text
    assert "&lt;script&gt;" in body and "&lt;img" in body
    assert html.headers["content-security-policy"].startswith("default-src 'none'")
    assert app_client.get(f"/api/conversations/{cid}/export?format=exe", headers=H).status_code == 400


def test_refusal_and_error_events_over_http(app_client, scripted):
    scripted.turns.append(Turn(content=[], stop_reason="refusal", stop_details={"type": "refusal", "category": "bio"}))
    cid = new_conv(app_client)
    events = parse_sse(chat(app_client, cid, "something").text)
    assert events[-1][0] == "refusal" and events[-1][1]["category"] == "bio"
    msgs = app_client.get(f"/api/conversations/{cid}", headers=H).json()["messages"]
    assert [m["role"] for m in msgs] == ["user", "notice"]


def test_unexpected_engine_exception_yields_error_event(app_client, scripted):
    def boom(_kwargs):
        raise RuntimeError("kaboom")

    scripted.turns.append(boom)
    cid = new_conv(app_client)
    events = parse_sse(chat(app_client, cid, "hi").text)
    assert events[-1] == ("error", {"code": "internal_error", "message": "Something went wrong.", "retryable": True})
    # the stream lock was released
    scripted.turns.append(Turn.text("recovered"))
    assert parse_sse(chat(app_client, cid, "again").text)[-2][0] == "done"


def test_concurrent_stream_on_same_conversation_is_409(app_client):
    cid = new_conv(app_client)
    app_client.app.state.aurora.active_streams[cid] = __import__("time").monotonic()
    r = chat(app_client, cid, "hi")
    assert r.status_code == 409 and r.json()["error"] == "conversation_busy"
    assert app_client.delete(f"/api/conversations/{cid}", headers=H).status_code == 409


def test_api_key_auth(tmp_path):
    s = make_settings(tmp_path, api_keys="key-one,key-two")
    with TestClient(create_app(s, client=ScriptedAnthropic())) as c:
        assert c.get("/health").status_code == 200  # health stays public
        assert c.get("/api/config").json()["auth_required"] is True
        r = c.get("/api/conversations", headers=H)
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"
        assert c.get("/api/conversations", headers={**H, "X-API-Key": "wrong"}).status_code == 401
        assert c.get("/api/conversations", headers={**H, "X-API-Key": "key-two"}).status_code == 200
        assert c.get("/api/conversations", headers={**H, "Authorization": "Bearer key-one"}).status_code == 200
        assert c.get("/metrics").status_code == 401
        assert c.get("/metrics", headers={"X-API-Key": "key-one"}).status_code == 200


def test_cors_only_for_configured_origins(tmp_path):
    s = make_settings(tmp_path, cors_origins="https://shop.example.com")
    with TestClient(create_app(s, client=ScriptedAnthropic())) as c:
        ok = c.options("/api/conversations", headers={"Origin": "https://shop.example.com", "Access-Control-Request-Method": "GET"})
        assert ok.headers.get("access-control-allow-origin") == "https://shop.example.com"
        bad = c.options("/api/conversations", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"})
        assert "access-control-allow-origin" not in bad.headers


def test_demo_backend_end_to_end(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    s = make_settings(tmp_path, llm_backend="demo", anthropic_api_key=None)
    with TestClient(create_app(s)) as c:
        assert c.get("/api/config").json()["demo"] is True
        cid = new_conv(c)
        events = parse_sse(chat(c, cid, "What time is it in Tokyo?").text)
        assert any(n == "tool" and d["name"] == "get_current_time" for n, d in events)
        text = "".join(d["text"] for n, d in events if n == "delta")
        assert "Asia/Tokyo" in text
        events = parse_sse(chat(c, cid, "How do I request a refund?").text)
        assert "Refund policy" in "".join(d["text"] for n, d in events if n == "delta")
