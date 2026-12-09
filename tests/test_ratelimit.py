from fastapi.testclient import TestClient

from aurora.api.app import create_app
from aurora.demo_llm import ScriptedAnthropic, Turn
from aurora.ratelimit import RateLimiter, retry_after_header
from tests.conftest import H, make_settings, parse_sse


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_sliding_window_allows_then_blocks_then_recovers():
    clock = Clock()
    rl = RateLimiter(3, 60, clock=clock)
    assert [rl.hit("k")[0] for _ in range(3)] == [True, True, True]
    ok, retry = rl.hit("k")
    assert not ok and 59 <= retry <= 60
    assert rl.hit("other")[0]  # keys are independent
    clock.t += 30
    assert not rl.hit("k")[0]
    clock.t += 31
    assert rl.hit("k")[0]


def test_old_keys_are_swept():
    clock = Clock()
    rl = RateLimiter(1, 10, clock=clock)
    for i in range(50):
        rl.hit(f"k{i}")
    clock.t += 11
    rl.hit("fresh")
    assert set(rl._hits) == {"fresh"}


def test_retry_after_header_rounds_up():
    assert retry_after_header(0.2) == "1" and retry_after_header(12.1) == "13"


def _app(tmp_path, turns, **kw):
    return TestClient(create_app(make_settings(tmp_path, **kw), client=ScriptedAnthropic(turns)))


def test_per_session_chat_limit(tmp_path):
    with _app(tmp_path, [Turn.text("a"), Turn.text("b"), Turn.text("c")], rate_limit_session_per_minute=2) as c:
        cid = c.post("/api/conversations", headers=H, json={}).json()["id"]
        for _ in range(2):
            r = c.post(f"/api/conversations/{cid}/messages", headers=H, json={"content": "hi"})
            assert parse_sse(r.text)[-1][0] in {"done", "title"}
        r = c.post(f"/api/conversations/{cid}/messages", headers=H, json={"content": "hi"})
        assert r.status_code == 429 and r.json()["error"] == "rate_limited"
        assert int(r.headers["retry-after"]) >= 1
        # a different conversation is not limited by the session limiter
        cid2 = c.post("/api/conversations", headers=H, json={}).json()["id"]
        assert c.post(f"/api/conversations/{cid2}/messages", headers=H, json={"content": "hi"}).status_code == 200
        assert c.get("/metrics").json()["counters"]["rate_limited_total"] == 1


def test_per_ip_chat_limit_spans_conversations(tmp_path):
    with _app(tmp_path, [Turn.text("a"), Turn.text("b")], rate_limit_ip_per_minute=2) as c:
        ids = [c.post("/api/conversations", headers=H, json={}).json()["id"] for _ in range(3)]
        assert c.post(f"/api/conversations/{ids[0]}/messages", headers=H, json={"content": "x"}).status_code == 200
        assert c.post(f"/api/conversations/{ids[1]}/messages", headers=H, json={"content": "x"}).status_code == 200
        assert c.post(f"/api/conversations/{ids[2]}/messages", headers=H, json={"content": "x"}).status_code == 429


def test_general_api_limit(tmp_path):
    with _app(tmp_path, [], rate_limit_api_per_minute=3) as c:
        codes = [c.get("/api/conversations", headers=H).status_code for _ in range(4)]
        assert codes == [200, 200, 200, 429]
        assert c.get("/health").status_code == 200  # ops endpoints are not API-limited


def test_proxy_header_only_trusted_when_enabled(tmp_path):
    with _app(tmp_path, [], rate_limit_api_per_minute=1, trust_proxy_headers=True) as c:
        assert c.get("/api/conversations", headers={**H, "X-Forwarded-For": "1.1.1.1"}).status_code == 200
        assert c.get("/api/conversations", headers={**H, "X-Forwarded-For": "2.2.2.2"}).status_code == 200
        assert c.get("/api/conversations", headers={**H, "X-Forwarded-For": "1.1.1.1"}).status_code == 429
    with _app(tmp_path, [], rate_limit_api_per_minute=1, trust_proxy_headers=False) as c:
        assert c.get("/api/conversations", headers={**H, "X-Forwarded-For": "1.1.1.1"}).status_code == 200
        assert c.get("/api/conversations", headers={**H, "X-Forwarded-For": "2.2.2.2"}).status_code == 429


def test_rate_limit_can_be_disabled(tmp_path):
    with _app(tmp_path, [], rate_limit_api_per_minute=1, rate_limit_enabled=False) as c:
        assert all(c.get("/api/conversations", headers=H).status_code == 200 for _ in range(5))
