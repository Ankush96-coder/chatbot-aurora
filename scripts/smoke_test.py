"""End-to-end smoke test against a running Aurora server.

Usage:  python scripts/smoke_test.py [base_url] [api_key]
Exits non-zero if health, conversation creation or a streamed reply fails.
"""

from __future__ import annotations

import json
import sys
import uuid

import httpx


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    headers = {"X-Client-Id": "smoke-" + uuid.uuid4().hex[:16]}
    if len(sys.argv) > 2:
        headers["X-API-Key"] = sys.argv[2]
    with httpx.Client(base_url=base, headers=headers, timeout=120) as c:
        h = c.get("/health").json()
        print("health:", h)
        cid = c.post("/api/conversations", json={}).raise_for_status().json()["id"]
        print("conversation:", cid)
        event = None
        with c.stream("POST", f"/api/conversations/{cid}/messages", json={"content": "What plans do you offer?"}) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:])
                    if event == "delta":
                        print(data["text"], end="", flush=True)
                    elif event in {"error", "refusal"}:
                        print(f"\n[{event}] {data}")
                        return 1
                    elif event == "done":
                        print(f"\n[done] usage={data['usage']}")
                    elif event == "title":
                        print(f"[title] {data['title']}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
