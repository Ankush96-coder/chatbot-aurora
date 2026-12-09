"""Process-local counters exposed at /metrics (JSON or Prometheus text)."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Any

TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.counters: dict[str, int] = defaultdict(int)
        self.tokens: dict[str, int] = {k: 0 for k in TOKEN_FIELDS}
        self.tool_calls: dict[str, int] = defaultdict(int)
        self.http_status: dict[str, int] = defaultdict(int)
        self.active_streams = 0
        self._latency_sum = 0.0
        self._latency_n = 0

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def add_usage(self, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        with self._lock:
            for k in TOKEN_FIELDS:
                self.tokens[k] += int(usage.get(k) or 0)

    def tool(self, name: str) -> None:
        with self._lock:
            self.tool_calls[name] += 1

    def http(self, status: int, duration_s: float) -> None:
        with self._lock:
            self.http_status[f"{status // 100}xx"] += 1
            self.counters["http_requests_total"] += 1
            self._latency_sum += duration_s
            self._latency_n += 1

    def stream_started(self) -> None:
        with self._lock:
            self.active_streams += 1

    def stream_finished(self) -> None:
        with self._lock:
            self.active_streams = max(0, self.active_streams - 1)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "uptime_s": round(time.time() - self.started_at, 1),
                "counters": dict(self.counters),
                "tokens": dict(self.tokens),
                "tool_calls": dict(self.tool_calls),
                "http_status": dict(self.http_status),
                "active_streams": self.active_streams,
                "http_latency_avg_ms": round(1000 * self._latency_sum / self._latency_n, 2) if self._latency_n else 0.0,
            }

    def prometheus(self, extra: dict[str, int] | None = None) -> str:
        s = self.snapshot()
        lines = [
            "# TYPE aurora_uptime_seconds gauge",
            f"aurora_uptime_seconds {s['uptime_s']}",
            "# TYPE aurora_active_streams gauge",
            f"aurora_active_streams {s['active_streams']}",
        ]
        lines.append("# TYPE aurora_events_total counter")
        for k, v in sorted(s["counters"].items()):
            lines.append(f'aurora_events_total{{event="{k}"}} {v}')
        lines.append("# TYPE aurora_tokens_total counter")
        for k, v in sorted(s["tokens"].items()):
            lines.append(f'aurora_tokens_total{{type="{k}"}} {v}')
        lines.append("# TYPE aurora_tool_calls_total counter")
        for k, v in sorted(s["tool_calls"].items()):
            lines.append(f'aurora_tool_calls_total{{tool="{k}"}} {v}')
        lines.append("# TYPE aurora_http_responses_total counter")
        for k, v in sorted(s["http_status"].items()):
            lines.append(f'aurora_http_responses_total{{class="{k}"}} {v}')
        for k, v in sorted((extra or {}).items()):
            lines.append(f"aurora_{k} {v}")
        return "\n".join(lines) + "\n"
