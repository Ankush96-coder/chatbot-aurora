"""In-memory sliding-window rate limiter (per key), safe for asyncio and threads.

Single-process by design. For multi-replica deployments put a shared limiter
(e.g. Redis or the API gateway) in front; see the deployment notes.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from typing import Callable


class RateLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic, max_keys: int = 100_000):
        if limit < 1:
            raise ValueError("limit must be >= 1")
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._max_keys = max_keys
        self._last_sweep = clock()

    def hit(self, key: str) -> tuple[bool, float]:
        """Record a hit. Returns (allowed, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            self._maybe_sweep(now)
            q = self._hits.setdefault(key, deque())
            cutoff = now - self.window_s
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.limit:
                retry = max(0.0, q[0] + self.window_s - now)
                return False, retry
            q.append(now)
            return True, 0.0

    def _maybe_sweep(self, now: float) -> None:
        if now - self._last_sweep < self.window_s and len(self._hits) < self._max_keys:
            return
        cutoff = now - self.window_s
        for k in [k for k, q in self._hits.items() if not q or q[-1] <= cutoff]:
            del self._hits[k]
        self._last_sweep = now

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def retry_after_header(seconds: float) -> str:
    return str(max(1, math.ceil(seconds)))
