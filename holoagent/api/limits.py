"""Per-user request limits for POST /query.

/query blocks for seconds to many minutes and the model server is one shared
machine, so the limits that matter are concurrency, not raw request rate:

  - max_concurrent_per_user: one user cannot occupy the machine by themselves
  - max_concurrent_total:    caps in-flight work (and threadpool threads) overall
  - max_per_minute:          sliding-window rate per user

A rejected request never consumes rate budget. State is IN-PROCESS: with
several API processes/instances each enforces its own limits, so the effective
ceiling is N times higher -- a deployment with more than one replica needs a
shared counter (or a single replica). Documented in docs/DEPLOYMENT.md.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import defaultdict, deque
from typing import Callable, Iterator


class LimitExceeded(Exception):
    def __init__(self, reason: str, retry_after: int):
        super().__init__(reason)
        self.reason = reason
        self.retry_after = retry_after


class RequestLimiter:
    def __init__(
        self,
        max_concurrent_per_user: int = 1,
        max_concurrent_total: int = 4,
        max_per_minute: int = 10,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._per_user = max_concurrent_per_user
        self._total = max_concurrent_total
        self._per_minute = max_per_minute
        self._clock = clock
        self._lock = threading.Lock()
        self._inflight: dict[str, int] = defaultdict(int)
        self._inflight_total = 0
        self._starts: dict[str, deque[float]] = defaultdict(deque)

    def _acquire(self, user_id: str) -> None:
        with self._lock:
            now = self._clock()
            window = self._starts[user_id]
            while window and now - window[0] >= 60:
                window.popleft()

            if self._inflight[user_id] >= self._per_user:
                raise LimitExceeded("you already have a query running; wait for it to finish", retry_after=10)
            if self._inflight_total >= self._total:
                raise LimitExceeded("the service is at capacity; try again shortly", retry_after=15)
            if len(window) >= self._per_minute:
                raise LimitExceeded("too many queries in the last minute", retry_after=max(1, int(60 - (now - window[0])) + 1))

            window.append(now)
            self._inflight[user_id] += 1
            self._inflight_total += 1

    def _release(self, user_id: str) -> None:
        with self._lock:
            self._inflight[user_id] -= 1
            self._inflight_total -= 1

    @contextlib.contextmanager
    def slot(self, user_id: str) -> Iterator[None]:
        """Hold one concurrency slot for the duration of a query; raises LimitExceeded."""
        self._acquire(user_id)
        try:
            yield
        finally:
            self._release(user_id)
