"""Concurrency gate + in-memory task table (DESIGN.md §8).

`slot()` is an async context manager combining the global and per-key
semaphores; over-limit callers get a 429 immediately. begin/end keep a small
in-flight registry for /healthz and a 15-minute diagnostics window.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator

from .errors import GatewayError


@dataclass
class TaskRecord:
    key_tail: str
    endpoint: str
    kind: str
    started: float = field(default_factory=time.time)
    status: str = "running"
    ended: float | None = None


class TaskMonitor:
    def __init__(self, global_slots: int = 8, per_key_slots: int = 4):
        self._global = asyncio.Semaphore(global_slots)
        self._per_key_limit = per_key_slots
        self._per_key: dict[str, asyncio.Semaphore] = {}
        self._table: dict[str, TaskRecord] = {}

    @asynccontextmanager
    async def slot(self, key: str) -> AsyncIterator[None]:
        per_key = self._per_key.setdefault(key, asyncio.Semaphore(self._per_key_limit))
        if self._global.locked() or per_key.locked():
            raise GatewayError(
                "gateway concurrency limit reached (per-key or global); retry shortly",
                429, err_type="rate_limit_error", retryable=True)
        async with self._global:
            async with per_key:
                yield

    def begin(self, rid: str, key: str, endpoint: str, kind: str) -> None:
        self._table[rid] = TaskRecord(key_tail=key[-6:], endpoint=endpoint, kind=kind)

    def end(self, rid: str, status: str = "done") -> None:
        record = self._table.get(rid)
        if record:
            record.status, record.ended = status, time.time()

    @property
    def active(self) -> int:
        return sum(1 for r in self._table.values() if r.status == "running")

    async def gc_loop(self, interval: float = 60.0, keep_seconds: float = 900.0) -> None:
        while True:
            await asyncio.sleep(interval)
            cutoff = time.time() - keep_seconds
            stale = [rid for rid, r in self._table.items()
                     if r.status != "running" and (r.ended or 0) < cutoff]
            for rid in stale:
                self._table.pop(rid, None)
