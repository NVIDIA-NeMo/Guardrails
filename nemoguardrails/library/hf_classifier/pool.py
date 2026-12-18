# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared local inference scheduling, independent of runtime event loops."""

import asyncio
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class BatchPolicy:
    size: int = 1
    wait_seconds: float = 0.002
    max_bytes: int = 4096


@dataclass(eq=False)
class _Request:
    text: str
    function: Callable[[list[str], int], list[Any]]
    policy: BatchPolicy
    size: int
    context: Context
    future: Future[Any] = field(default_factory=Future)
    submitted_at: float = field(default_factory=time.monotonic)
    urgent: bool = False

    @property
    def batchable(self) -> bool:
        return self.policy.size > 1 and self.size <= self.policy.max_bytes

    @property
    def deadline(self) -> float:
        return self.submitted_at + self.policy.wait_seconds


class PipelinePool:
    """Own model slots, a bounded request queue, and their inference threads."""

    def __init__(self, size: int, *, max_queue_size: int = 256) -> None:
        self._available: queue.LifoQueue[int] = queue.LifoQueue(maxsize=size)
        for instance in reversed(range(size)):
            self._available.put_nowait(instance)
        self._executor = ThreadPoolExecutor(max_workers=size, thread_name_prefix="guardrails-local")
        self._max_queue_size = max_queue_size
        self._pending: deque[_Request] = deque()
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._timer_deadline: float | None = None
        self._timer_generation = 0

    def submit(self, text: str, function: Callable[[list[str], int], list[Any]], policy: BatchPolicy) -> Future[Any]:
        size = len(text.encode("utf-8")) if policy.size > 1 else 0
        batchable = policy.size > 1 and size <= policy.max_bytes
        request = _Request(text, function, policy, size, Context() if batchable else copy_context())
        with self._lock:
            if len(self._pending) >= self._max_queue_size and self._available.empty():
                raise asyncio.QueueFull("Local classifier inference queue is full.")
            self._pending.append(request)
            request.future.add_done_callback(lambda done: self._remove_cancelled(request) if done.cancelled() else None)
            self._dispatch(flush=len(self._pending) > self._max_queue_size)
        return request.future

    def flush(self) -> None:
        """Release partial batches for draining without closing a shared pool."""
        with self._lock:
            for request in self._pending:
                request.urgent = True
            self._dispatch()

    def _remove_cancelled(self, request: _Request) -> None:
        with self._lock:
            if request in self._pending:
                self._pending.remove(request)
                self._dispatch()

    def _next_batch(self, *, flush: bool) -> list[_Request]:
        now = time.monotonic()
        for request in self._pending:
            if not request.batchable:
                return [request]
            batch: list[_Request] = []
            total_bytes = 0
            full = False
            for item in self._pending:
                if item.policy != request.policy or not item.batchable:
                    continue
                if total_bytes + item.size > request.policy.max_bytes:
                    full = True
                    break
                batch.append(item)
                total_bytes += item.size
                if len(batch) == request.policy.size or total_bytes == request.policy.max_bytes:
                    full = True
                    break
            if full or flush or request.urgent or request.deadline <= now:
                return batch
        return []

    def _dispatch(self, *, flush: bool = False) -> None:
        while self._pending and not self._available.empty():
            batch = self._next_batch(flush=flush)
            if not batch:
                break
            for item in batch:
                self._pending.remove(item)
            instance = self._available.get_nowait()
            try:
                self._executor.submit(self._execute, batch, instance)
            except Exception as exc:
                self._available.put_nowait(instance)
                for item in batch:
                    if item.future.set_running_or_notify_cancel():
                        item.future.set_exception(exc)
        self._arm_timer()

    def _arm_timer(self) -> None:
        deadline = min((item.deadline for item in self._pending), default=None) if not self._available.empty() else None
        if deadline == self._timer_deadline:
            return
        self._timer_generation += 1
        if self._timer is not None:
            self._timer.cancel()
        self._timer = None
        self._timer_deadline = deadline
        if deadline is not None:
            self._timer = threading.Timer(
                max(0, deadline - time.monotonic()), self._wake, args=(self._timer_generation,)
            )
            self._timer.daemon = True
            try:
                self._timer.start()
            except RuntimeError:
                # A timer failure must not strand callers waiting for an otherwise idle model.
                self._timer = None
                self._timer_deadline = None
                self._dispatch(flush=True)

    def _wake(self, generation: int) -> None:
        with self._lock:
            if generation != self._timer_generation:
                return
            self._timer = None
            self._timer_deadline = None
            self._dispatch()

    def _execute(self, batch: list[_Request], instance: int) -> None:
        running = [item for item in batch if item.future.set_running_or_notify_cancel()]
        results: list[Any] = []
        failure: BaseException | None = None
        try:
            if running:
                first = running[0]
                results = first.context.run(first.function, [item.text for item in running], instance)
                if not isinstance(results, list) or len(results) != len(running):
                    raise RuntimeError("Local classifier batch returned a result count that did not match its input.")
        except BaseException as exc:
            failure = exc
        finally:
            # Caller cancellation must not release a copy while physical inference still runs.
            with self._lock:
                self._available.put_nowait(instance)
                self._dispatch()
        for index, request in enumerate(running):
            if failure is not None:
                request.future.set_exception(failure)
            elif isinstance(results[index], Exception):
                request.future.set_exception(results[index])
            else:
                request.future.set_result(results[index])
