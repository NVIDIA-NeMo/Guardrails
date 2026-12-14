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

"""Bounded local inference owned by an IORails runtime."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context, copy_context
from dataclasses import dataclass, field
from typing import Any, TypeVar

from nemoguardrails.guardrails.async_work_queue import AsyncWorkQueue

T = TypeVar("T")


@dataclass(slots=True)
class _BatchItem:
    value: Any
    size: int
    future: asyncio.Future[Any]
    function: Callable[[list[Any]], list[Any]]


@dataclass(slots=True)
class _BatchBucket:
    items: list[_BatchItem] = field(default_factory=list)
    total_bytes: int = 0
    timer: asyncio.Task[None] | None = None


class LocalExecution:
    """Keep blocking inference and lock waiters out of the default executor.

    Resources are allocated on first use. Closing admission precedes draining;
    cancellation of a caller never releases a worker running physical inference.
    """

    def __init__(self, *, max_queue_size: int, max_concurrency: int = 1) -> None:
        if max_queue_size < 1 or max_concurrency < 1:
            raise ValueError("Local execution requires positive queue and concurrency limits.")
        self._max_queue_size = max_queue_size
        self._max_concurrency = max_concurrency
        self._queue: AsyncWorkQueue[Any] | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._accepting = False
        self._shutdown_task: asyncio.Task[None] | None = None
        self._batches: dict[str, _BatchBucket] = {}
        self._batch_tasks: set[asyncio.Task[None]] = set()
        self._pending_batch_items = 0

    async def start(self) -> None:
        if self._shutdown_task is not None:
            await self.stop()
        if self._loop is not None and self._loop is not asyncio.get_running_loop():
            raise RuntimeError("Local execution belongs to another event loop.")
        self._loop = asyncio.get_running_loop()
        self._accepting = True

    async def run(self, function: Callable[[], T]) -> T:
        return await self._run(function)

    async def _run(self, function: Callable[[], T], *, allow_shutdown: bool = False) -> T:
        if not self._accepting and not allow_shutdown:
            raise RuntimeError("Local execution is not accepting work.")
        if self._loop is not asyncio.get_running_loop():
            raise RuntimeError("Local execution belongs to another event loop.")
        if self._queue is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self._max_concurrency, thread_name_prefix="guardrails-local"
            )
            self._queue = AsyncWorkQueue(
                "iorails_local_queue", self._max_queue_size, self._max_concurrency, reject_on_full=True
            )
        return await self._queue.submit(self._execute, copy_context(), function)

    async def run_batched(
        self,
        batch_key: str,
        value: Any,
        function: Callable[[list[Any]], list[Any]],
        *,
        item_size: int,
        max_batch_size: int,
        max_batch_bytes: int,
        wait_seconds: float,
    ) -> Any:
        """Coalesce small compatible inputs before running bounded local inference."""
        if item_size < 0 or min(max_batch_size, max_batch_bytes) < 1 or wait_seconds < 0:
            raise ValueError("Batch sizes and byte limits must be positive; wait must be non-negative.")
        if not self._accepting:
            raise RuntimeError("Local execution is not accepting work.")
        if self._loop is not asyncio.get_running_loop():
            raise RuntimeError("Local execution belongs to another event loop.")
        if max_batch_size == 1 or item_size > max_batch_bytes:
            result = await self.run(lambda: function([value]))
            if len(result) != 1:
                raise RuntimeError("Batched local inference returned a result count that did not match its input.")
            return result[0]

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        item = _BatchItem(value, item_size, future, function)
        bucket = self._batches.get(batch_key)
        if bucket is not None and (
            len(bucket.items) >= max_batch_size or bucket.total_bytes + item_size > max_batch_bytes
        ):
            self._dispatch_batch(batch_key)
            bucket = None
        if bucket is None:
            bucket = _BatchBucket()
            self._batches[batch_key] = bucket
            bucket.timer = asyncio.create_task(self._flush_batch_after(batch_key, wait_seconds))
        if self._pending_batch_items >= self._max_queue_size:
            if not bucket.items:
                self._dispatch_batch(batch_key)
            raise asyncio.QueueFull
        bucket.items.append(item)
        bucket.total_bytes += item_size
        self._pending_batch_items += 1
        future.add_done_callback(lambda completed: self._discard_cancelled_batch_item(batch_key, item))
        if len(bucket.items) >= max_batch_size:
            self._dispatch_batch(batch_key)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            future.cancel()
            raise

    def _discard_cancelled_batch_item(self, batch_key: str, item: _BatchItem) -> None:
        if not item.future.cancelled():
            return
        bucket = self._batches.get(batch_key)
        if bucket is None:
            return
        for index, queued in enumerate(bucket.items):
            if queued is item:
                del bucket.items[index]
                bucket.total_bytes -= item.size
                self._pending_batch_items -= 1
                if not bucket.items:
                    self._batches.pop(batch_key, None)
                    if bucket.timer is not None:
                        bucket.timer.cancel()
                return

    async def _flush_batch_after(self, batch_key: str, wait_seconds: float) -> None:
        try:
            await asyncio.sleep(wait_seconds)
        except asyncio.CancelledError:
            return
        self._dispatch_batch(batch_key)

    def _dispatch_batch(self, batch_key: str) -> None:
        bucket = self._batches.pop(batch_key, None)
        if bucket is None:
            return
        if bucket.timer is not None and bucket.timer is not asyncio.current_task():
            bucket.timer.cancel()
        items = [item for item in bucket.items if not item.future.cancelled()]
        self._pending_batch_items -= len(bucket.items) - len(items)
        if not items:
            return
        task = asyncio.create_task(self._execute_batch(items))
        self._batch_tasks.add(task)
        task.add_done_callback(self._batch_tasks.discard)

    async def _execute_batch(self, items: list[_BatchItem]) -> None:
        first = items[0]

        def execute() -> list[Any]:
            return Context().run(first.function, [item.value for item in items])

        try:
            results = await self._run(execute, allow_shutdown=True)
            if not isinstance(results, list) or len(results) != len(items):
                raise RuntimeError("Batched local inference returned a result count that did not match its input.")
            for item, result in zip(items, results):
                if not item.future.done():
                    if isinstance(result, Exception):
                        item.future.set_exception(result)
                    else:
                        item.future.set_result(result)
        except BaseException as exc:
            for item in items:
                if not item.future.done():
                    item.future.set_exception(exc)
        finally:
            self._pending_batch_items -= len(items)

    async def _execute(self, context: Context, function: Callable[[], T]) -> T:
        assert self._executor is not None
        # The queue owns this coroutine. Caller cancellation cancels only the
        # result future; the worker stays busy until the thread finishes.
        return await asyncio.get_running_loop().run_in_executor(self._executor, context.run, function)

    async def stop(self) -> None:
        if self._loop is not None and self._loop is not asyncio.get_running_loop():
            raise RuntimeError("Local execution belongs to another event loop.")
        self._accepting = False
        if self._loop is None:
            return
        if self._shutdown_task is None or self._shutdown_task.done():
            self._shutdown_task = asyncio.create_task(self._shutdown())
        # Keep cleanup alive and retryable when the owner's stop is cancelled.
        await asyncio.shield(self._shutdown_task)
        self._shutdown_task = None
        self._loop = None

    async def _shutdown(self) -> None:
        for batch_key in list(self._batches):
            self._dispatch_batch(batch_key)
        if self._batch_tasks:
            await asyncio.gather(*tuple(self._batch_tasks), return_exceptions=True)
        if self._queue is not None:
            await self._queue.stop()
            self._queue = None
        if self._executor is not None:
            await asyncio.to_thread(self._executor.shutdown, wait=True)
            self._executor = None
