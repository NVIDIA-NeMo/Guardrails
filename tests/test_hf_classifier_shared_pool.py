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

"""Shared scheduling preserves ownership, cancellation, and per-request results."""

import asyncio
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar

import pytest

from nemoguardrails.guardrails.local_execution import LocalExecution
from nemoguardrails.library.hf_classifier.pool import BatchPolicy, PipelinePool
from tests.guardrails.async_helpers import wait_until


@pytest.fixture
def pools():
    created = []

    def create(size=1, **kwargs):
        pool = PipelinePool(size, **kwargs)
        created.append(pool)
        return pool

    yield create
    for pool in created:
        pool.flush()
        pool._executor.shutdown(wait=True, cancel_futures=True)


def submit(pool, text, calls, policy=BatchPolicy(size=4, wait_seconds=1)):
    def infer(texts, instance):
        calls.append(texts)
        return texts

    return pool.submit(text, infer, policy)


@pytest.mark.asyncio
async def test_full_batch_returns_individual_results(pools):
    pool, calls = pools(), []
    texts = ["safe1", "toxic", "safe2", "safe3"]
    jobs = [submit(pool, text, calls) for text in texts]
    assert await asyncio.wait_for(asyncio.gather(*(asyncio.wrap_future(job) for job in jobs)), 2) == texts
    assert calls == [texts]
    assert pool._timer is None


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1, 2, 3])
async def test_partial_batch_timer_flushes_without_more_requests(pools, count):
    pool, calls = pools(), []
    texts = [f"text{index}" for index in range(count)]
    jobs = [submit(pool, text, calls, BatchPolicy(size=4, wait_seconds=0.01)) for text in texts]
    assert await asyncio.wait_for(asyncio.gather(*(asyncio.wrap_future(job) for job in jobs)), 2) == texts
    assert calls == [texts]


@pytest.mark.asyncio
async def test_utf8_budget_and_oversized_bypass(pools):
    pool, calls = pools(), []
    policy = BatchPolicy(size=4, max_bytes=5, wait_seconds=30)
    first = submit(pool, "é", calls, policy)
    second = submit(pool, "éé", calls, policy)
    assert await asyncio.wait_for(asyncio.wrap_future(first), 1) == "é"
    assert await asyncio.wait_for(asyncio.wrap_future(submit(pool, "oversized", calls, policy)), 1) == "oversized"
    assert calls == [["é"], ["oversized"]]
    pool.flush()
    assert await asyncio.wrap_future(second) == "éé"
    assert calls[-1] == ["éé"]


@pytest.mark.asyncio
async def test_different_policies_do_not_mix_but_share_model_capacity(pools):
    pool, calls = pools(), []
    first = submit(pool, "a", calls, BatchPolicy(size=2, wait_seconds=30))
    second = submit(pool, "b", calls, BatchPolicy(size=3, wait_seconds=30))
    third = submit(pool, "c", calls, BatchPolicy(size=2, wait_seconds=30))
    assert await asyncio.gather(asyncio.wrap_future(first), asyncio.wrap_future(third)) == ["a", "c"]
    assert calls == [["a", "c"]]
    pool.flush()
    assert await asyncio.wrap_future(second) == "b"
    assert calls == [["a", "c"], ["b"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_count", [1, 2])
async def test_queued_cancellation_skips_inference_and_recovers_capacity(pools, cancel_count):
    pool, calls = pools(max_queue_size=2), []
    entered, release = threading.Event(), threading.Event()

    def block(texts, instance):
        entered.set()
        assert release.wait(5)
        return texts

    running = pool.submit("running", block, BatchPolicy())
    jobs = []
    try:
        await wait_until(entered.is_set)
        jobs = [submit(pool, text, calls, BatchPolicy(size=2, wait_seconds=0)) for text in ("first", "second")]
        with pytest.raises(asyncio.QueueFull):
            submit(pool, "overflow", calls)
        for job in jobs[:cancel_count]:
            assert job.cancel()
        assert len(pool._pending) == 2 - cancel_count
        accepted = submit(pool, "accepted", calls, BatchPolicy())
        release.set()
        assert await asyncio.wrap_future(accepted) == "accepted"
        await asyncio.gather(*(asyncio.wrap_future(job) for job in [running, *jobs]), return_exceptions=True)
        assert not any(text in ("first", "second")[:cancel_count] for batch in calls for text in batch)
    finally:
        release.set()
        await asyncio.wrap_future(running)


@pytest.mark.asyncio
async def test_cancel_after_dispatch_before_worker_start_skips_cancelled_member(pools, monkeypatch):
    pool, calls, dispatched = pools(), [], []

    def defer(function, *args):
        dispatched.append((function, args))
        return Future()

    monkeypatch.setattr(pool._executor, "submit", defer)
    policy = BatchPolicy(size=2, wait_seconds=30)
    first, second = [submit(pool, text, calls, policy) for text in ("cancelled", "kept")]
    assert first.cancel()
    assert pool._available.qsize() == 0
    function, args = dispatched.pop()
    function(*args)
    assert await asyncio.wrap_future(second) == "kept"
    assert calls == [["kept"]]
    assert pool._available.qsize() == 1


@pytest.mark.asyncio
async def test_running_cancellation_does_not_release_slot_or_block_default_executor(pools, monkeypatch):
    pool, calls = pools(), []
    entered, release = threading.Event(), threading.Event()

    def block(texts, instance):
        entered.set()
        assert release.wait(5)
        return texts

    with ThreadPoolExecutor(max_workers=1) as default:
        monkeypatch.setattr(asyncio.get_running_loop(), "_default_executor", default)
        future = pool.submit("running", block, BatchPolicy())
        wrapped = asyncio.wrap_future(future)
        try:
            await wait_until(entered.is_set)
            wrapped.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wrapped
            assert future.running()
            assert pool._available.qsize() == 0
            waiting = submit(pool, "waiting", calls, BatchPolicy())
            assert await asyncio.wait_for(asyncio.to_thread(lambda: "free"), 1) == "free"
            assert not waiting.done()
            release.set()
            assert await asyncio.wrap_future(waiting) == "waiting"
        finally:
            release.set()
            await asyncio.wrap_future(future)


@pytest.mark.asyncio
async def test_idle_queue_pressure_flushes_instead_of_exceeding_bound(pools):
    pool, calls = pools(max_queue_size=1), []
    policy = BatchPolicy(size=4, wait_seconds=30)
    first, second = [submit(pool, text, calls, policy) for text in ("one", "two")]
    assert await asyncio.wait_for(asyncio.gather(asyncio.wrap_future(first), asyncio.wrap_future(second)), 1) == [
        "one",
        "two",
    ]
    assert calls == [["one", "two"]]


@pytest.mark.asyncio
async def test_owner_shutdown_flushes_partial_batch_and_leaves_shared_pool_open(pools):
    pool, calls = pools(), []
    owner = LocalExecution(max_queue_size=8)
    await owner.start()
    job = asyncio.create_task(
        owner.submit(lambda: submit(pool, "owned", calls, BatchPolicy(size=4, wait_seconds=30)), flush=pool.flush)
    )
    await wait_until(lambda: len(pool._pending) == 1)
    await asyncio.wait_for(owner.stop(), 1)
    assert await job == "owned"
    assert owner._executor is None
    assert await asyncio.wrap_future(submit(pool, "other owner", calls, BatchPolicy())) == "other owner"
    with pytest.raises(RuntimeError, match="not accepting"):
        await owner.submit(lambda: submit(pool, "closed", calls), flush=pool.flush)


@pytest.mark.asyncio
async def test_scalar_context_is_preserved_and_batch_context_is_neutral(pools):
    pool = pools()
    context = ContextVar("shared_pool_context", default="neutral")

    def infer(texts, instance):
        return [context.get()] * len(texts)

    token = context.set("request")
    try:
        assert await asyncio.wrap_future(pool.submit("scalar", infer, BatchPolicy())) == "request"
        jobs = [pool.submit(text, infer, BatchPolicy(size=2, wait_seconds=30)) for text in ("one", "two")]
        assert await asyncio.gather(*(asyncio.wrap_future(job) for job in jobs)) == ["neutral", "neutral"]
        assert context.get() == "request"
    finally:
        context.reset(token)


def test_shared_batch_across_separate_event_loops(pools):
    pool, calls = pools(), []

    def run(text):
        async def call():
            return await asyncio.wrap_future(submit(pool, text, calls, BatchPolicy(size=2, wait_seconds=30)))

        return asyncio.run(call())

    with ThreadPoolExecutor(max_workers=2) as threads:
        jobs = [threads.submit(run, text) for text in ("one", "two")]
        assert [job.result(timeout=5) for job in jobs] == ["one", "two"]
    assert len(calls) == 1
    assert set(calls[0]) == {"one", "two"}


@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", [False, True])
async def test_batch_failure_releases_model_slot(pools, malformed):
    pool, calls = pools(), []

    def fail(texts, instance):
        if malformed:
            return []
        raise ValueError("inference failed")

    jobs = [pool.submit(text, fail, BatchPolicy(size=2, wait_seconds=30)) for text in ("one", "two")]
    results = await asyncio.gather(*(asyncio.wrap_future(job) for job in jobs), return_exceptions=True)
    assert all(isinstance(result, (RuntimeError, ValueError)) for result in results)
    assert await asyncio.wrap_future(submit(pool, "recovered", calls, BatchPolicy())) == "recovered"


@pytest.mark.asyncio
async def test_executor_submission_failure_handles_concurrent_cancellation(pools, monkeypatch):
    pool, calls = pools(), []
    first = submit(pool, "first", calls, BatchPolicy(size=2, wait_seconds=30))

    def fail(*args):
        first.cancel()
        raise RuntimeError("executor unavailable")

    monkeypatch.setattr(pool._executor, "submit", fail)
    second = submit(pool, "second", calls, BatchPolicy(size=2, wait_seconds=30))
    with pytest.raises(RuntimeError, match="executor unavailable"):
        await asyncio.wrap_future(second)
    assert first.cancelled()
    assert pool._available.qsize() == 1


@pytest.mark.asyncio
async def test_timer_failure_flushes_instead_of_stranding_requests(pools, monkeypatch):
    def fail(self):
        raise RuntimeError("timer unavailable")

    monkeypatch.setattr(threading.Timer, "start", fail)
    pool, calls = pools(), []
    assert await asyncio.wrap_future(submit(pool, "text", calls)) == "text"


@pytest.mark.asyncio
async def test_owner_drains_cancelled_running_submission_when_stop_is_retried(pools):
    pool = pools()
    owner = LocalExecution(max_queue_size=1)
    await owner.start()
    entered, release = threading.Event(), threading.Event()

    def block(texts, instance):
        entered.set()
        assert release.wait(5)
        return texts

    job = asyncio.create_task(owner.submit(lambda: pool.submit("text", block, BatchPolicy()), flush=pool.flush))
    try:
        await wait_until(entered.is_set)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert len(owner._submissions) == 1
        stopping = asyncio.create_task(owner.stop())
        await wait_until(lambda: not owner._accepting)
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping
        assert pool._available.qsize() == 0
        release.set()
        await owner.stop()
        assert not owner._submissions
        assert pool._available.qsize() == 1
        await owner.start()
        assert (
            await owner.submit(
                lambda: pool.submit("restarted", lambda texts, _: texts, BatchPolicy()), flush=pool.flush
            )
            == "restarted"
        )
    finally:
        release.set()
        await owner.stop()


@pytest.mark.asyncio
async def test_owner_rejects_shared_submissions_from_another_loop(pools):
    pool, calls = pools(), []
    owner = LocalExecution(max_queue_size=1)
    await owner.start()

    def another_loop():
        async def call():
            with pytest.raises(RuntimeError, match="another event loop"):
                await owner.submit(lambda: submit(pool, "text", calls), flush=pool.flush)

        asyncio.run(call())

    try:
        await asyncio.to_thread(another_loop)
        assert calls == []
        assert not pool._pending
    finally:
        await owner.stop()


@pytest.mark.asyncio
async def test_idle_owner_shutdown_does_not_flush_another_owners_partial_batch(pools):
    pool, calls = pools(), []
    first, second = [LocalExecution(max_queue_size=4) for _ in range(2)]
    await first.start()
    await second.start()
    assert await first.submit(lambda: submit(pool, "finished", calls, BatchPolicy()), flush=pool.flush) == "finished"
    await wait_until(lambda: not first._submissions)
    waiting = asyncio.create_task(
        second.submit(lambda: submit(pool, "waiting", calls, BatchPolicy(size=4, wait_seconds=30)), flush=pool.flush)
    )
    try:
        await wait_until(lambda: len(pool._pending) == 1)
        await first.stop()
        assert len(pool._pending) == 1
        assert not waiting.done()
        await asyncio.wait_for(second.stop(), 1)
        assert await waiting == "waiting"
    finally:
        await first.stop()
        await second.stop()
