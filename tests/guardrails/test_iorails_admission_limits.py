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

import asyncio
import logging
import re
from unittest.mock import AsyncMock, patch

import pytest

from nemoguardrails import Guardrails
from nemoguardrails.exceptions import (
    ConfigurationError,
    NonStreamingWorkQueueFullError,
    StreamingCapacityExceededError,
)
from nemoguardrails.guardrails.guardrails_types import RailResult
from nemoguardrails.guardrails.iorails import AdmissionLimits, IORails
from nemoguardrails.guardrails.model_runtime import ModelRuntime
from nemoguardrails.rails.llm.config import RailsConfig
from nemoguardrails.types import LLMResponseChunk
from tests.guardrails.async_helpers import saturate_stream_semaphore
from tests.guardrails.test_data import NEMOGUARDS_CONFIG

LIMIT_ENV_VARS = ("IORAILS_MAX_QUEUE", "IORAILS_MAX_WORKERS", "IORAILS_MAX_STREAMS")
LIMIT_MINIMUMS = {"IORAILS_MAX_QUEUE": 0, "IORAILS_MAX_WORKERS": 1, "IORAILS_MAX_STREAMS": 1}

# Bounds a rejection test that would otherwise hang if the request were admitted and waited on its gate.
REJECTION_TIMEOUT = 5

_INPUT_ONLY_CONFIG = {**NEMOGUARDS_CONFIG, "rails": {**NEMOGUARDS_CONFIG["rails"], "output": {"flows": []}}}


@pytest.fixture(autouse=True)
def nvidia_api_key(monkeypatch):
    """Give the Nemoguard test config the API key it loads with."""
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")


def _build_iorails(config: dict = NEMOGUARDS_CONFIG) -> IORails:
    """Build IORails from a test config dict."""
    return IORails(RailsConfig.from_content(config=config))


def _gated_generate(release: asyncio.Event):
    """Build a stand-in for IORails._do_generate that waits for *release*."""

    async def gated_generate(messages, req_id, request_span=None, **kwargs):
        await release.wait()
        return {"role": "assistant", "content": "done"}

    return gated_generate


def _gated_stream(release: asyncio.Event):
    """Build a stand-in for the main model's stream_async that yields one chunk, then waits for *release*."""

    async def gated_stream(messages, **kwargs):
        yield LLMResponseChunk(delta_content="first")
        await release.wait()

    return gated_stream


def test_unset_variables_keep_the_defaults():
    """With no IORAILS_MAX_* variable set, the queue, the workers and the streams each allow 256."""
    assert _build_iorails()._admission_limits == AdmissionLimits(max_queue=256, max_workers=256, max_streams=256)


def test_variables_set_the_queue_workers_and_streams(monkeypatch):
    """IORAILS_MAX_QUEUE, IORAILS_MAX_WORKERS and IORAILS_MAX_STREAMS set the queue size, worker count and stream permits."""
    monkeypatch.setenv("IORAILS_MAX_QUEUE", "7")
    monkeypatch.setenv("IORAILS_MAX_WORKERS", "3")
    monkeypatch.setenv("IORAILS_MAX_STREAMS", "5")
    assert _build_iorails()._admission_limits == AdmissionLimits(max_queue=7, max_workers=3, max_streams=5)


@pytest.mark.asyncio
async def test_burst_fills_idle_workers_before_the_queue(monkeypatch):
    """With IORAILS_MAX_WORKERS=4 and IORAILS_MAX_QUEUE=1, five simultaneous requests are admitted and a sixth is rejected."""
    monkeypatch.setenv("IORAILS_MAX_WORKERS", "4")
    monkeypatch.setenv("IORAILS_MAX_QUEUE", "1")
    release = asyncio.Event()
    async with _build_iorails() as iorails:
        iorails._do_generate = _gated_generate(release)
        tasks = [
            asyncio.create_task(iorails.generate_async(messages=[{"role": "user", "content": f"m{i}"}]))
            for i in range(6)
        ]
        try:
            with pytest.raises(NonStreamingWorkQueueFullError):
                await asyncio.wait_for(tasks[5], REJECTION_TIMEOUT)
            assert [task.done() for task in tasks[:5]] == [False] * 5
        finally:
            release.set()
        assert len(await asyncio.gather(*tasks[:5])) == 5


@pytest.mark.asyncio
async def test_zero_queue_rejects_once_every_worker_is_busy(monkeypatch):
    """IORAILS_MAX_QUEUE=0 admits one request per worker and rejects the next instead of queueing it."""
    monkeypatch.setenv("IORAILS_MAX_WORKERS", "2")
    monkeypatch.setenv("IORAILS_MAX_QUEUE", "0")
    release = asyncio.Event()
    async with _build_iorails() as iorails:
        iorails._do_generate = _gated_generate(release)
        tasks = [
            asyncio.create_task(iorails.generate_async(messages=[{"role": "user", "content": f"m{i}"}]))
            for i in range(3)
        ]
        try:
            with pytest.raises(NonStreamingWorkQueueFullError):
                await asyncio.wait_for(tasks[2], REJECTION_TIMEOUT)
            assert [task.done() for task in tasks[:2]] == [False, False]
        finally:
            release.set()
        assert len(await asyncio.gather(*tasks[:2])) == 2


@pytest.mark.asyncio
async def test_streams_past_the_limit_are_rejected(monkeypatch):
    """With IORAILS_MAX_STREAMS=2, two open streams are served and a third is rejected."""
    monkeypatch.setenv("IORAILS_MAX_STREAMS", "2")
    release = asyncio.Event()
    async with _build_iorails(_INPUT_ONLY_CONFIG) as iorails:
        iorails.rails_manager.is_input_safe = AsyncMock(return_value=RailResult.allow())
        iorails.engine_registry.llms["main"].wrapped_model.stream_async = _gated_stream(release)
        streams = [iorails.stream_async(messages=[{"role": "user", "content": f"m{i}"}]) for i in range(3)]
        try:
            assert [await asyncio.wait_for(anext(stream), REJECTION_TIMEOUT) for stream in streams[:2]] == [
                "first",
                "first",
            ]
            with pytest.raises(StreamingCapacityExceededError, match="Streaming concurrency limit of 2 reached"):
                await asyncio.wait_for(anext(streams[2]), REJECTION_TIMEOUT)
        finally:
            release.set()
            for stream in streams[:2]:
                await stream.aclose()


@pytest.mark.parametrize("env_var", LIMIT_ENV_VARS)
@pytest.mark.parametrize("raw_value", ["", "   "])
def test_empty_variable_warns_and_keeps_the_default(monkeypatch, caplog, env_var, raw_value):
    """An empty or blank IORAILS_MAX_* variable logs one warning naming it and keeps the default of 256."""
    monkeypatch.setenv(env_var, raw_value)
    with caplog.at_level(logging.WARNING, logger=IORails.__module__):
        iorails = _build_iorails()
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [record.getMessage() for record in warnings] == [
        f"{env_var} is set but empty, so IORails uses the default of 256"
    ]
    assert iorails._admission_limits == AdmissionLimits(max_queue=256, max_workers=256, max_streams=256)


@pytest.mark.parametrize("env_var", LIMIT_ENV_VARS)
@pytest.mark.parametrize("raw_value", ["abc", "1.5", "-5"])
def test_invalid_variable_raises_when_iorails_is_built(monkeypatch, env_var, raw_value):
    """A value that isn't an integer at or above the variable's minimum raises ConfigurationError naming the variable."""
    monkeypatch.setenv(env_var, raw_value)
    expected = f"{env_var} must be an integer of at least {LIMIT_MINIMUMS[env_var]}"
    with pytest.raises(ConfigurationError, match=f"^{re.escape(expected)}$"):
        _build_iorails()


def test_invalid_variable_logs_its_value_but_keeps_it_out_of_the_error(monkeypatch, caplog):
    """An invalid value appears in one ERROR log naming the variable, and not in the raised ConfigurationError."""
    monkeypatch.setenv("IORAILS_MAX_QUEUE", "private-value")
    with caplog.at_level(logging.ERROR, logger=IORails.__module__):
        with pytest.raises(ConfigurationError) as raised:
            _build_iorails()
    assert "private-value" not in str(raised.value)
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR] == [
        "IORAILS_MAX_QUEUE is set to 'private-value', which is not an integer of at least 0"
    ]


@pytest.mark.parametrize("env_var", ["IORAILS_MAX_WORKERS", "IORAILS_MAX_STREAMS"])
def test_zero_workers_or_streams_raises(monkeypatch, env_var):
    """Zero workers or zero streams raises ConfigurationError naming the variable."""
    monkeypatch.setenv(env_var, "0")
    with pytest.raises(ConfigurationError, match=f"^{re.escape(f'{env_var} must be an integer of at least 1')}$"):
        _build_iorails()


def test_invalid_variable_raises_before_iorails_builds_its_engines(monkeypatch):
    """An invalid IORAILS_MAX_* value raises before IORails builds its model runtime."""
    monkeypatch.setenv("IORAILS_MAX_STREAMS", "abc")
    with patch("nemoguardrails.guardrails.iorails.ModelRuntime", wraps=ModelRuntime) as model_runtime:
        with pytest.raises(ConfigurationError, match="IORAILS_MAX_STREAMS must be an integer of at least 1"):
            _build_iorails()
    model_runtime.assert_not_called()


def test_invalid_variable_raises_through_guardrails(monkeypatch):
    """Guardrails raises on an invalid IORAILS_MAX_* value instead of falling back to LLMRails."""
    monkeypatch.setenv("IORAILS_MAX_WORKERS", "0")
    with pytest.raises(ConfigurationError, match="IORAILS_MAX_WORKERS must be an integer of at least 1"):
        Guardrails(RailsConfig.from_content(config=NEMOGUARDS_CONFIG))


@pytest.mark.asyncio
async def test_start_logs_the_limits_once(monkeypatch, caplog):
    """Starting IORails logs one INFO line with the value of each IORAILS_MAX_* variable, and a repeat start() adds none."""
    monkeypatch.setenv("IORAILS_MAX_QUEUE", "7")
    monkeypatch.setenv("IORAILS_MAX_WORKERS", "3")
    iorails = _build_iorails()
    with caplog.at_level(logging.INFO, logger=IORails.__module__):
        async with iorails:
            await iorails.start()
    started = [message for message in caplog.messages if message.startswith("IORails started")]
    assert started == [
        "IORails started with admission limits IORAILS_MAX_QUEUE=7 IORAILS_MAX_WORKERS=3 IORAILS_MAX_STREAMS=256"
    ]


@pytest.mark.asyncio
async def test_stream_rejection_reports_the_configured_limit(monkeypatch):
    """A stream rejected at capacity reports the IORAILS_MAX_STREAMS limit, not the default."""
    monkeypatch.setenv("IORAILS_MAX_STREAMS", "3")
    async with _build_iorails(_INPUT_ONLY_CONFIG) as iorails:
        saturate_stream_semaphore(iorails)
        with pytest.raises(StreamingCapacityExceededError, match="Streaming concurrency limit of 3 reached"):
            await anext(iorails.stream_async(messages=[{"role": "user", "content": "hi"}]))
