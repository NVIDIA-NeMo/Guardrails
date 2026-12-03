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

import logging
import re
from unittest.mock import patch

import pytest

from nemoguardrails import Guardrails
from nemoguardrails.exceptions import ConfigurationError, StreamingCapacityExceededError
from nemoguardrails.guardrails.engine_registry import EngineRegistry
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.rails.llm.config import RailsConfig
from tests.guardrails.async_helpers import saturate_stream_semaphore
from tests.guardrails.test_data import NEMOGUARDS_CONFIG

LIMIT_ENV_VARS = ("IORAILS_MAX_QUEUE", "IORAILS_MAX_WORKERS", "IORAILS_MAX_STREAMS")

_INPUT_ONLY_CONFIG = {**NEMOGUARDS_CONFIG, "rails": {**NEMOGUARDS_CONFIG["rails"], "output": {"flows": []}}}


@pytest.fixture(autouse=True)
def nvidia_api_key(monkeypatch):
    """Give the Nemoguard test config the API key it loads with."""
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")


def _build_iorails(config: dict = NEMOGUARDS_CONFIG) -> IORails:
    """Build IORails from a test config dict."""
    return IORails(RailsConfig.from_content(config=config))


def _effective_limits(iorails: IORails) -> tuple[int, int, int]:
    """Return the queue size, worker count and stream permits a started IORails enforces."""
    queue = iorails._generate_async_queue
    return queue._queue.maxsize, len(queue._workers), iorails._stream_semaphore._value


@pytest.mark.asyncio
async def test_unset_variables_keep_the_defaults():
    """With no IORAILS_MAX_* variable set, the queue, the workers and the streams each allow 256."""
    async with _build_iorails() as iorails:
        assert _effective_limits(iorails) == (256, 256, 256)


@pytest.mark.asyncio
async def test_variables_set_the_queue_workers_and_streams(monkeypatch):
    """IORAILS_MAX_QUEUE, IORAILS_MAX_WORKERS and IORAILS_MAX_STREAMS set the queue size, worker count and stream permits."""
    monkeypatch.setenv("IORAILS_MAX_QUEUE", "7")
    monkeypatch.setenv("IORAILS_MAX_WORKERS", "3")
    monkeypatch.setenv("IORAILS_MAX_STREAMS", "5")
    async with _build_iorails() as iorails:
        assert _effective_limits(iorails) == (7, 3, 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("env_var", LIMIT_ENV_VARS)
@pytest.mark.parametrize("raw_value", ["", "   "])
async def test_empty_variable_warns_and_keeps_the_default(monkeypatch, caplog, env_var, raw_value):
    """An empty or blank IORAILS_MAX_* variable logs one warning naming it and keeps the default of 256."""
    monkeypatch.setenv(env_var, raw_value)
    with caplog.at_level(logging.WARNING, logger=IORails.__module__):
        iorails = _build_iorails()
    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [record.getMessage() for record in warnings] == [
        f"{env_var} is set but empty, so IORails uses the default of 256"
    ]
    async with iorails:
        assert _effective_limits(iorails) == (256, 256, 256)


@pytest.mark.parametrize("env_var", LIMIT_ENV_VARS)
@pytest.mark.parametrize("raw_value", ["abc", "1.5", "0", "-5"])
def test_invalid_variable_raises_when_iorails_is_built(monkeypatch, env_var, raw_value):
    """A value that isn't a positive integer raises ConfigurationError naming the variable and the value."""
    monkeypatch.setenv(env_var, raw_value)
    with pytest.raises(ConfigurationError, match=re.escape(f"{env_var} must be a positive integer, got {raw_value!r}")):
        _build_iorails()


def test_invalid_variable_raises_before_iorails_builds_its_engines(monkeypatch):
    """An invalid IORAILS_MAX_* value raises before IORails builds its engine registry."""
    monkeypatch.setenv("IORAILS_MAX_STREAMS", "abc")
    with patch("nemoguardrails.guardrails.iorails.EngineRegistry", wraps=EngineRegistry) as engine_registry:
        with pytest.raises(ConfigurationError, match="IORAILS_MAX_STREAMS must be a positive integer"):
            _build_iorails()
    engine_registry.assert_not_called()


def test_invalid_variable_raises_through_guardrails(monkeypatch):
    """Guardrails raises on an invalid IORAILS_MAX_* value instead of falling back to LLMRails."""
    monkeypatch.setenv("IORAILS_MAX_WORKERS", "0")
    with pytest.raises(ConfigurationError, match="IORAILS_MAX_WORKERS must be a positive integer"):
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
