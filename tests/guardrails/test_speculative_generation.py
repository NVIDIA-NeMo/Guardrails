# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Tests for speculative generation (M2): input rails race LLM generation."""

import asyncio
import copy
import json
import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from nemoguardrails.exceptions import LLMConnectionError
from nemoguardrails.guardrails import telemetry
from nemoguardrails.guardrails.guardrails_types import RailResult
from nemoguardrails.guardrails.iorails import INTERNAL_ERROR_MESSAGE, REFUSAL_MESSAGE, IORails, _is_stream_error_chunk
from nemoguardrails.guardrails.model_engine import ModelEngine, ModelEngineError
from nemoguardrails.manifests import RailDirection as SurfaceDirection
from nemoguardrails.rails.llm.config import RailsConfig
from nemoguardrails.rails.llm.options import GenerationResponse
from nemoguardrails.types import LLMResponse, LLMResponseChunk, ToolCall, ToolCallChunk, ToolCallFunction, UsageInfo
from tests.guardrails.async_helpers import started_iorails
from tests.guardrails.rail_stubs import (
    allow_with_mask_pending,
    declared_rewriter,
    failed_mask,
    rail_failure,
    rails_compiled_as,
)
from tests.guardrails.test_data import (
    NEMOGUARDS_CONFIG,
    NEMOGUARDS_SPECULATIVE_CONFIG,
    NEMOGUARDS_SPECULATIVE_STREAMING_CONFIG,
    NEMOGUARDS_SPECULATIVE_STREAMING_INPUT_ONLY_CONFIG,
    NEMOGUARDS_SPECULATIVE_STREAMING_SMALL_BUFFER_CONFIG,
)

MESSAGES = [{"role": "user", "content": "hi"}]


def _hi_model() -> AsyncMock:
    """Main-model mock returning a fixed 'Hi' response with usage."""
    return AsyncMock(
        return_value=LLMResponse(content="Hi", usage=UsageInfo(input_tokens=5, output_tokens=3, total_tokens=8))
    )


def _rails(*, safe=True, delay=0.0):
    """Input-rail stub returning ``safe`` after ``delay`` seconds."""

    async def _check(messages, *, enabled=True):
        if delay:
            await asyncio.sleep(delay)
        return RailResult.allow() if safe else RailResult.block(reason="unsafe")

    return _check


def _model(content, *, delay=0.0):
    """Main-model stub returning ``content`` after ``delay`` seconds."""

    async def _call(model_type, messages):
        if delay:
            await asyncio.sleep(delay)
        return LLMResponse(content=content)

    return _call


@pytest_asyncio.fixture
async def iorails():
    async with started_iorails(NEMOGUARDS_SPECULATIVE_CONFIG) as instance:
        yield instance


@pytest_asyncio.fixture
async def iorails_sequential():
    async with started_iorails(NEMOGUARDS_CONFIG) as instance:
        yield instance


@pytest.fixture
def caplog_iorails(caplog):
    """Capture records from ``nemoguardrails.guardrails.iorails`` reliably.

    test_configure_logging.py sets ``propagate=False`` on the parent
    ``nemoguardrails.guardrails`` logger and only restores handlers (not
    propagation) on teardown, so once it runs first in a session caplog's
    root-attached handler stops seeing iorails records. Attach the handler
    directly to bypass the propagation gap, and locally disable propagation
    to prevent double-capture when the chain is intact.
    """
    iorails_logger = logging.getLogger("nemoguardrails.guardrails.iorails")
    original_propagate = iorails_logger.propagate
    iorails_logger.addHandler(caplog.handler)
    iorails_logger.propagate = False
    try:
        yield caplog
    finally:
        iorails_logger.removeHandler(caplog.handler)
        iorails_logger.propagate = original_propagate


class TestSpeculativeGeneration:
    """Speculative generation races input rails against LLM generation."""

    @pytest.mark.asyncio
    async def test_rails_first_pass(self, iorails):
        """Rails finish first and pass — generation is awaited, output rails run."""
        iorails.rails_manager.is_input_safe = _rails()
        iorails.engine_registry.model_call = _model("Hello from LLM", delay=0.05)
        iorails.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": "Hello from LLM"}

    @pytest.mark.asyncio
    async def test_rails_first_reject(self, iorails):
        """Rails finish first and reject — generation is cancelled, refusal returned."""
        llm_started = False
        llm_completed = False

        async def slow_llm(model_type, messages):
            nonlocal llm_started, llm_completed
            llm_started = True
            await asyncio.sleep(0.5)
            llm_completed = True
            return LLMResponse(content="Should not be used")

        iorails.rails_manager.is_input_safe = _rails(safe=False)
        iorails.engine_registry.model_call = slow_llm
        iorails.rails_manager.is_output_safe = AsyncMock()

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        iorails.rails_manager.is_output_safe.assert_not_called()
        # The speculative LLM call must have been started but cancelled mid-flight.
        # Without these, the test would still pass on a regression where gen_task
        # silently completed in the background instead of being cancelled.
        assert llm_started, "LLM should have started speculatively"
        assert not llm_completed, "LLM should have been cancelled before completion"

    @pytest.mark.asyncio
    async def test_gen_first_pass(self, iorails):
        """Generation finishes first — rails verdict awaited, response served on pass."""
        iorails.rails_manager.is_input_safe = _rails(delay=0.05)
        iorails.engine_registry.model_call = _model("Fast LLM response")
        iorails.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": "Fast LLM response"}

    @pytest.mark.asyncio
    async def test_gen_first_reject(self, iorails):
        """Generation finishes first, then rails reject — response discarded."""
        iorails.rails_manager.is_input_safe = _rails(safe=False, delay=0.05)
        iorails.engine_registry.model_call = _model("Should be discarded")
        iorails.rails_manager.is_output_safe = AsyncMock()

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        iorails.rails_manager.is_output_safe.assert_not_called()

    @pytest.mark.asyncio
    async def test_rails_first_failure_returns_the_internal_error(self, iorails):
        """A rail that raised is rendered as an internal error on the rails-first branch too."""

        async def failing_rails(messages, *, enabled=True):
            return rail_failure("f5 guardrails scan input")

        async def generation_still_in_flight(model_type, messages):
            # Never resolves, so the rails task is the only one that can complete first.
            # The block path cancels this, which is what ends the wait.
            await asyncio.Event().wait()

        iorails.rails_manager.is_input_safe = failing_rails
        iorails.engine_registry.model_call = generation_still_in_flight
        iorails.rails_manager.is_output_safe = AsyncMock()

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": INTERNAL_ERROR_MESSAGE}

    @pytest.mark.asyncio
    async def test_gen_first_failure_returns_the_internal_error(self, iorails):
        """The generation-first branch renders the failure the same way, from the same verdict."""
        generation_done = asyncio.Event()

        async def rails_failing_after_generation(messages, *, enabled=True):
            # Created first and so scheduled first, this suspends here until generation has
            # returned, which is what puts the race the other way round without a clock.
            await generation_done.wait()
            return rail_failure("f5 guardrails scan input")

        async def generation_finishing_first(model_type, messages):
            generation_done.set()
            return LLMResponse(content="Should be discarded")

        iorails.rails_manager.is_input_safe = rails_failing_after_generation
        iorails.engine_registry.model_call = generation_finishing_first
        iorails.rails_manager.is_output_safe = AsyncMock()

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": INTERNAL_ERROR_MESSAGE}

    @pytest.mark.asyncio
    async def test_llm_error_cancels_rails(self, iorails):
        """LLM errors while rails still running — rails cancelled, error propagated."""
        iorails.rails_manager.is_input_safe = _rails(delay=0.5)
        iorails.engine_registry.model_call = AsyncMock(side_effect=RuntimeError("LLM crashed"))

        with pytest.raises(RuntimeError, match="LLM crashed"):
            await iorails.generate_async(messages=MESSAGES)

    @pytest.mark.asyncio
    async def test_rails_error_cancels_generation(self, iorails):
        """Rails error while LLM still running — generation cancelled, error propagated."""
        iorails.rails_manager.is_input_safe = AsyncMock(side_effect=RuntimeError("Rails crashed"))
        iorails.engine_registry.model_call = _model("Should not be used", delay=0.5)

        with pytest.raises(RuntimeError, match="Rails crashed"):
            await iorails.generate_async(messages=MESSAGES)

    @pytest.mark.asyncio
    async def test_rails_reject_with_simultaneous_llm_exception(self, iorails, caplog_iorails):
        """Rails reject + LLM raises in the same scheduling window — refusal returned, exception drained."""

        async def slow_raises(model_type, messages):
            # Yield once so rails wins the race, then raise — the cleanup path
            # must drain gen_task's stored exception via gather rather than
            # letting it leak through suppress(CancelledError).
            await asyncio.sleep(0)
            raise RuntimeError("LLM crashed late")

        iorails.rails_manager.is_input_safe = _rails(safe=False)
        iorails.engine_registry.model_call = slow_raises
        iorails.rails_manager.is_output_safe = AsyncMock()

        with caplog_iorails.at_level("WARNING", logger="nemoguardrails.guardrails.iorails"):
            result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        iorails.rails_manager.is_output_safe.assert_not_called()
        assert any("LLM generation error suppressed" in rec.message for rec in caplog_iorails.records)

    @pytest.mark.asyncio
    async def test_both_tasks_raise_during_race(self, iorails, caplog_iorails):
        """Both rails and gen raise — outer cleanup logs the loser exception, winner propagates."""

        async def rails_raises(messages, *, enabled=True):
            raise RuntimeError("Rails crashed")

        async def gen_raises(model_type, messages):
            await asyncio.sleep(0)
            raise RuntimeError("LLM crashed too")

        iorails.rails_manager.is_input_safe = rails_raises
        iorails.engine_registry.model_call = gen_raises

        with caplog_iorails.at_level("WARNING", logger="nemoguardrails.guardrails.iorails"):
            with pytest.raises(RuntimeError):
                await iorails.generate_async(messages=MESSAGES)

        assert any("task error discarded during cleanup" in rec.message for rec in caplog_iorails.records)

    @pytest.mark.asyncio
    async def test_rails_first_reject_records_blocked_metric(self):
        """Rails-first-reject path increments record_request_blocked when metrics are on."""
        cfg = copy.deepcopy(NEMOGUARDS_SPECULATIVE_CONFIG)
        cfg["metrics"] = {"enabled": True}

        async with started_iorails(cfg) as iorails:
            iorails.rails_manager.is_input_safe = _rails(safe=False)
            iorails.engine_registry.model_call = _model("Should not be used", delay=0.5)
            iorails.rails_manager.is_output_safe = AsyncMock()

            with patch("nemoguardrails.guardrails.iorails.record_request_blocked") as record_mock:
                result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        record_mock.assert_called_once()
        assert record_mock.call_args.args[0].name == "INPUT"

    @pytest.mark.asyncio
    async def test_gen_first_reject_records_blocked_metric(self):
        """Gen-first-reject path increments record_request_blocked when metrics are on."""
        cfg = copy.deepcopy(NEMOGUARDS_SPECULATIVE_CONFIG)
        cfg["metrics"] = {"enabled": True}

        async with started_iorails(cfg) as iorails:
            iorails.rails_manager.is_input_safe = _rails(safe=False, delay=0.05)
            iorails.engine_registry.model_call = _model("Should be discarded")
            iorails.rails_manager.is_output_safe = AsyncMock()

            with patch("nemoguardrails.guardrails.iorails.record_request_blocked") as record_mock:
                result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        record_mock.assert_called_once()
        assert record_mock.call_args.args[0].name == "INPUT"

    @pytest.mark.asyncio
    async def test_flag_disabled_runs_sequentially(self, iorails_sequential):
        """When speculative_generation is false, pipeline runs sequentially."""
        call_order = []

        async def mock_input(messages, *, enabled=True):
            call_order.append("input")
            return RailResult.allow()

        async def mock_generate(model_type, messages):
            call_order.append("generate")
            return LLMResponse(content="response")

        async def mock_output(messages, response, *, enabled=True):
            call_order.append("output")
            return RailResult.allow()

        iorails_sequential.rails_manager.is_input_safe = mock_input
        iorails_sequential.engine_registry.model_call = mock_generate
        iorails_sequential.rails_manager.is_output_safe = mock_output

        await iorails_sequential.generate_async(messages=MESSAGES)
        assert call_order == ["input", "generate", "output"]


# ── OTEL fixtures for speculative-generation span attribute tests ──


@pytest.fixture
def span_exporter():
    return InMemorySpanExporter()


@pytest.fixture
def test_tracer(span_exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(span_exporter))
    return provider.get_tracer("test")


def _make_speculative_tracing_config():
    cfg = copy.deepcopy(NEMOGUARDS_SPECULATIVE_CONFIG)
    cfg["tracing"] = {"enabled": True}
    return cfg


@pytest_asyncio.fixture
async def iorails_speculative_tracing(test_tracer):
    """IORails with speculative generation + OTEL tracing, backed by an in-memory exporter."""
    with patch.object(telemetry, "_tracer", test_tracer):
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key"}):
            config = RailsConfig.from_content(config=_make_speculative_tracing_config())
            iorails = IORails(config)
        async with iorails:
            yield iorails


class TestSpeculativeGenerationTelemetry:
    """Verify OTEL span attributes for all (first_completed, first_rejector) permutations."""

    @pytest.mark.asyncio
    async def test_rails_first_pass_span_attrs(self, iorails_speculative_tracing, span_exporter):
        """Rails finish first and pass — first_completed=input_rails, first_rejector=none."""

        async def fast_rails(messages, *, enabled=True):
            return RailResult.allow()

        async def slow_llm(model_type, messages):
            await asyncio.sleep(0.05)
            return LLMResponse(content="Hello from LLM")

        iorails_speculative_tracing.rails_manager.is_input_safe = fast_rails
        iorails_speculative_tracing.engine_registry.model_call = slow_llm
        iorails_speculative_tracing.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())

        result = await iorails_speculative_tracing.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": "Hello from LLM"}
        spans = span_exporter.get_finished_spans()
        request_spans = [s for s in spans if s.name == "guardrails.request"]
        assert len(request_spans) == 1
        attrs = dict(request_spans[0].attributes)
        assert attrs["speculative_generation.mode_active"] is True
        assert attrs["speculative_generation.first_completed"] == "input_rails"
        assert attrs["speculative_generation.first_rejector"] == "none"

    @pytest.mark.asyncio
    async def test_rails_first_reject_span_attrs(self, iorails_speculative_tracing, span_exporter):
        """Rails finish first and reject — first_completed=input_rails, first_rejector=input_rails."""

        async def fast_reject(messages, *, enabled=True):
            return RailResult.block(reason="unsafe")

        async def slow_llm(model_type, messages):
            await asyncio.sleep(0.5)
            return LLMResponse(content="Should not be used")

        iorails_speculative_tracing.rails_manager.is_input_safe = fast_reject
        iorails_speculative_tracing.engine_registry.model_call = slow_llm
        iorails_speculative_tracing.rails_manager.is_output_safe = AsyncMock()

        result = await iorails_speculative_tracing.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        spans = span_exporter.get_finished_spans()
        request_spans = [s for s in spans if s.name == "guardrails.request"]
        assert len(request_spans) == 1
        attrs = dict(request_spans[0].attributes)
        assert attrs["speculative_generation.mode_active"] is True
        assert attrs["speculative_generation.first_completed"] == "input_rails"
        assert attrs["speculative_generation.first_rejector"] == "input_rails"

    @pytest.mark.asyncio
    async def test_gen_first_pass_span_attrs(self, iorails_speculative_tracing, span_exporter):
        """Generation finishes first, rails pass — first_completed=generation, first_rejector=none."""

        async def slow_rails(messages, *, enabled=True):
            await asyncio.sleep(0.05)
            return RailResult.allow()

        async def fast_llm(model_type, messages):
            return LLMResponse(content="Fast LLM response")

        iorails_speculative_tracing.rails_manager.is_input_safe = slow_rails
        iorails_speculative_tracing.engine_registry.model_call = fast_llm
        iorails_speculative_tracing.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())

        result = await iorails_speculative_tracing.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": "Fast LLM response"}
        spans = span_exporter.get_finished_spans()
        request_spans = [s for s in spans if s.name == "guardrails.request"]
        assert len(request_spans) == 1
        attrs = dict(request_spans[0].attributes)
        assert attrs["speculative_generation.mode_active"] is True
        assert attrs["speculative_generation.first_completed"] == "generation"
        assert attrs["speculative_generation.first_rejector"] == "none"

    @pytest.mark.asyncio
    async def test_gen_first_reject_span_attrs(self, iorails_speculative_tracing, span_exporter):
        """Generation finishes first, then rails reject — first_completed=generation, first_rejector=input_rails."""

        async def slow_reject(messages, *, enabled=True):
            await asyncio.sleep(0.05)
            return RailResult.block(reason="unsafe")

        async def fast_llm(model_type, messages):
            return LLMResponse(content="Should be discarded")

        iorails_speculative_tracing.rails_manager.is_input_safe = slow_reject
        iorails_speculative_tracing.engine_registry.model_call = fast_llm
        iorails_speculative_tracing.rails_manager.is_output_safe = AsyncMock()

        result = await iorails_speculative_tracing.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        spans = span_exporter.get_finished_spans()
        request_spans = [s for s in spans if s.name == "guardrails.request"]
        assert len(request_spans) == 1
        attrs = dict(request_spans[0].attributes)
        assert attrs["speculative_generation.mode_active"] is True
        assert attrs["speculative_generation.first_completed"] == "generation"
        assert attrs["speculative_generation.first_rejector"] == "input_rails"

    @pytest.mark.asyncio
    async def test_sequential_mode_has_no_speculative_attrs(self, test_tracer, span_exporter):
        """When speculative_generation is disabled, no speculative attributes are set."""
        cfg = copy.deepcopy(NEMOGUARDS_CONFIG)
        cfg["tracing"] = {"enabled": True}
        with patch.object(telemetry, "_tracer", test_tracer):
            with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key"}):
                iorails = IORails(RailsConfig.from_content(config=cfg))
            async with iorails:
                iorails.rails_manager.is_input_safe = AsyncMock(return_value=RailResult.allow())
                iorails.engine_registry.model_call = AsyncMock(return_value=LLMResponse(content="response"))
                iorails.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())

                await iorails.generate_async(messages=MESSAGES)

        spans = span_exporter.get_finished_spans()
        request_spans = [s for s in spans if s.name == "guardrails.request"]
        assert len(request_spans) == 1
        attrs = dict(request_spans[0].attributes)
        assert "speculative_generation.mode_active" not in attrs
        assert "speculative_generation.first_completed" not in attrs
        assert "speculative_generation.first_rejector" not in attrs


class TestSpeculativeGenerationTiming:
    """The speculative path times the main call so its record and stats aren't left empty."""

    @pytest.mark.asyncio
    async def test_main_call_record_carries_timing(self, iorails):
        """On the speculative path, the generation call in the log has real timestamps and a duration."""
        iorails.rails_manager.is_input_safe = AsyncMock(return_value=RailResult.allow())
        iorails.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())
        iorails.engine_registry.model_call = _hi_model()

        result = await iorails.generate_async(messages=MESSAGES, options={"log": {"llm_calls": True}})

        assert isinstance(result, GenerationResponse)
        assert result.log is not None
        gen_call = next(c for c in (result.log.llm_calls or []) if c.task == "general")
        assert gen_call.started_at is not None
        assert gen_call.finished_at is not None
        assert gen_call.duration is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reject_rails",
        [_rails(safe=False, delay=0.05), _rails(safe=False)],
        ids=["gen-first", "rails-first-simultaneous"],
    )
    async def test_blocked_speculative_records_completed_call(self, iorails, reject_rails):
        """A speculative main call that completed before the input rails blocked is still logged —
        whether generation finished first or both finished in the same tick."""
        iorails.rails_manager.is_input_safe = reject_rails
        iorails.engine_registry.model_call = _hi_model()

        result = await iorails.generate_async(messages=MESSAGES, options={"log": {"llm_calls": True}})

        assert isinstance(result, GenerationResponse)
        assert result.log is not None
        gen_calls = [c for c in (result.log.llm_calls or []) if c.task == "general"]
        assert len(gen_calls) == 1
        assert gen_calls[0].duration is not None


class TestSpeculativeGenerationAndRewritingRails:
    """An input rail that may rewrite rules out racing generation against the input rails."""

    def _engine(self, config_dict: dict, rails: dict) -> IORails:
        with rails_compiled_as(rails):
            return IORails(RailsConfig.from_content(config=config_dict), _report_usage=False)

    def test_the_race_is_dropped_when_an_input_rail_may_rewrite(self):
        """The model would otherwise read text the rails then replace, describing a call never made."""
        with pytest.warns(UserWarning, match="speculative_generation is not honored"):
            engine = self._engine(
                NEMOGUARDS_SPECULATIVE_CONFIG,
                {"jailbreak detection model": declared_rewriter(SurfaceDirection.INPUT)},
            )

        assert engine._speculative_generation is False

    def test_the_warning_names_the_rail_that_forced_it(self):
        """A performance setting dropped without asking has to say which rail dropped it."""
        with pytest.warns(UserWarning, match="jailbreak detection model"):
            self._engine(
                NEMOGUARDS_SPECULATIVE_CONFIG,
                {"jailbreak detection model": declared_rewriter(SurfaceDirection.INPUT)},
            )

    def test_the_race_survives_a_rewriting_rail_on_the_output_side(self, recwarn):
        """Output rails run after generation, so a rewrite there cannot be read too late."""
        engine = self._engine(
            NEMOGUARDS_SPECULATIVE_CONFIG,
            {"content safety check output $model=content_safety": declared_rewriter(SurfaceDirection.OUTPUT)},
        )

        assert engine._speculative_generation is True
        assert [warning for warning in recwarn if "speculative_generation" in str(warning.message)] == []

    def test_the_race_is_untouched_when_no_rail_rewrites(self, recwarn):
        """The configs that shipped before rewrites existed keep the setting they asked for."""
        engine = self._engine(NEMOGUARDS_SPECULATIVE_CONFIG, {})

        assert engine._speculative_generation is True
        assert [warning for warning in recwarn if "speculative_generation" in str(warning.message)] == []

    def test_a_config_that_never_asked_for_the_race_still_does_not_get_it(self):
        """The downgrade only ever turns the setting off, never on."""
        engine = self._engine(NEMOGUARDS_CONFIG, {})

        assert engine._speculative_generation is False


@pytest.mark.asyncio
class TestASpeculativeTurnCarriesAnUndecidedMask:
    """Whichever task finishes first, the turn says when an input mask never decided, so capture can withhold the turn."""

    async def test_an_allowed_turn_carries_the_pending_mask(self, iorails):
        """Rails that let the turn through with a mask unrun leave the turn marked."""
        iorails.rails_manager.is_input_safe = AsyncMock(return_value=allow_with_mask_pending())
        iorails.engine_registry.model_call = _hi_model()

        turn = await iorails._do_generate_speculative(MESSAGES, "req-1", {})

        assert turn.input_rewrite_pending is True

    async def test_a_blocked_turn_carries_the_pending_mask(self, iorails):
        """A mask that failed blocks the turn and leaves it marked, on either path through the race."""
        iorails.rails_manager.is_input_safe = AsyncMock(return_value=failed_mask("gliner mask pii on input"))
        iorails.engine_registry.model_call = _hi_model()

        turn = await iorails._do_generate_speculative(MESSAGES, "req-1", {})

        assert turn.blocked_by is not None
        assert turn.input_rewrite_pending is True


# ── Streaming speculative generation (SG2) ──

STREAM_TOKENS = ["Hello", " from", " the", " streaming", " LLM", "!"]
_WEATHER_CALL = ToolCall(id="call_1", function=ToolCallFunction(name="get_weather", arguments={"city": "Paris"}))


def _token_stream(*, delay: float = 0.0, tokens=STREAM_TOKENS, emitted=None):
    """Build a mock LLM stream over ``tokens`` with an optional per-token delay.

    ``emitted`` (if given) records each token as it is produced, so tests can
    assert whether the generation ran to completion or was aborted mid-stream.
    """

    async def _stream(model_type, messages, **kwargs):
        for tok in tokens:
            if delay:
                await asyncio.sleep(delay)
            if emitted is not None:
                emitted.append(tok)
            yield LLMResponseChunk(delta_content=tok)

    return _stream


async def _collect(async_iter):
    return [chunk async for chunk in async_iter]


def _content_of(chunks):
    """Join the plain content chunks, excluding any error/violation payloads."""
    return "".join(c for c in chunks if isinstance(c, str) and not _is_stream_error_chunk(c))


def _error_chunks(chunks):
    return [c for c in chunks if isinstance(c, str) and _is_stream_error_chunk(c)]


def _wire_stream(iorails, *, input_safe=True, input_delay=0.0, output_safe=True, stream=None):
    """Attach input/tool/output rail mocks and a streaming LLM to an IORails instance."""

    async def _input(messages, *, enabled=True):
        if input_delay:
            await asyncio.sleep(input_delay)
        return RailResult.allow() if input_safe else RailResult.block(reason="blocked")

    iorails.rails_manager.are_tool_results_safe = AsyncMock(return_value=RailResult.allow())
    iorails.rails_manager.is_input_safe = _input
    iorails.rails_manager.is_output_safe = AsyncMock(
        return_value=(RailResult.allow() if output_safe else RailResult.block(reason="blocked"))
    )
    iorails.engine_registry.stream_model_call = stream if stream is not None else _token_stream()


_SEQUENTIAL_STREAMING_INPUT_ONLY_CONFIG = {
    **NEMOGUARDS_SPECULATIVE_STREAMING_INPUT_ONLY_CONFIG,
    "rails": {
        **NEMOGUARDS_SPECULATIVE_STREAMING_INPUT_ONLY_CONFIG["rails"],
        "input": {
            **NEMOGUARDS_SPECULATIVE_STREAMING_INPUT_ONLY_CONFIG["rails"]["input"],
            "speculative_generation": False,
        },
    },
}


async def _stream_with_failing_rail_models(config, exc):
    """Stream one turn through the real input rails while every rail model call raises ``exc``."""
    async with started_iorails(config) as io:
        for name, engine in io.engine_registry._engines.items():
            if isinstance(engine, ModelEngine) and name != "main":
                engine.chat_completion = AsyncMock(side_effect=exc)
        io.engine_registry.stream_model_call = _token_stream()
        return await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)


async def _first_chunk_while_generation_stalls(io, tokens):
    """Return the first chunk delivered while generation stalls after ``tokens``, then every chunk once it resumes."""
    resume = asyncio.Event()
    tokens_produced = asyncio.Event()

    async def _stream_then_stall(model_type, messages, **kwargs):
        for tok in tokens:
            yield LLMResponseChunk(delta_content=tok)
        tokens_produced.set()
        await resume.wait()
        yield LLMResponseChunk(delta_content=" end")

    async def _input_passes_once_tokens_exist(messages, *, enabled=True):
        await tokens_produced.wait()
        return RailResult.allow()

    _wire_stream(io, stream=_stream_then_stall)
    io.rails_manager.is_input_safe = _input_passes_once_tokens_exist
    stream = io.stream_async(MESSAGES)
    try:
        first = await asyncio.wait_for(anext(stream), timeout=3.0)
        resume.set()
        rest = await asyncio.wait_for(_collect(stream), timeout=3.0)
    finally:
        resume.set()
        await stream.aclose()
    return first, [first, *rest]


@pytest_asyncio.fixture
async def iorails_spec_stream():
    """Speculative streaming with output rails (check-first)."""
    async with started_iorails(NEMOGUARDS_SPECULATIVE_STREAMING_CONFIG) as instance:
        yield instance


@pytest_asyncio.fixture
async def iorails_spec_stream_input_only():
    """Speculative streaming with input rails only (buffer-and-release path)."""
    async with started_iorails(NEMOGUARDS_SPECULATIVE_STREAMING_INPUT_ONLY_CONFIG) as instance:
        yield instance


@pytest_asyncio.fixture
async def iorails_spec_stream_small_buffer():
    """Speculative streaming with a 2-chunk release buffer (overflow path)."""
    async with started_iorails(NEMOGUARDS_SPECULATIVE_STREAMING_SMALL_BUFFER_CONFIG) as instance:
        yield instance


class TestSpeculativeStreaming:
    """Streaming speculation (SG2): input rails race the LLM + output rails."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("input_delay", [0.0, 0.2], ids=["rails-first", "held-then-released"])
    async def test_streaming_pass_delivers_every_token(self, iorails_spec_stream, input_delay):
        """Passing input rails deliver every token, whether the verdict lands
        before generation starts or after tokens are already held."""
        _wire_stream(iorails_spec_stream, input_delay=input_delay, stream=_token_stream(delay=0.005))
        chunks = await _collect(iorails_spec_stream.stream_async(MESSAGES))
        assert _content_of(chunks) == "".join(STREAM_TOKENS)
        assert not _error_chunks(chunks)

    @pytest.mark.asyncio
    async def test_streaming_input_reject_no_leak_and_aborts(self, iorails_spec_stream):
        """Input rails reject: no content leaks, refusal emitted, generation aborted mid-stream."""
        emitted = []
        many = [f"tok{i} " for i in range(50)]
        _wire_stream(
            iorails_spec_stream,
            input_safe=False,
            input_delay=0.02,
            stream=_token_stream(delay=0.01, tokens=many, emitted=emitted),
        )
        chunks = await asyncio.wait_for(_collect(iorails_spec_stream.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""  # nothing leaked before the input verdict
        errs = _error_chunks(chunks)
        assert errs and json.loads(errs[0])["error"]["param"] == "input_rails"
        assert len(emitted) < len(many), "generation should be aborted, not run to completion"

    @pytest.mark.asyncio
    async def test_streaming_output_early_reject(self, iorails_spec_stream):
        """Output rails reject during speculation: refusal before input verdict, no leak."""
        emitted = []
        many = [f"tok{i} " for i in range(50)]
        _wire_stream(
            iorails_spec_stream,
            input_safe=True,
            input_delay=1.0,  # input rails still running when output rejects
            output_safe=False,
            stream=_token_stream(delay=0.01, tokens=many, emitted=emitted),
        )
        chunks = await asyncio.wait_for(_collect(iorails_spec_stream.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        errs = _error_chunks(chunks)
        assert errs and json.loads(errs[0])["error"]["param"] == "output_rails"

    @pytest.mark.asyncio
    async def test_streaming_buffer_overflow_aborts_the_request(self, iorails_spec_stream_small_buffer):
        """Filling the configured release buffer before the input verdict cancels generation and the input rails and ends the stream with an error."""
        io = iorails_spec_stream_small_buffer
        assert io._speculative_max_buffered_chunks == 2, "config value must reach the engine"
        generation_cancelled = asyncio.Event()
        input_cancelled = asyncio.Event()

        async def _stream_then_stall(model_type, messages, **kwargs):
            for tok in STREAM_TOKENS:
                yield LLMResponseChunk(delta_content=tok)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                generation_cancelled.set()
                raise

        async def _input_never_decides(messages, *, enabled=True):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                input_cancelled.set()
                raise

        _wire_stream(io, stream=_stream_then_stall)
        io.rails_manager.is_input_safe = _input_never_decides

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        error = json.loads(_error_chunks(chunks)[0])["error"]
        assert error["type"] == "generation_error"
        assert "speculative_max_buffered_chunks" in error["message"]
        assert generation_cancelled.is_set()
        assert input_cancelled.is_set()

    @pytest.mark.asyncio
    async def test_streaming_verdict_releases_held_chunks_while_generation_stalls(self, iorails_spec_stream_input_only):
        """Held chunks reach the caller as soon as the input rails pass, without waiting for another chunk."""
        first, chunks = await _first_chunk_while_generation_stalls(iorails_spec_stream_input_only, ["Hello", " there"])

        assert first == "Hello"
        assert _content_of(chunks) == "Hello there end"

    @pytest.mark.asyncio
    async def test_streaming_verdict_releases_validated_chunks_while_generation_stalls(self, iorails_spec_stream):
        """Output-rail-validated chunks reach the caller as soon as the input rails pass, without waiting for another batch."""
        tokens = [f"t{i} " for i in range(6)]
        first, chunks = await _first_chunk_while_generation_stalls(iorails_spec_stream, tokens)

        assert first == "t0 "
        assert _content_of(chunks) == "".join(tokens) + " end"

    @pytest.mark.asyncio
    async def test_streaming_input_only_buffer_and_release(self, iorails_spec_stream_input_only):
        """No output rails: raw tokens are held until input passes, then released."""
        _wire_stream(iorails_spec_stream_input_only, input_delay=0.1, stream=_token_stream(delay=0.0))
        chunks = await _collect(iorails_spec_stream_input_only.stream_async(MESSAGES))
        assert _content_of(chunks) == "".join(STREAM_TOKENS)

    @pytest.mark.asyncio
    async def test_streaming_input_only_reject_no_leak(self, iorails_spec_stream_input_only):
        """No output rails + input reject: no raw tokens leak, refusal emitted."""
        many = [f"t{i} " for i in range(30)]
        _wire_stream(
            iorails_spec_stream_input_only,
            input_safe=False,
            input_delay=0.02,
            stream=_token_stream(delay=0.01, tokens=many),
        )
        chunks = await asyncio.wait_for(_collect(iorails_spec_stream_input_only.stream_async(MESSAGES)), timeout=3.0)
        assert _content_of(chunks) == ""
        assert _error_chunks(chunks)

    @pytest.mark.asyncio
    async def test_streaming_tool_result_reject_uses_tool_result_param(self, iorails_spec_stream_input_only):
        """Tool-result-rail rejection surfaces param=tool_result_rails, matching the non-speculative path."""
        io = iorails_spec_stream_input_only
        io.rails_manager.are_tool_results_safe = AsyncMock(return_value=RailResult.block(reason="unlinked tool result"))
        io.rails_manager.is_input_safe = AsyncMock(return_value=RailResult.allow())
        io.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())
        io.engine_registry.stream_model_call = _token_stream(delay=0.01)

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        errs = _error_chunks(chunks)
        assert errs and json.loads(errs[0])["error"]["param"] == "tool_result_rails"

    @pytest.mark.asyncio
    async def test_streaming_tool_result_block_never_starts_generation(self, iorails_spec_stream_input_only):
        """A tool-result block ends the stream before the input rails or the main model are called."""
        io = iorails_spec_stream_input_only
        _wire_stream(io)
        io.rails_manager.are_tool_results_safe = AsyncMock(return_value=RailResult.block(reason="unlinked tool result"))
        io.rails_manager.is_input_safe = AsyncMock(return_value=RailResult.allow())
        io.engine_registry.stream_model_call = MagicMock(side_effect=_token_stream())

        chunks = await _collect(io.stream_async(MESSAGES))

        assert json.loads(_error_chunks(chunks)[0])["error"]["param"] == "tool_result_rails"
        io.rails_manager.is_input_safe.assert_not_called()
        io.engine_registry.stream_model_call.assert_not_called()

    @pytest.mark.asyncio
    async def test_streaming_input_rails_still_race_generation_after_tool_results_pass(
        self, iorails_spec_stream_input_only
    ):
        """Once the tool-result rails pass, the input rails run while the main model is already streaming."""
        io = iorails_spec_stream_input_only
        generation_started = asyncio.Event()
        tokens = _token_stream()

        async def _stream(model_type, messages, **kwargs):
            generation_started.set()
            async for chunk in tokens(model_type, messages, **kwargs):
                yield chunk

        async def _input_waits_for_generation(messages, *, enabled=True):
            await generation_started.wait()
            return RailResult.allow()

        _wire_stream(io, stream=_stream)
        io.rails_manager.is_input_safe = _input_waits_for_generation

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == "".join(STREAM_TOKENS)

    @pytest.mark.asyncio
    async def test_streaming_input_reject_suppresses_tool_calls(self, iorails_spec_stream_input_only):
        """An input reject that lands after a tool-call stream ends drops the tool calls unchecked."""
        io = iorails_spec_stream_input_only
        generation_done = asyncio.Event()

        async def _stream(model_type, messages, **kwargs):
            yield LLMResponseChunk(delta_tool_calls=[_WEATHER_CALL])
            generation_done.set()

        async def _input_rejects_after_generation(messages, *, enabled=True):
            await generation_done.wait()
            return RailResult.block(reason="unsafe")

        _wire_stream(io, stream=_stream)
        io.rails_manager.is_input_safe = _input_rejects_after_generation
        io.rails_manager.are_tool_calls_safe = AsyncMock(return_value=RailResult.allow())

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert not [c for c in chunks if isinstance(c, ToolCallChunk)]
        assert json.loads(_error_chunks(chunks)[0])["error"]["param"] == "input_rails"
        io.rails_manager.are_tool_calls_safe.assert_not_called()

    @pytest.mark.asyncio
    async def test_streaming_tool_call_rails_run_after_the_input_verdict(self, iorails_spec_stream_input_only):
        """Tool-call rails check streamed tool calls only after the input rails pass, and their block names tool_call_rails."""
        io = iorails_spec_stream_input_only
        generation_done = asyncio.Event()
        order = []

        async def _stream(model_type, messages, **kwargs):
            yield LLMResponseChunk(delta_content="Checking the weather")
            yield LLMResponseChunk(delta_tool_calls=[_WEATHER_CALL])
            generation_done.set()

        async def _input_passes_after_generation(messages, *, enabled=True):
            await generation_done.wait()
            order.append("input_rails")
            return RailResult.allow()

        async def _tool_calls_blocked(tool_calls, llm_params, *, enabled=True):
            order.append("tool_call_rails")
            return RailResult.block(reason="disallowed tool")

        _wire_stream(io, stream=_stream)
        io.rails_manager.is_input_safe = _input_passes_after_generation
        io.rails_manager.are_tool_calls_safe = _tool_calls_blocked

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert order == ["input_rails", "tool_call_rails"]
        assert not [c for c in chunks if isinstance(c, ToolCallChunk)]
        assert json.loads(_error_chunks(chunks)[0])["error"]["param"] == "tool_call_rails"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failing_rail", ["is_input_safe", "are_tool_results_safe"])
    @pytest.mark.parametrize(
        "exc, expected_type, expected_code",
        [
            (RuntimeError("boom"), "generation_error", "generation_failed"),
            (ModelEngineError("boom", model_name="rail-model", status=503), "downstream_error", 503),
        ],
        ids=["no-status", "http-status"],
    )
    async def test_streaming_rail_failure_reports_outage_not_block(
        self, iorails_spec_stream_input_only, failing_rail, exc, expected_type, expected_code
    ):
        """An exception escaping the input or tool-result rails arrives as an error chunk, never a block or a raise."""
        io = iorails_spec_stream_input_only
        io.rails_manager.are_tool_results_safe = AsyncMock(return_value=RailResult.allow())
        io.rails_manager.is_input_safe = AsyncMock(return_value=RailResult.allow())
        io.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())
        setattr(io.rails_manager, failing_rail, AsyncMock(side_effect=exc))
        io.engine_registry.stream_model_call = _token_stream(delay=0.01)

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""  # nothing leaks on failure
        errs = _error_chunks(chunks)
        assert errs
        error = json.loads(errs[0])["error"]
        assert error["type"] == expected_type
        assert error["code"] == expected_code
        assert "boom" in error["message"]
        assert error["param"] is None  # no rail family attributed: this is not a block

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "make_exc, expected_type",
        [
            (lambda: LLMConnectionError(0, "Connection refused"), "guardrails_violation"),
            (lambda: ModelEngineError("upstream down", model_name="content_safety", status=503), "downstream_error"),
        ],
        ids=["fails-closed", "http-status"],
    )
    async def test_streaming_rail_model_failure_matches_the_sequential_stream(self, make_exc, expected_type):
        """A failing rail model produces the same stream with and without speculation."""
        speculative = await _stream_with_failing_rail_models(
            NEMOGUARDS_SPECULATIVE_STREAMING_INPUT_ONLY_CONFIG, make_exc()
        )
        sequential = await _stream_with_failing_rail_models(_SEQUENTIAL_STREAMING_INPUT_ONLY_CONFIG, make_exc())

        assert speculative == sequential
        assert json.loads(speculative[0])["error"]["type"] == expected_type

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc, expected_type, expected_param",
        [(None, "guardrails_violation", "input_rails"), (RuntimeError("boom"), "generation_error", None)],
        ids=["reject", "raise"],
    )
    async def test_streaming_verdict_lands_after_stream_ends(
        self, iorails_spec_stream_input_only, exc, expected_type, expected_param
    ):
        """Generation outruns the rails: the verdict is applied after the stream ends.

        Every other reject test has the verdict land mid-stream and short-circuit;
        this drives the post-loop branch, where the held buffer must still be
        dropped rather than flushed.
        """
        io = iorails_spec_stream_input_only

        async def _slow_verdict(messages, *, enabled=True):
            await asyncio.sleep(0.15)
            if exc:
                raise exc
            return RailResult.block(reason="unsafe")

        _wire_stream(io, stream=_token_stream(delay=0.0))
        io.rails_manager.is_input_safe = _slow_verdict
        io._metrics_enabled = True

        with patch("nemoguardrails.guardrails.iorails.record_request_blocked") as blocked:
            chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        error = json.loads(_error_chunks(chunks)[0])["error"]
        assert error["type"] == expected_type
        assert error["param"] == expected_param
        # An outage is not a block, so it must not move the blocked counter.
        assert blocked.call_count == (0 if exc else 1)

    @pytest.mark.asyncio
    async def test_streaming_generation_error_during_speculation_is_not_a_rejection(
        self, iorails_spec_stream_input_only
    ):
        """An LLM failure while input rails are still pending is an outage, not a reject."""
        io = iorails_spec_stream_input_only

        async def _failing_stream(model_type, messages, **kwargs):
            yield LLMResponseChunk(delta_content="partial")
            raise RuntimeError("LLM died")

        _wire_stream(io, input_delay=1.0, stream=_failing_stream)

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""  # the held token is dropped with the request
        assert json.loads(_error_chunks(chunks)[0])["error"]["type"] == "generation_error"

    @pytest.mark.asyncio
    async def test_streaming_error_shaped_content_is_not_an_error_chunk(self, iorails_spec_stream_input_only):
        """Model content shaped like an error payload flows through as content.

        Only the internal markers in ``STREAM_ERROR_TYPES`` terminate a stream, so
        ``{"error": "..."}`` must neither short-circuit the gate nor crash it.
        """
        io = iorails_spec_stream_input_only
        content = '{"error": "connection refused"}'
        _wire_stream(io, stream=_token_stream(tokens=[content]))

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert [c for c in chunks if isinstance(c, str)] == [content]

    @pytest.mark.asyncio
    async def test_streaming_both_rails_reject_first_rejector_wins(self, iorails_spec_stream):
        """Unsafe input AND unsafe output: whichever lands first wins, cleanly.

        Output rails run on the first buffered batch while input rails are still
        pending, so output rejects first and short-circuits before the input
        verdict — one error chunk, no leak, no second refusal appended.
        """
        many = [f"tok{i} " for i in range(50)]
        _wire_stream(
            iorails_spec_stream,
            input_safe=False,
            input_delay=1.0,
            output_safe=False,
            stream=_token_stream(delay=0.01, tokens=many),
        )
        chunks = await asyncio.wait_for(_collect(iorails_spec_stream.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        errs = _error_chunks(chunks)
        assert len(errs) == 1, "exactly one rejection should reach the client"
        assert json.loads(errs[0])["error"]["param"] == "output_rails"

    @pytest.mark.asyncio
    async def test_output_rails_run_at_generation_rate_not_in_a_burst(self, iorails_spec_stream):
        """Output-rail calls are spread across generation, not clustered at release.

        This is the property that motivated Option C over buffer-then-release
        (design doc S4): output rails sit *upstream* of the hold buffer, so they
        process at the LLM's natural rate and the release flushes already-validated
        chunks without firing a burst of safety-model calls. Guards against a
        refactor that reorders the gate and the output rails.
        """
        call_times = []

        async def _timed_output(messages, chunk, *, enabled=True):
            call_times.append(asyncio.get_running_loop().time())
            return RailResult.allow()

        many = [f"tok{i} " for i in range(30)]
        _wire_stream(iorails_spec_stream, input_delay=0.25, stream=_token_stream(delay=0.01, tokens=many))
        iorails_spec_stream.rails_manager.is_output_safe = _timed_output

        await asyncio.wait_for(_collect(iorails_spec_stream.stream_async(MESSAGES)), timeout=5.0)

        assert len(call_times) >= 3, "need several batches to judge the spread"
        span = call_times[-1] - call_times[0]
        # 30 tokens at 10ms is ~300ms of generation. A burst would collapse every
        # call into one tick; spread across even a fraction of that window proves
        # the rails ran during generation rather than after the release.
        assert span > 0.05, f"output-rail calls clustered in {span:.3f}s — burst regression"


def _make_speculative_streaming_tracing_config():
    cfg = copy.deepcopy(NEMOGUARDS_SPECULATIVE_STREAMING_CONFIG)
    cfg["tracing"] = {"enabled": True}
    return cfg


@pytest_asyncio.fixture
async def iorails_spec_stream_tracing(test_tracer):
    """Speculative streaming with OTEL tracing, backed by an in-memory exporter."""
    with patch.object(telemetry, "_tracer", test_tracer):
        with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key"}):
            config = RailsConfig.from_content(config=_make_speculative_streaming_tracing_config())
            iorails = IORails(config)
        async with iorails:
            yield iorails


class TestSpeculativeStreamingTelemetry:
    """Verify speculative span attributes for streaming outcomes."""

    async def _request_attrs(self, span_exporter):
        spans = span_exporter.get_finished_spans()
        request_spans = [s for s in spans if s.name == "guardrails.request"]
        assert len(request_spans) == 1
        return dict(request_spans[0].attributes)

    @pytest.mark.asyncio
    async def test_streaming_pass_span_attrs(self, iorails_spec_stream_tracing, span_exporter):
        """Passing stream: mode_active, no rejector, time_saved recorded."""
        _wire_stream(iorails_spec_stream_tracing, stream=_token_stream(delay=0.0))
        await _collect(iorails_spec_stream_tracing.stream_async(MESSAGES))

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.mode_active"] is True
        assert attrs["speculative_generation.first_rejector"] == "none"
        assert attrs["speculative_generation.first_completed"] == "input_rails"
        assert attrs["speculative_generation.output_rails_early_reject"] is False
        # both task durations recorded → time_saved present for a safe request
        assert attrs["speculative_generation.time_saved_ms"] >= 0.0

    @pytest.mark.asyncio
    async def test_streaming_input_reject_span_attrs(self, iorails_spec_stream_tracing, span_exporter):
        """Input reject: first_rejector=input_rails, generation cancelled."""
        many = [f"tok{i} " for i in range(50)]
        _wire_stream(
            iorails_spec_stream_tracing,
            input_safe=False,
            input_delay=0.02,
            stream=_token_stream(delay=0.01, tokens=many),
        )
        await asyncio.wait_for(_collect(iorails_spec_stream_tracing.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_rejector"] == "input_rails"
        assert attrs["speculative_generation.cancellation_event"] == "generation_cancelled"

    @pytest.mark.asyncio
    async def test_streaming_tool_result_block_has_no_speculative_attrs(
        self, iorails_spec_stream_tracing, span_exporter
    ):
        """A tool-result block ends the turn before the race, so the request span carries no speculative attributes."""
        _wire_stream(iorails_spec_stream_tracing)
        iorails_spec_stream_tracing.rails_manager.are_tool_results_safe = AsyncMock(
            return_value=RailResult.block(reason="unlinked tool result")
        )

        await _collect(iorails_spec_stream_tracing.stream_async(MESSAGES))

        attrs = await self._request_attrs(span_exporter)
        assert [key for key in attrs if key.startswith("speculative_generation.")] == []

    @pytest.mark.asyncio
    async def test_streaming_output_early_reject_span_attrs(self, iorails_spec_stream_tracing, span_exporter):
        """Output early reject: first_rejector=output_rails, output_rails_early_reject=True."""
        many = [f"tok{i} " for i in range(50)]
        _wire_stream(
            iorails_spec_stream_tracing,
            input_safe=True,
            input_delay=1.0,
            output_safe=False,
            stream=_token_stream(delay=0.01, tokens=many),
        )
        await asyncio.wait_for(_collect(iorails_spec_stream_tracing.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_rejector"] == "output_rails"
        assert attrs["speculative_generation.first_completed"] == "output_rails"
        assert attrs["speculative_generation.output_rails_early_reject"] is True
        assert attrs["speculative_generation.cancellation_event"] == "input_rails_cancelled"

    @pytest.mark.asyncio
    async def test_streaming_gen_first_rail_error_span_attrs(self, iorails_spec_stream_tracing, span_exporter):
        """A rail raising *after* the stream ended: generation completed first
        and nothing was cancelled, so neither may be reported as if the verdict
        had landed mid-stream."""

        async def _slow_raise(messages, *, enabled=True):
            await asyncio.sleep(0.15)
            raise RuntimeError("boom")

        _wire_stream(iorails_spec_stream_tracing, stream=_token_stream(delay=0.0))
        iorails_spec_stream_tracing.rails_manager.is_input_safe = _slow_raise
        await asyncio.wait_for(_collect(iorails_spec_stream_tracing.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_completed"] == "generation"
        assert attrs["speculative_generation.cancellation_event"] == "none"
        # An outage is not a rejection, so no branch is named as the rejector.
        assert attrs["speculative_generation.first_rejector"] == "none"

    @pytest.mark.asyncio
    async def test_release_queue_attrs_recorded_when_held_chunks_are_released(self, test_tracer, span_exporter):
        """Chunks held until the input rails pass record the release buffer's size and hold time, and no output-rail flag."""
        cfg = copy.deepcopy(NEMOGUARDS_SPECULATIVE_STREAMING_INPUT_ONLY_CONFIG)
        cfg["tracing"] = {"enabled": True}
        generation_done = asyncio.Event()

        async def _stream(model_type, messages, **kwargs):
            for tok in STREAM_TOKENS:
                yield LLMResponseChunk(delta_content=tok)
            generation_done.set()

        async def _input_passes_after_generation(messages, *, enabled=True):
            await generation_done.wait()
            return RailResult.allow()

        with patch.object(telemetry, "_tracer", test_tracer):
            with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key"}):
                iorails = IORails(RailsConfig.from_content(config=cfg))
            async with iorails:
                _wire_stream(iorails, stream=_stream)
                iorails.rails_manager.is_input_safe = _input_passes_after_generation
                await asyncio.wait_for(_collect(iorails.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert 1 <= attrs["speculative_generation.release_queue_token_count"] <= len(STREAM_TOKENS)
        assert attrs["speculative_generation.release_queue_duration_ms"] >= 0.0
        assert "speculative_generation.output_rails_early_reject" not in attrs

    @pytest.mark.asyncio
    async def test_buffer_overflow_span_attrs(self, test_tracer, span_exporter):
        """A release-buffer overflow marks the span ERROR with no rejector and generation cancelled."""
        cfg = copy.deepcopy(NEMOGUARDS_SPECULATIVE_STREAMING_SMALL_BUFFER_CONFIG)
        cfg["tracing"] = {"enabled": True}

        async def _input_never_decides(messages, *, enabled=True):
            await asyncio.Event().wait()

        with patch.object(telemetry, "_tracer", test_tracer):
            with patch.dict("os.environ", {"NVIDIA_API_KEY": "test-key"}):
                iorails = IORails(RailsConfig.from_content(config=cfg))
            async with iorails:
                _wire_stream(iorails, stream=_token_stream())
                iorails.rails_manager.is_input_safe = _input_never_decides
                await asyncio.wait_for(_collect(iorails.stream_async(MESSAGES)), timeout=3.0)

        request_span = next(s for s in span_exporter.get_finished_spans() if s.name == "guardrails.request")
        attrs = dict(request_span.attributes)
        assert request_span.status.status_code == StatusCode.ERROR
        assert attrs["speculative_generation.first_completed"] == "generation"
        assert attrs["speculative_generation.first_rejector"] == "none"
        assert attrs["speculative_generation.cancellation_event"] == "generation_cancelled"
        assert attrs["speculative_generation.output_rails_wasted_chunks"] == 2
        assert attrs["speculative_generation.time_saved_ms"] == 0.0
