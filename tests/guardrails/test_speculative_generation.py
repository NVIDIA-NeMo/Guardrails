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
from contextlib import aclosing
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from nemoguardrails.exceptions import LLMCallException, LLMConnectionError, LLMServerError
from nemoguardrails.guardrails import telemetry
from nemoguardrails.guardrails.guardrails_types import RailDirection, RailResult
from nemoguardrails.guardrails.iorails import (
    INTERNAL_ERROR_MESSAGE,
    REFUSAL_MESSAGE,
    IORails,
    _cancel_and_drain,
    _is_stream_error_chunk,
)
from nemoguardrails.llm.clients._errors import build_streaming_error_payload
from nemoguardrails.llm.models.instrumented import InstrumentedLLMModel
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


def _never() -> asyncio.Event:
    """An event nobody sets, for a stub that must stay pending until it is cancelled."""
    return asyncio.Event()


def _set_once_this_task_ends(event: asyncio.Event) -> None:
    """Set ``event`` from the current task's done callback, which runs after the one the race registered first."""
    task = asyncio.current_task()
    assert task is not None
    task.add_done_callback(lambda _task: event.set())


def _rails(*, safe=True, after=None, finished=None):
    """Input-rail stub returning ``safe`` once ``after`` is set, and setting ``finished`` once the race has seen it end."""

    async def _check(messages, *, enabled=True):
        if finished is not None:
            _set_once_this_task_ends(finished)
        if after is not None:
            await after.wait()
        return RailResult.allow() if safe else RailResult.block(reason="unsafe")

    return _check


def _model(content, *, after=None, finished=None):
    """Main-model stub returning ``content`` once ``after`` is set, and setting ``finished`` once the race has seen it end."""

    async def _call(model_type, messages):
        if finished is not None:
            _set_once_this_task_ends(finished)
        if after is not None:
            await after.wait()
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
        rails_done = asyncio.Event()
        iorails.rails_manager.is_input_safe = _rails(finished=rails_done)
        iorails.engine_registry.model_call = _model("Hello from LLM", after=rails_done)
        iorails.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": "Hello from LLM"}

    @pytest.mark.asyncio
    async def test_rails_first_reject(self, iorails):
        """Rails finish first and reject — generation is cancelled, refusal returned."""
        llm_started = asyncio.Event()
        llm_cancelled = asyncio.Event()

        async def stalled_llm(model_type, messages):
            llm_started.set()
            try:
                await _never().wait()
            except asyncio.CancelledError:
                llm_cancelled.set()
                raise

        iorails.rails_manager.is_input_safe = _rails(safe=False)
        iorails.engine_registry.model_call = stalled_llm
        iorails.rails_manager.is_output_safe = AsyncMock()

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        iorails.rails_manager.is_output_safe.assert_not_called()
        # The speculative LLM call must have been started but cancelled mid-flight.
        # Without these, the test would still pass on a regression where gen_task
        # was left running in the background instead of being cancelled.
        assert llm_started.is_set(), "LLM should have started speculatively"
        assert llm_cancelled.is_set(), "LLM should have been cancelled before completion"

    @pytest.mark.asyncio
    async def test_gen_first_pass(self, iorails):
        """Generation finishes first — rails verdict awaited, response served on pass."""
        generation_done = asyncio.Event()
        iorails.rails_manager.is_input_safe = _rails(after=generation_done)
        iorails.engine_registry.model_call = _model("Fast LLM response", finished=generation_done)
        iorails.rails_manager.is_output_safe = AsyncMock(return_value=RailResult.allow())

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": "Fast LLM response"}

    @pytest.mark.asyncio
    async def test_gen_first_reject(self, iorails):
        """Generation finishes first, then rails reject — response discarded."""
        generation_done = asyncio.Event()
        iorails.rails_manager.is_input_safe = _rails(safe=False, after=generation_done)
        iorails.engine_registry.model_call = _model("Should be discarded", finished=generation_done)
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
            await generation_done.wait()
            return rail_failure("f5 guardrails scan input")

        iorails.rails_manager.is_input_safe = rails_failing_after_generation
        iorails.engine_registry.model_call = _model("Should be discarded", finished=generation_done)
        iorails.rails_manager.is_output_safe = AsyncMock()

        result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": INTERNAL_ERROR_MESSAGE}

    @pytest.mark.asyncio
    async def test_llm_error_cancels_rails(self, iorails):
        """LLM errors while rails still running — rails cancelled, error propagated."""
        iorails.rails_manager.is_input_safe = _rails(after=_never())
        iorails.engine_registry.model_call = AsyncMock(side_effect=RuntimeError("LLM crashed"))

        with pytest.raises(RuntimeError, match="LLM crashed"):
            await iorails.generate_async(messages=MESSAGES)

    @pytest.mark.asyncio
    async def test_rails_error_cancels_generation(self, iorails):
        """Rails error while LLM still running — generation cancelled, error propagated."""
        iorails.rails_manager.is_input_safe = AsyncMock(side_effect=RuntimeError("Rails crashed"))
        iorails.engine_registry.model_call = _model("Should not be used", after=_never())

        with pytest.raises(RuntimeError, match="Rails crashed"):
            await iorails.generate_async(messages=MESSAGES)

    @pytest.mark.asyncio
    async def test_rails_reject_with_simultaneous_llm_exception(self, iorails, caplog_iorails):
        """Rails reject + LLM raises in the same scheduling window — refusal returned, exception drained."""

        # Both tasks end in their first step, so cleanup must drain gen_task's stored exception via gather.
        iorails.rails_manager.is_input_safe = _rails(safe=False)
        iorails.engine_registry.model_call = AsyncMock(side_effect=RuntimeError("LLM crashed late"))
        iorails.rails_manager.is_output_safe = AsyncMock()

        with caplog_iorails.at_level("WARNING", logger="nemoguardrails.guardrails.iorails"):
            result = await iorails.generate_async(messages=MESSAGES)

        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        iorails.rails_manager.is_output_safe.assert_not_called()
        assert any("LLM generation error suppressed" in rec.message for rec in caplog_iorails.records)

    @pytest.mark.asyncio
    async def test_both_tasks_raise_during_race(self, iorails, caplog_iorails):
        """Both rails and gen raise — outer cleanup logs the loser exception, winner propagates."""

        iorails.rails_manager.is_input_safe = AsyncMock(side_effect=RuntimeError("Rails crashed"))
        iorails.engine_registry.model_call = AsyncMock(side_effect=RuntimeError("LLM crashed too"))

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
            iorails.engine_registry.model_call = _model("Should not be used", after=_never())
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
            generation_done = asyncio.Event()
            iorails.rails_manager.is_input_safe = _rails(safe=False, after=generation_done)
            iorails.engine_registry.model_call = _model("Should be discarded", finished=generation_done)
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

        rails_done = asyncio.Event()
        iorails_speculative_tracing.rails_manager.is_input_safe = _rails(finished=rails_done)
        iorails_speculative_tracing.engine_registry.model_call = _model("Hello from LLM", after=rails_done)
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

        iorails_speculative_tracing.rails_manager.is_input_safe = _rails(safe=False)
        iorails_speculative_tracing.engine_registry.model_call = _model("Should not be used", after=_never())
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

        generation_done = asyncio.Event()
        iorails_speculative_tracing.rails_manager.is_input_safe = _rails(after=generation_done)
        iorails_speculative_tracing.engine_registry.model_call = _model("Fast LLM response", finished=generation_done)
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

        generation_done = asyncio.Event()
        iorails_speculative_tracing.rails_manager.is_input_safe = _rails(safe=False, after=generation_done)
        iorails_speculative_tracing.engine_registry.model_call = _model("Should be discarded", finished=generation_done)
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
    @pytest.mark.parametrize("generation_first", [True, False], ids=["gen-first", "rails-first-simultaneous"])
    async def test_blocked_speculative_records_completed_call(self, iorails, generation_first):
        """A speculative main call that completed before the input rails blocked is still logged —
        whether generation finished first or both finished in the same tick."""
        generation_done = asyncio.Event()
        iorails.rails_manager.is_input_safe = _rails(safe=False, after=generation_done if generation_first else None)
        iorails.engine_registry.model_call = _model("Hi", finished=generation_done)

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
_STRING_ERROR_TEXT = '{"error": "connection refused"}'
_INTERNAL_ERROR_TEXT = '{"error": {"type": "generation_error", "message": "MODEL_TEXT"}}'


def _token_stream(*, tokens=STREAM_TOKENS, produced=None, cancelled=None):
    """Mock LLM stream over ``tokens`` that sets ``produced`` after the last one, then, given ``cancelled``, stalls until cancelled and sets it."""

    async def _stream(model_type, messages, **kwargs):
        for tok in tokens:
            yield LLMResponseChunk(delta_content=tok)
        if produced is not None:
            produced.set()
        if cancelled is not None:
            try:
                await _never().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

    return _stream


def _install_main_stream(io, stream) -> None:
    """Serve the main model from ``stream``, a ``(model_type, messages, **kwargs)`` chunk generator, through the real model call."""

    async def _stream_async(messages, **kwargs):
        async with aclosing(stream("main", messages, **kwargs)) as chunks:
            async for chunk in chunks:
                yield chunk

    io.engine_registry.llms["main"].wrapped_model.stream_async = _stream_async


async def _collect(async_iter):
    return [chunk async for chunk in async_iter]


def _content_of(chunks):
    """Join the plain content chunks, excluding any error/violation payloads."""
    return "".join(c for c in chunks if isinstance(c, str) and not _is_stream_error_chunk(c))


def _error_chunks(chunks):
    return [c for c in chunks if isinstance(c, str) and _is_stream_error_chunk(c)]


def _wire_stream(iorails, *, input_safe=True, input_after=None, output_safe=True, stream=None):
    """Attach rail mocks and a streaming LLM to an IORails instance; the input rails decide once ``input_after`` is set."""
    iorails.rails_manager.are_tool_results_safe = AsyncMock(return_value=RailResult.allow())
    iorails.rails_manager.is_input_safe = _rails(safe=input_safe, after=input_after)
    iorails.rails_manager.is_output_safe = AsyncMock(
        return_value=(RailResult.allow() if output_safe else RailResult.block(reason="blocked"))
    )
    _install_main_stream(iorails, stream if stream is not None else _token_stream())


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
        for name, model in io.engine_registry.llms.items():
            if isinstance(model, InstrumentedLLMModel) and name != "main":
                model.wrapped_model.generate_async = AsyncMock(side_effect=exc)
        _install_main_stream(io, _token_stream())
        return await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)


def _wrap_gate_source(io, wrap_source) -> None:
    """Make ``io``'s speculative gate read its chunks through ``wrap_source(source)``."""
    gate = io._gate_on_input
    io._gate_on_input = lambda source, *args, **kwargs: gate(wrap_source(source), *args, **kwargs)


def _event_when_gate_reads_stream_end(io) -> asyncio.Event:
    """Return an event set once the speculative gate has read the end of the stream."""
    stream_read = asyncio.Event()

    async def _source(chunks):
        async for chunk in chunks:
            yield chunk
        stream_read.set()

    _wrap_gate_source(io, _source)
    return stream_read


def _event_when_gate_waits_after(io, reads: int) -> asyncio.Event:
    """Return an event set once the speculative gate has read ``reads`` chunks and is waiting for another."""
    waiting = asyncio.Event()

    async def _source(chunks):
        chunks = aiter(chunks)
        for _ in range(reads):
            yield await anext(chunks)
        waiting.set()
        async for chunk in chunks:
            yield chunk

    _wrap_gate_source(io, _source)
    return waiting


def _event_when_gate_reads_an_error(io) -> asyncio.Event:
    """Return an event set once the speculative gate has been woken by an error payload it read during the speculation window."""
    error_read = asyncio.Event()

    async def _source(chunks):
        async for chunk in chunks:
            if _is_stream_error_chunk(chunk):
                _set_once_this_task_ends(error_read)
            yield chunk

    _wrap_gate_source(io, _source)
    return error_read


async def _partial_then_failure(model_type, messages, **kwargs):
    """Mock LLM stream that sends one token, then fails."""
    yield LLMResponseChunk(delta_content="partial")
    raise RuntimeError("LLM died")


def _gate_reads_after(io, event: asyncio.Event) -> None:
    """Make ``io``'s speculative gate wait for ``event`` before it reads its first chunk."""

    async def _source(chunks):
        await event.wait()
        async for chunk in chunks:
            yield chunk

    _wrap_gate_source(io, _source)


def _output_refuses_batch_after_the_release(refused_batch: int, input_finished: asyncio.Event):
    """Output-rail stub that waits for the input rails to finish, then passes each batch until it refuses batch ``refused_batch``."""
    checked = 0

    async def _check(messages, chunk, *, enabled=True):
        nonlocal checked
        checked += 1
        await input_finished.wait()
        if checked == refused_batch:
            return RailResult.block(reason="blocked")
        return RailResult.allow()

    return _check


def _undecided_input_rails(cancelled: asyncio.Event):
    """Input-rail stub that never decides, and sets ``cancelled`` once it is cancelled."""

    async def _check(messages, *, enabled=True):
        try:
            await _never().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    return _check


async def _first_chunk_while_generation_stalls(io, tokens, *, readable=None, tail=(" end",)):
    """Return the first chunk released once generation stalls after ``tokens`` and the gate has read ``readable`` chunks (default: all), then every chunk once generation resumes with ``tail``."""
    resume = asyncio.Event()

    async def _stream_then_stall(model_type, messages, **kwargs):
        for tok in tokens:
            yield LLMResponseChunk(delta_content=tok)
        await resume.wait()
        for tok in tail:
            yield LLMResponseChunk(delta_content=tok)

    gate_waiting = _event_when_gate_waits_after(io, len(tokens) if readable is None else readable)
    _wire_stream(io, input_after=gate_waiting, stream=_stream_then_stall)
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
    @pytest.mark.parametrize("verdict_after_generation", [False, True], ids=["rails-first", "held-then-released"])
    async def test_streaming_pass_delivers_every_token(self, iorails_spec_stream, verdict_after_generation):
        """Passing input rails deliver every token, whether the verdict lands
        before generation starts or after tokens are already held."""
        generation_done = asyncio.Event()
        _wire_stream(
            iorails_spec_stream,
            input_after=generation_done if verdict_after_generation else None,
            stream=_token_stream(produced=generation_done),
        )
        chunks = await _collect(iorails_spec_stream.stream_async(MESSAGES))
        assert _content_of(chunks) == "".join(STREAM_TOKENS)
        assert not _error_chunks(chunks)

    @pytest.mark.asyncio
    async def test_streaming_input_reject_no_leak_and_aborts(self, iorails_spec_stream):
        """Input rails reject: no content leaks, refusal emitted, generation aborted mid-stream."""
        tokens_produced = asyncio.Event()
        generation_cancelled = asyncio.Event()
        _wire_stream(
            iorails_spec_stream,
            input_safe=False,
            input_after=tokens_produced,
            stream=_token_stream(produced=tokens_produced, cancelled=generation_cancelled),
        )
        chunks = await asyncio.wait_for(_collect(iorails_spec_stream.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""  # nothing leaked before the input verdict
        errs = _error_chunks(chunks)
        assert errs and json.loads(errs[0])["error"]["param"] == "input_rails"
        assert generation_cancelled.is_set(), "generation should be aborted, not run to completion"

    @pytest.mark.asyncio
    async def test_streaming_output_early_reject(self, iorails_spec_stream):
        """Output rails reject during speculation: refusal before input verdict, no leak."""
        _wire_stream(iorails_spec_stream, input_after=_never(), output_safe=False)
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
        _wire_stream(io, stream=_token_stream(cancelled=generation_cancelled))
        io.rails_manager.is_input_safe = _undecided_input_rails(input_cancelled)

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        error = json.loads(_error_chunks(chunks)[0])["error"]
        assert error["type"] == "generation_error"
        assert "speculative_max_buffered_chunks" in error["message"]
        assert generation_cancelled.is_set()
        assert input_cancelled.is_set()

    @pytest.mark.asyncio
    async def test_the_overflow_error_reaches_the_caller_after_the_work_is_cancelled(
        self, iorails_spec_stream_small_buffer
    ):
        """Generation and the input rails are cancelled before the overflow error reaches the caller, so a caller that stops reading there leaves nothing running."""
        io = iorails_spec_stream_small_buffer
        produced = asyncio.Event()
        generation_cancelled = asyncio.Event()
        input_cancelled = asyncio.Event()
        _wire_stream(io, stream=_token_stream(produced=produced, cancelled=generation_cancelled))
        io.rails_manager.is_input_safe = _undecided_input_rails(input_cancelled)
        _gate_reads_after(io, produced)

        stream = io.stream_async(MESSAGES)
        try:
            error = await asyncio.wait_for(anext(stream), timeout=3.0)
            cancelled_before_close = (generation_cancelled.is_set(), input_cancelled.is_set())
        finally:
            await stream.aclose()

        assert "speculative_max_buffered_chunks" in json.loads(error)["error"]["message"]
        assert cancelled_before_close == (True, True)

    @pytest.mark.asyncio
    async def test_a_caller_cancelled_while_generation_stops_stays_cancelled(self, iorails_spec_stream_small_buffer):
        """A caller cancelled while the overflow waits for generation to stop gets the cancellation, not the overflow error."""
        io = iorails_spec_stream_small_buffer
        produced = asyncio.Event()
        stopping = asyncio.Event()

        async def _stream_slow_to_stop(model_type, messages, **kwargs):
            for tok in STREAM_TOKENS:
                yield LLMResponseChunk(delta_content=tok)
            produced.set()
            try:
                await _never().wait()
            except asyncio.CancelledError:
                stopping.set()
                await _never().wait()

        _wire_stream(io, stream=_stream_slow_to_stop)
        io.rails_manager.is_input_safe = _undecided_input_rails(asyncio.Event())
        _gate_reads_after(io, produced)
        reader = asyncio.create_task(_collect(io.stream_async(MESSAGES)))
        await asyncio.wait_for(stopping.wait(), timeout=3.0)

        reader.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(reader, timeout=3.0)

    @pytest.mark.asyncio
    async def test_generation_stops_when_the_caller_is_cancelled_again_while_the_stream_closes(
        self, iorails_spec_stream_input_only
    ):
        """Closing a released stream stops generation even when the caller is cancelled again while the gate drains."""
        io = iorails_spec_stream_input_only
        generation_cancelled = asyncio.Event()
        gate_draining = asyncio.Event()
        _wire_stream(io, stream=_token_stream(cancelled=generation_cancelled))

        async def _gate_drain_waits_until_cancelled(tasks, req_id):
            if not gate_draining.is_set():
                gate_draining.set()
                await _never().wait()
            await _cancel_and_drain(tasks, req_id)

        stream = io.stream_async(MESSAGES)
        await asyncio.wait_for(anext(stream), timeout=3.0)
        with patch("nemoguardrails.guardrails.iorails._cancel_and_drain", _gate_drain_waits_until_cancelled):
            closing = asyncio.create_task(stream.aclose())
            await asyncio.wait_for(gate_draining.wait(), timeout=3.0)
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing

        assert generation_cancelled.is_set()

    @pytest.mark.asyncio
    async def test_an_output_rail_error_before_the_input_verdict_gives_way_to_an_input_block(self, iorails_spec_stream):
        """An output rail that raises before the input rails block stops generation, then ends the stream with the input refusal, as without speculation."""
        io = iorails_spec_stream
        generation_cancelled = asyncio.Event()

        async def _output_rail_raises(messages, chunk, *, enabled=True):
            raise LLMCallException("content filter", status=400)

        _wire_stream(
            io, input_safe=False, input_after=generation_cancelled, stream=_token_stream(cancelled=generation_cancelled)
        )
        io.rails_manager.is_output_safe = _output_rail_raises

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        assert json.loads(_error_chunks(chunks)[0])["error"]["param"] == "input_rails"

    @pytest.mark.asyncio
    async def test_an_output_rail_error_before_a_passing_input_verdict_is_raised(self, iorails_spec_stream):
        """An output rail that raises before the input rails pass stops generation, then ends the stream with that error, as without speculation."""
        io = iorails_spec_stream
        generation_cancelled = asyncio.Event()

        async def _output_rail_raises(messages, chunk, *, enabled=True):
            raise LLMCallException("content filter", status=400)

        _wire_stream(io, input_after=generation_cancelled, stream=_token_stream(cancelled=generation_cancelled))
        io.rails_manager.is_output_safe = _output_rail_raises

        with pytest.raises(LLMCallException, match="content filter"):
            await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

    @pytest.mark.asyncio
    async def test_the_input_refusal_reaches_the_caller_after_the_output_check_is_cancelled(self, iorails_spec_stream):
        """An output-rail check still running when the input rails reject is cancelled, with generation, before the refusal reaches the caller, so the request counts one block."""
        io = iorails_spec_stream
        output_started = asyncio.Event()
        produced = asyncio.Event()
        output_cancelled = asyncio.Event()
        generation_cancelled = asyncio.Event()

        async def _output_check_until_cancelled(messages, chunk, *, enabled=True):
            output_started.set()
            try:
                await _never().wait()
            except asyncio.CancelledError:
                output_cancelled.set()
                raise

        async def _reject_once_the_output_check_runs(messages, *, enabled=True):
            await output_started.wait()
            await produced.wait()
            return RailResult.block(reason="unsafe")

        _wire_stream(io, stream=_token_stream(produced=produced, cancelled=generation_cancelled))
        io.rails_manager.is_output_safe = _output_check_until_cancelled
        io.rails_manager.is_input_safe = _reject_once_the_output_check_runs
        io._metrics_enabled = True

        stream = io.stream_async(MESSAGES)
        with patch("nemoguardrails.guardrails.iorails.record_request_blocked") as blocked:
            try:
                refusal = await asyncio.wait_for(anext(stream), timeout=3.0)
                cancelled_before_close = (output_cancelled.is_set(), generation_cancelled.is_set())
            finally:
                await stream.aclose()

        assert json.loads(refusal)["error"]["param"] == "input_rails"
        assert cancelled_before_close == (True, True)
        blocked.assert_called_once_with(RailDirection.INPUT)

    @pytest.mark.asyncio
    async def test_an_output_rail_check_that_raises_when_cancelled_is_logged(self, iorails_spec_stream, caplog_iorails):
        """An output-rail check that raises while the input refusal cancels it is logged, and the refusal still ends the stream."""
        io = iorails_spec_stream
        output_started = asyncio.Event()

        async def _output_raises_when_cancelled(messages, chunk, *, enabled=True):
            output_started.set()
            try:
                await _never().wait()
            except asyncio.CancelledError:
                raise LLMServerError(503, "output rail down")

        _wire_stream(io, input_safe=False, input_after=output_started)
        io.rails_manager.is_output_safe = _output_raises_when_cancelled

        with caplog_iorails.at_level("WARNING", logger="nemoguardrails.guardrails.iorails"):
            chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert [json.loads(c)["error"]["param"] for c in chunks] == ["input_rails"]
        assert any("Speculative task raised during cleanup" in rec.message for rec in caplog_iorails.records)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rail_exc", [None, RuntimeError("rail down")], ids=["input-reject", "input-rail-failure"])
    async def test_a_generation_error_the_input_verdict_overtakes_is_not_recorded(self, iorails_spec_stream, rail_exc):
        """A main-model failure that the input verdict overtakes is not counted: the request records only the block or the rail failure the caller sees."""
        io = iorails_spec_stream
        output_started = asyncio.Event()
        generation_error_reported = asyncio.Event()

        def _payload_reporting_the_generation_error(exc):
            generation_error_reported.set()
            return build_streaming_error_payload(exc)

        async def _stream_then_fail(model_type, messages, **kwargs):
            for tok in STREAM_TOKENS[:3]:
                yield LLMResponseChunk(delta_content=tok)
            await output_started.wait()
            raise RuntimeError("LLM died")

        async def _output_check_until_cancelled(messages, chunk, *, enabled=True):
            output_started.set()
            await _never().wait()

        async def _input_verdict_after_the_generation_error(messages, *, enabled=True):
            await generation_error_reported.wait()
            if rail_exc is not None:
                raise rail_exc
            return RailResult.block(reason="unsafe")

        _wire_stream(io, stream=_stream_then_fail)
        io.rails_manager.is_output_safe = _output_check_until_cancelled
        io.rails_manager.is_input_safe = _input_verdict_after_the_generation_error
        io._metrics_enabled = True

        with (
            patch(
                "nemoguardrails.guardrails.iorails.build_streaming_error_payload",
                side_effect=_payload_reporting_the_generation_error,
            ),
            patch("nemoguardrails.guardrails.iorails.record_request_error") as request_errors,
        ):
            chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        error = json.loads(_error_chunks(chunks)[0])["error"]
        if rail_exc is None:
            assert error["param"] == "input_rails"
            request_errors.assert_not_called()
        else:
            assert "rail down" in error["message"]
            request_errors.assert_called_once_with(rail_exc)

    @pytest.mark.asyncio
    async def test_a_generation_error_after_the_release_is_recorded_once(self, iorails_spec_stream_input_only):
        """A main-model failure after the input rails passed ends the stream with the generation error and counts it once."""
        io = iorails_spec_stream_input_only
        input_finished = asyncio.Event()

        async def _stream_fails_after_the_verdict(model_type, messages, **kwargs):
            yield LLMResponseChunk(delta_content="partial")
            await input_finished.wait()
            raise RuntimeError("LLM died")

        _wire_stream(io, stream=_stream_fails_after_the_verdict)
        io.rails_manager.is_input_safe = _rails(finished=input_finished)
        io._metrics_enabled = True

        with patch("nemoguardrails.guardrails.iorails.record_request_error") as request_errors:
            chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == "partial"
        assert json.loads(_error_chunks(chunks)[0])["error"]["type"] == "generation_error"
        assert [str(call.args[0].inner_exception) for call in request_errors.call_args_list] == ["LLM died"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("refused_batch", "released"), [(1, ""), (2, "Hello from the")], ids=["pending-read", "later-read"]
    )
    async def test_an_output_refusal_after_the_release_stops_generation_first(
        self, iorails_spec_stream, refused_batch, released
    ):
        """An output-rail refusal after the input rails passed stops generation before it reaches the caller, whether the gate was reading that batch at the release or read it later."""
        io = iorails_spec_stream
        input_finished = asyncio.Event()
        generation_cancelled = asyncio.Event()
        _wire_stream(io, stream=_token_stream(cancelled=generation_cancelled))
        io.rails_manager.is_input_safe = _rails(finished=input_finished)
        io.rails_manager.is_output_safe = _output_refuses_batch_after_the_release(refused_batch, input_finished)

        stream = io.stream_async(MESSAGES)
        chunks = []
        try:
            while not _error_chunks(chunks):
                chunks.append(await asyncio.wait_for(anext(stream), timeout=3.0))
            stopped_before_the_refusal = generation_cancelled.is_set()
        finally:
            await stream.aclose()

        assert _content_of(chunks) == released
        assert json.loads(chunks[-1])["error"]["param"] == "output_rails"
        assert stopped_before_the_refusal

    @pytest.mark.asyncio
    async def test_streaming_verdict_releases_held_chunks_while_generation_stalls(self, iorails_spec_stream_input_only):
        """Held chunks reach the caller as soon as the input rails pass, without waiting for another chunk."""
        first, chunks = await _first_chunk_while_generation_stalls(iorails_spec_stream_input_only, ["Hello", " there"])

        assert first == "Hello"
        assert _content_of(chunks) == "Hello there end"

    @pytest.mark.asyncio
    async def test_streaming_ends_cleanly_when_generation_stops_after_the_release(self, iorails_spec_stream_input_only):
        """Generation that ends right after the verdict released its held chunks closes the stream with every chunk delivered."""
        first, chunks = await _first_chunk_while_generation_stalls(
            iorails_spec_stream_input_only, ["Hello", " there"], tail=()
        )

        assert first == "Hello"
        assert chunks == ["Hello", " there"]

    @pytest.mark.asyncio
    async def test_streaming_verdict_releases_validated_chunks_while_generation_stalls(self, iorails_spec_stream):
        """Output-rail-validated chunks reach the caller as soon as the input rails pass, without waiting for another batch."""
        tokens = [f"t{i} " for i in range(6)]
        # The rolling buffer (chunk_size 3, context_size 1) keeps the last token back for its next batch.
        first, chunks = await _first_chunk_while_generation_stalls(iorails_spec_stream, tokens, readable=5)

        assert first == "t0 "
        assert _content_of(chunks) == "".join(tokens) + " end"

    @pytest.mark.asyncio
    async def test_streaming_input_only_buffer_and_release(self, iorails_spec_stream_input_only):
        """No output rails: raw tokens are held until input passes, then released."""
        generation_done = asyncio.Event()
        _wire_stream(
            iorails_spec_stream_input_only, input_after=generation_done, stream=_token_stream(produced=generation_done)
        )
        chunks = await _collect(iorails_spec_stream_input_only.stream_async(MESSAGES))
        assert _content_of(chunks) == "".join(STREAM_TOKENS)

    @pytest.mark.asyncio
    async def test_streaming_input_only_reject_no_leak(self, iorails_spec_stream_input_only):
        """No output rails + input reject: no raw tokens leak, refusal emitted."""
        generation_done = asyncio.Event()
        _wire_stream(
            iorails_spec_stream_input_only,
            input_safe=False,
            input_after=generation_done,
            stream=_token_stream(produced=generation_done),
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
        _install_main_stream(io, _token_stream())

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
        main_stream = MagicMock(side_effect=_token_stream())
        _install_main_stream(io, main_stream)

        chunks = await _collect(io.stream_async(MESSAGES))

        assert json.loads(_error_chunks(chunks)[0])["error"]["param"] == "tool_result_rails"
        io.rails_manager.is_input_safe.assert_not_called()
        main_stream.assert_not_called()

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
            (LLMCallException("boom", status=503), "downstream_error", 503),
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
        _install_main_stream(io, _token_stream())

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
            (lambda: LLMServerError(503, "upstream down"), "downstream_error"),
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
        stream_read = _event_when_gate_reads_stream_end(io)

        async def _verdict_after_stream_end(messages, *, enabled=True):
            await stream_read.wait()
            if exc:
                raise exc
            return RailResult.block(reason="unsafe")

        _wire_stream(io)
        io.rails_manager.is_input_safe = _verdict_after_stream_end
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
    @pytest.mark.parametrize("rail_exc", [None, RuntimeError("rail down")], ids=["input-reject", "input-rail-failure"])
    async def test_a_generation_error_read_before_the_input_verdict_gives_way_to_it(
        self, iorails_spec_stream_input_only, rail_exc
    ):
        """A main-model failure the gate reads while the input rails are pending waits for their verdict, so the caller sees and the request counts only the block or the rail failure."""
        io = iorails_spec_stream_input_only
        error_read = _event_when_gate_reads_an_error(io)

        async def _input_verdict_after_the_error_is_read(messages, *, enabled=True):
            await error_read.wait()
            if rail_exc is not None:
                raise rail_exc
            return RailResult.block(reason="unsafe")

        _wire_stream(io, stream=_partial_then_failure)
        io.rails_manager.is_input_safe = _input_verdict_after_the_error_is_read
        io._metrics_enabled = True

        with (
            patch("nemoguardrails.guardrails.iorails.record_request_blocked") as blocked,
            patch("nemoguardrails.guardrails.iorails.record_request_error") as request_errors,
        ):
            chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        [error] = [json.loads(c)["error"] for c in _error_chunks(chunks)]
        if rail_exc is None:
            assert error["param"] == "input_rails"
            assert blocked.call_count == 1
            request_errors.assert_not_called()
        else:
            assert "rail down" in error["message"]
            request_errors.assert_called_once_with(rail_exc)

    @pytest.mark.asyncio
    async def test_a_generation_error_read_before_a_passing_input_verdict_follows_the_held_chunks(
        self, iorails_spec_stream_input_only
    ):
        """A main-model failure the gate reads while the input rails are pending reaches the caller after the held chunks once the input rails pass, as without speculation, and counts once."""
        io = iorails_spec_stream_input_only
        error_read = _event_when_gate_reads_an_error(io)
        _wire_stream(io, input_after=error_read, stream=_partial_then_failure)
        io._metrics_enabled = True

        with patch("nemoguardrails.guardrails.iorails.record_request_error") as request_errors:
            chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert chunks[:-1] == ["partial"]
        assert json.loads(chunks[-1])["error"]["type"] == "generation_error"
        assert [str(call.args[0].inner_exception) for call in request_errors.call_args_list] == ["LLM died"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "content", [_STRING_ERROR_TEXT, _INTERNAL_ERROR_TEXT], ids=["string-error", "internal-error"]
    )
    async def test_streaming_error_shaped_content_is_not_an_error_chunk(self, iorails_spec_stream_input_only, content):
        """Model content shaped like an error payload, even one the engine writes, is held for the input verdict and released as content."""
        io = iorails_spec_stream_input_only
        gate_waiting = _event_when_gate_waits_after(io, 1)
        _wire_stream(io, input_after=gate_waiting, stream=_token_stream(tokens=[content, " after"]))

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert [c for c in chunks if isinstance(c, str)] == [content, " after"]

    @pytest.mark.asyncio
    async def test_error_shaped_model_text_stays_behind_an_input_block(self, iorails_spec_stream_input_only):
        """Model text shaped like an error payload the engine writes waits for the input verdict, so an input block drops it."""
        io = iorails_spec_stream_input_only
        gate_waiting = _event_when_gate_waits_after(io, 1)
        _wire_stream(
            io,
            input_safe=False,
            input_after=gate_waiting,
            stream=_token_stream(tokens=[_INTERNAL_ERROR_TEXT, " after"]),
        )

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        assert [c for c in chunks if "MODEL_TEXT" in c] == []
        assert [json.loads(c)["error"]["param"] for c in _error_chunks(chunks)] == ["input_rails"]

    @pytest.mark.asyncio
    async def test_streaming_both_rails_reject_first_rejector_wins(self, iorails_spec_stream):
        """Unsafe input AND unsafe output: whichever lands first wins, cleanly.

        Output rails run on the first buffered batch while input rails are still
        pending, so output rejects first and short-circuits before the input
        verdict — one error chunk, no leak, no second refusal appended.
        """
        output_rejected = asyncio.Event()

        async def _output_rejects(messages, chunk, *, enabled=True):
            output_rejected.set()
            return RailResult.block(reason="blocked")

        _wire_stream(iorails_spec_stream, input_safe=False, input_after=output_rejected)
        iorails_spec_stream.rails_manager.is_output_safe = _output_rejects
        chunks = await asyncio.wait_for(_collect(iorails_spec_stream.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == ""
        errs = _error_chunks(chunks)
        assert len(errs) == 1, "exactly one rejection should reach the client"
        assert json.loads(errs[0])["error"]["param"] == "output_rails"

    @pytest.mark.asyncio
    async def test_output_rails_check_every_batch_before_the_input_verdict(self, iorails_spec_stream):
        """Output rails sit upstream of the hold buffer, so they check batches while the input verdict is pending rather than in a burst at release."""
        trace = []
        stream_read = _event_when_gate_reads_stream_end(iorails_spec_stream)

        async def _output(messages, chunk, *, enabled=True):
            trace.append("output_rails")
            return RailResult.allow()

        async def _input_after_stream_end(messages, *, enabled=True):
            await stream_read.wait()
            trace.append("input_rails")
            return RailResult.allow()

        tokens = [f"tok{i} " for i in range(30)]
        _wire_stream(iorails_spec_stream, stream=_token_stream(tokens=tokens))
        iorails_spec_stream.rails_manager.is_output_safe = _output
        iorails_spec_stream.rails_manager.is_input_safe = _input_after_stream_end

        chunks = await asyncio.wait_for(_collect(iorails_spec_stream.stream_async(MESSAGES)), timeout=3.0)

        assert _content_of(chunks) == "".join(tokens)
        assert trace.count("output_rails") >= 3, "need several batches to show where they ran"
        assert trace[-1] == "input_rails", f"output rails ran after the input verdict: {trace}"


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
        _wire_stream(iorails_spec_stream_tracing)
        await _collect(iorails_spec_stream_tracing.stream_async(MESSAGES))

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.mode_active"] is True
        assert attrs["speculative_generation.first_rejector"] == "none"
        assert attrs["speculative_generation.first_completed"] == "input_rails"
        assert attrs["speculative_generation.output_rails_early_reject"] is False
        assert attrs["speculative_generation.time_saved_ms"] == attrs["speculative_generation.overlap_ms"]

    @pytest.mark.asyncio
    async def test_streaming_input_reject_span_attrs(self, iorails_spec_stream_tracing, span_exporter):
        """Input reject: first_rejector=input_rails, generation cancelled."""
        tokens_produced = asyncio.Event()
        _wire_stream(
            iorails_spec_stream_tracing,
            input_safe=False,
            input_after=tokens_produced,
            stream=_token_stream(produced=tokens_produced, cancelled=asyncio.Event()),
        )
        await asyncio.wait_for(_collect(iorails_spec_stream_tracing.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_rejector"] == "input_rails"
        assert attrs["speculative_generation.cancellation_event"] == "generation_cancelled"

    @pytest.mark.asyncio
    async def test_a_stream_closed_at_the_input_refusal_records_the_held_chunks(
        self, iorails_spec_stream_tracing, span_exporter
    ):
        """A caller that closes the stream at the input refusal still gets the held-chunk count on the request span."""
        output_checked = asyncio.Event()

        async def _output_check(messages, chunk, *, enabled=True):
            output_checked.set()
            return RailResult.allow()

        _wire_stream(
            iorails_spec_stream_tracing,
            input_safe=False,
            input_after=output_checked,
            stream=_token_stream(cancelled=asyncio.Event()),
        )
        iorails_spec_stream_tracing.rails_manager.is_output_safe = _output_check

        stream = iorails_spec_stream_tracing.stream_async(MESSAGES)
        try:
            await asyncio.wait_for(anext(stream), timeout=3.0)
        finally:
            await stream.aclose()

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_rejector"] == "input_rails"
        assert "speculative_generation.output_rails_speculation_chunks" in attrs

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
        _wire_stream(iorails_spec_stream_tracing, input_after=_never(), output_safe=False)
        await asyncio.wait_for(_collect(iorails_spec_stream_tracing.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_rejector"] == "output_rails"
        assert attrs["speculative_generation.first_completed"] == "output_rails"
        assert attrs["speculative_generation.output_rails_early_reject"] is True
        assert attrs["speculative_generation.cancellation_event"] == "input_rails_cancelled"

    @pytest.mark.asyncio
    async def test_an_output_refusal_after_the_release_span_attrs(self, iorails_spec_stream_tracing, span_exporter):
        """An output-rail refusal after the input rails passed names the output rails as the rejector and saves no time."""
        io = iorails_spec_stream_tracing
        input_finished = asyncio.Event()
        _wire_stream(io)
        io.rails_manager.is_input_safe = _rails(finished=input_finished)
        io.rails_manager.is_output_safe = _output_refuses_batch_after_the_release(1, input_finished)

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert [json.loads(c)["error"]["param"] for c in _error_chunks(chunks)] == ["output_rails"]
        assert attrs["speculative_generation.first_completed"] == "input_rails"
        assert attrs["speculative_generation.first_rejector"] == "output_rails"
        assert attrs["speculative_generation.output_rails_early_reject"] is False
        assert attrs["speculative_generation.time_saved_ms"] == 0.0

    @pytest.mark.asyncio
    async def test_an_output_rail_error_raised_after_a_passing_input_verdict_saves_no_time(
        self, iorails_spec_stream_tracing, span_exporter
    ):
        """An output rail that raises before the input rails pass ends the request with that error, so it saves no time."""
        io = iorails_spec_stream_tracing
        generation_cancelled = asyncio.Event()

        async def _output_rail_raises(messages, chunk, *, enabled=True):
            raise LLMCallException("content filter", status=400)

        _wire_stream(io, input_after=generation_cancelled, stream=_token_stream(cancelled=generation_cancelled))
        io.rails_manager.is_output_safe = _output_rail_raises

        with pytest.raises(LLMCallException, match="content filter"):
            await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_rejector"] == "none"
        assert attrs["speculative_generation.time_saved_ms"] == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failed_batch", [1, 2], ids=["pending-read", "later-read"])
    async def test_an_output_rail_error_after_the_release_saves_no_time(
        self, iorails_spec_stream_tracing, span_exporter, failed_batch
    ):
        """An output rail that raises after the input rails passed ends the request with that error, so it saves no time."""
        io = iorails_spec_stream_tracing
        input_finished = asyncio.Event()
        checked = 0

        async def _output_rail_raises_on_the_failed_batch(messages, chunk, *, enabled=True):
            nonlocal checked
            checked += 1
            await input_finished.wait()
            if checked == failed_batch:
                raise LLMCallException("content filter", status=400)
            return RailResult.allow()

        _wire_stream(io)
        io.rails_manager.is_input_safe = _rails(finished=input_finished)
        io.rails_manager.is_output_safe = _output_rail_raises_on_the_failed_batch

        with pytest.raises(LLMCallException, match="content filter"):
            await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.first_rejector"] == "none"
        assert attrs["speculative_generation.time_saved_ms"] == 0.0

    @pytest.mark.asyncio
    async def test_a_tool_call_block_after_the_release_saves_no_time(self, iorails_spec_stream_tracing, span_exporter):
        """A tool-call rail block after the input rails passed refuses the request, so it saves no time."""
        io = iorails_spec_stream_tracing
        generation_done = asyncio.Event()

        async def _tool_call_stream(model_type, messages, **kwargs):
            yield LLMResponseChunk(delta_tool_calls=[_WEATHER_CALL])
            generation_done.set()

        _wire_stream(io, input_after=generation_done, stream=_tool_call_stream)
        io.rails_manager.are_tool_calls_safe = AsyncMock(return_value=RailResult.block(reason="disallowed tool"))

        chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        attrs = await self._request_attrs(span_exporter)
        assert [json.loads(c)["error"]["param"] for c in _error_chunks(chunks)] == ["tool_call_rails"]
        assert attrs["speculative_generation.time_saved_ms"] == 0.0

    @pytest.mark.asyncio
    async def test_a_stream_cancelled_before_the_input_verdict_saves_no_time(
        self, iorails_spec_stream_tracing, span_exporter
    ):
        """A caller that cancels the stream before the input verdict abandons the request, so it saves no time."""
        io = iorails_spec_stream_tracing
        gate_waiting = _event_when_gate_waits_after(io, 1)
        _wire_stream(io, input_after=_never(), stream=_token_stream(cancelled=asyncio.Event()))
        reader = asyncio.create_task(_collect(io.stream_async(MESSAGES)))
        await asyncio.wait_for(gate_waiting.wait(), timeout=3.0)

        reader.cancel()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(reader, timeout=3.0)
        attrs = await self._request_attrs(span_exporter)
        assert attrs["speculative_generation.time_saved_ms"] == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("input_passes", [False, True], ids=["input-pending", "input-passed"])
    async def test_a_generation_error_behind_an_output_refusal_is_not_recorded(
        self, iorails_spec_stream_tracing, span_exporter, input_passes
    ):
        """A main-model failure queued behind an output-rail refusal never reaches the caller, so the request records the block and no error."""
        io = iorails_spec_stream_tracing
        output_started = asyncio.Event()
        generation_error_reported = asyncio.Event()
        input_finished = asyncio.Event()

        def _payload_reporting_the_generation_error(exc):
            generation_error_reported.set()
            return build_streaming_error_payload(exc)

        async def _stream_then_fail(model_type, messages, **kwargs):
            for tok in STREAM_TOKENS[:3]:
                yield LLMResponseChunk(delta_content=tok)
            await output_started.wait()
            raise RuntimeError("LLM died")

        async def _input_passes_after_the_generation_error(messages, *, enabled=True):
            _set_once_this_task_ends(input_finished)
            await generation_error_reported.wait()
            return RailResult.allow()

        refuse_after = input_finished if input_passes else generation_error_reported

        async def _output_refuses_after_the_generation_error(messages, chunk, *, enabled=True):
            output_started.set()
            await refuse_after.wait()
            return RailResult.block(reason="blocked")

        _wire_stream(io, input_after=_never(), stream=_stream_then_fail)
        if input_passes:
            io.rails_manager.is_input_safe = _input_passes_after_the_generation_error
        io.rails_manager.is_output_safe = _output_refuses_after_the_generation_error
        io._metrics_enabled = True

        with (
            patch(
                "nemoguardrails.guardrails.iorails.build_streaming_error_payload",
                side_effect=_payload_reporting_the_generation_error,
            ),
            patch("nemoguardrails.guardrails.iorails.record_request_error") as request_errors,
        ):
            chunks = await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        request_span = next(s for s in span_exporter.get_finished_spans() if s.name == "guardrails.request")
        assert [json.loads(c)["error"]["param"] for c in _error_chunks(chunks)] == ["output_rails"]
        assert request_span.status.status_code != StatusCode.ERROR
        assert dict(request_span.attributes)["speculative_generation.first_rejector"] == "output_rails"
        request_errors.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("input_safe", "first_rejector"), [(False, "input_rails"), (True, "none")], ids=["input-reject", "input-pass"]
    )
    async def test_a_generation_error_read_before_the_input_verdict_span_attrs(
        self, iorails_spec_stream_tracing, span_exporter, input_safe, first_rejector
    ):
        """A main-model failure read before the input verdict cancels nothing, and the verdict decides whether the request records a block or the error."""
        io = iorails_spec_stream_tracing
        error_read = _event_when_gate_reads_an_error(io)
        _wire_stream(io, input_safe=input_safe, input_after=error_read, stream=_partial_then_failure)

        await asyncio.wait_for(_collect(io.stream_async(MESSAGES)), timeout=3.0)

        request_span = next(s for s in span_exporter.get_finished_spans() if s.name == "guardrails.request")
        attrs = dict(request_span.attributes)
        assert attrs["speculative_generation.first_completed"] == "generation"
        assert attrs["speculative_generation.cancellation_event"] == "none"
        assert attrs["speculative_generation.first_rejector"] == first_rejector
        assert attrs["speculative_generation.time_saved_ms"] == 0.0
        if input_safe:
            assert request_span.status.status_code == StatusCode.ERROR
        else:
            assert request_span.status.status_code != StatusCode.ERROR

    @pytest.mark.asyncio
    async def test_streaming_gen_first_rail_error_span_attrs(self, iorails_spec_stream_tracing, span_exporter):
        """A rail raising *after* the stream ended: generation completed first
        and nothing was cancelled, so neither may be reported as if the verdict
        had landed mid-stream."""

        stream_read = _event_when_gate_reads_stream_end(iorails_spec_stream_tracing)

        async def _raise_after_stream_end(messages, *, enabled=True):
            await stream_read.wait()
            raise RuntimeError("boom")

        _wire_stream(iorails_spec_stream_tracing)
        iorails_spec_stream_tracing.rails_manager.is_input_safe = _raise_after_stream_end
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
        assert 1 <= attrs["speculative_generation.release_queue_chunk_count"] <= len(STREAM_TOKENS)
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
