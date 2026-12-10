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

"""Optimized IORails Engine for specific guardrail configurations.

This module provides an optimized inference path for guardrail configurations that
only use specific supported flows (input/output content safety). For configurations
outside this supported set, the standard LLMRails engine should be used instead.
"""

import asyncio
import json
import logging
import time
import warnings
from collections.abc import AsyncGenerator, AsyncIterator, Iterable
from contextlib import nullcontext
from dataclasses import dataclass, field
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

from nemoguardrails.actions.actions import registered_action_name
from nemoguardrails.actions.rail_outcome import TransformTarget
from nemoguardrails.base_guardrails import BaseGuardrails
from nemoguardrails.exceptions import (
    InvalidCheckRequestError,
    NonStreamingWorkQueueFullError,
    RailTypeNotConfiguredError,
    StreamingCapacityExceededError,
    StreamingNotSupportedError,
)
from nemoguardrails.guardrails._lifecycle import rollback_startup
from nemoguardrails.guardrails.async_work_queue import AsyncWorkQueue
from nemoguardrails.guardrails.compiled_rail import (
    RailCompilationError,
    RailDependencies,
    compile_rail,
    unservable_reason,
)
from nemoguardrails.guardrails.guardrails_types import (
    LLMMessage,
    LLMMessages,
    RailCallRecord,
    RailDirection,
    RailResult,
    TimedLLMResponse,
    client_reason,
    current_user_turn_index,
    display_reason,
    get_request_id,
    rewrite_user_message,
    serialize_prompt,
    truncate,
)
from nemoguardrails.guardrails.model_runtime import ModelRuntime
from nemoguardrails.guardrails.rails_manager import RailsManager
from nemoguardrails.guardrails.telemetry import (
    are_metrics_enabled,
    get_tracer,
    is_content_capture_enabled,
    is_tracing_enabled,
    record_nonstream_rejected,
    record_request_blocked,
    record_request_error,
    record_span_error,
    record_stream_rejected,
    register_nonstream_saturation_gauges,
    request_metrics,
    set_request_content,
    set_speculative_span_attrs,
    stream_active_metric,
    traced_request,
)
from nemoguardrails.guardrails.tool_parsing import parse_tool_definitions
from nemoguardrails.llm.call import stream_chunk_metadata
from nemoguardrails.llm.clients._errors import build_streaming_error_payload
from nemoguardrails.llm.models.resources import resolve_model_resources
from nemoguardrails.llm.taskmanager import LLMTaskManager
from nemoguardrails.logging.explain import LLMCallInfo
from nemoguardrails.manifests import RailDirection as SurfaceDirection
from nemoguardrails.manifests import normalize_configured_surface_name
from nemoguardrails.patch_asyncio import check_sync_call_from_async_loop
from nemoguardrails.rails.llm.buffer import get_buffer_strategy
from nemoguardrails.rails.llm.config import IORAILS_GLOBAL_TOOL_FLOWS, RailsConfig, _get_flow_name
from nemoguardrails.rails.llm.config_hooks import initialize_config_modules, load_config_modules
from nemoguardrails.rails.llm.options import (
    TOOL_RAIL_TYPES,
    ActivatedRail,
    ExecutedAction,
    GenerationLog,
    GenerationOptions,
    GenerationResponse,
    GenerationStats,
    RailsResult,
    RailStatus,
    RailType,
)
from nemoguardrails.streaming import END_OF_STREAM, StreamingHandler
from nemoguardrails.tracing.constants import GuardrailsAttributes
from nemoguardrails.types import LLMModel, LLMResponse, LLMResponseChunk, ToolCall, ToolCallChunk

if TYPE_CHECKING:
    from opentelemetry.trace import Span

log = logging.getLogger(__name__)

REFUSAL_MESSAGE = "I'm sorry, I can't respond to that."

# What a rail that *broke* renders, as distinct from one that decided to block. The literal
# mirrors the sentence LLMRails utters for a failed action, so the same provider outage reads
# identically whichever engine served the request; changing one without the other splits them
# again. See the "inform internal error occurred" intent in the two Colang runtimes.
INTERNAL_ERROR_MESSAGE = "I'm sorry, an internal error has occurred."

# Concurrency budgets for the non-streaming AsyncWorkQueue:
# NONSTREAM_QUEUE_DEPTH      — max pending items before submit raises QueueFull
# NONSTREAM_MAX_CONCURRENCY  — max concurrent worker tasks draining the queue
NONSTREAM_QUEUE_DEPTH = 256
NONSTREAM_MAX_CONCURRENCY = 256

# Concurrency budget for streaming requests (separate from the non-streaming
# AsyncWorkQueue — streams have no admission buffer, just fail-fast on the
# semaphore).
STREAM_MAX_CONCURRENCY = 256


class _StreamErrorPayload(str):
    """An error or refusal payload the engine wrote into a stream, which model text never is, whatever its shape."""


def _stream_error_payload(exc: BaseException) -> _StreamErrorPayload:
    """The payload that ends a stream on ``exc``."""
    return _StreamErrorPayload(build_streaming_error_payload(exc))


def _is_stream_error_chunk(chunk: Union[str, dict]) -> bool:
    """True when a chunk, or the text of a ``{"text": ...}`` frame, is an error or refusal payload the engine wrote."""
    text = chunk.get("text") if isinstance(chunk, dict) else chunk
    # The type, not the shape: model text shaped like a payload must not end the stream ahead of the rails.
    return isinstance(text, _StreamErrorPayload)


@dataclass(frozen=True, slots=True)
class _RailFailure:
    """An exception that escaped the input rails, such as an HTTP error status a rail re-raised."""

    exc: BaseException


# Returned by ``anext`` once a stream is exhausted, so a racing task need not raise StopAsyncIteration.
_END_OF_CHUNKS = object()


class SpeculationBufferOverflowError(Exception):
    """Generation filled the speculative release buffer before the input rails decided."""


async def _cancel_and_drain(tasks: Iterable[Optional[asyncio.Future]], req_id: str) -> None:
    """Cancel the tasks still running, then wait for all of them, logging any exception other than the cancellation."""
    running = [task for task in tasks if task is not None]
    for task in running:
        task.cancel()
    # asyncio.wait, unlike awaiting each task, lets a cancellation of the caller propagate.
    await asyncio.wait(running)
    for task in running:
        if not task.cancelled() and task.exception() is not None:
            log.warning("[%s] Speculative task raised during cleanup", req_id, exc_info=task.exception())


def _stream_error_field(chunk: Union[str, dict], field: str) -> Optional[str]:
    """Return ``error.<field>`` from a chunk already accepted by ``_is_stream_error_chunk``.

    That predicate guarantees a parseable ``{"error": {...}}`` payload, so the
    only case left is a field the payload does not carry.  Keep the guard at the
    call site: this raises on anything else.
    """
    text = chunk["text"] if isinstance(chunk, dict) else chunk
    return json.loads(text)["error"].get(field)


def _is_output_refusal(chunk: Union[str, dict]) -> bool:
    """True when an error chunk is the output rails' refusal rather than a generation error."""
    return _stream_error_field(chunk, "param") == "output_rails"


def _serialize_tool_calls(tool_calls: list[ToolCall]) -> list[dict]:
    """Serialize ToolCall objects to OpenAI /chat/completions shape.

    ``function.arguments`` is emitted as a JSON string (OpenAI-native) rather
    than the canonical dict carried internally, so the output round-trips
    through OpenAI-compatible clients.
    """
    return [
        {
            "id": tool_call.id,
            "type": tool_call.type,
            "function": {
                "name": tool_call.function.name,
                "arguments": json.dumps(tool_call.function.arguments),
            },
        }
        for tool_call in tool_calls
    ]


def _frame_for_stream(payload: str, include_metadata: Optional[bool]) -> Union[str, dict]:
    """Frame a directly-yielded payload to match the surrounding stream's chunk shape.

    Returns a ``{"text": payload}`` dict under ``include_metadata``, the raw string
    otherwise — the same wrapping the StreamingHandler applies to ``push_chunk``'d
    strings, so terminal and block chunks that bypass the handler stay shape-consistent.
    """
    return {"text": payload} if include_metadata else payload


def _build_assistant_message(content: str, tool_calls: Optional[list[ToolCall]]) -> LLMMessage:
    """Build the assistant message returned by ``generate``.

    Without tool calls this is the existing ``{"role", "content"}`` shape. With
    tool calls present, the calls are serialized to OpenAI shape and ``content``
    is set to ``None`` when empty, matching the OpenAI assistant-message contract.
    """
    if not tool_calls:
        return {"role": "assistant", "content": content}
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": _serialize_tool_calls(tool_calls),
    }


def _build_llm_metadata(response: LLMResponse) -> Optional[dict]:
    """Return the main call's ``provider_metadata`` verbatim (LLMRails mirror).

    A pure passthrough — token usage lives in ``log`` (``log.llm_calls`` / ``log.stats``),
    not here, matching LLMRails. Returns ``None`` when the main call carried no metadata.
    """
    return dict(response.provider_metadata or {}) or None


def _make_generation_record(
    timed: TimedLLMResponse,
    provider_name: Optional[str],
    prompt: Optional[str],
) -> RailCallRecord:
    """Represent the main generation call as a ``RailCallRecord`` (rail_type "generation").

    Unifies the main call with the rail calls so the log builder can treat every LLM call
    the same way. ``prompt`` is the serialized main-model messages; ``completion`` is the
    response content. Timing comes from ``timed``: ``started_at``/``finished_at`` are
    wall-clock timestamps and ``duration`` is a monotonic delta.
    """
    response = timed.response
    return RailCallRecord(
        flow="generation",
        rail_type="generation",
        is_safe=True,
        made_call=True,
        action_name="generate_bot_message",
        task="general",
        request_id=response.request_id,
        usage=response.usage,
        llm_model_name=response.model,
        llm_provider_name=provider_name,
        prompt=prompt,
        completion=response.content,
        started_at=timed.started_at,
        finished_at=timed.finished_at,
        duration=timed.duration,
    )


def _record_has_llm_call(record: RailCallRecord) -> bool:
    """True when a record reflects a model/API call (made a call, or carries usage/model)."""
    return record.made_call or record.usage is not None or record.llm_model_name is not None


def _call_info(record: RailCallRecord) -> LLMCallInfo:
    """Map a ``RailCallRecord`` to a ``LLMCallInfo``"""
    usage = record.usage
    return LLMCallInfo(
        task=record.task,
        duration=record.duration,
        total_tokens=usage.total_tokens if usage else None,
        prompt_tokens=usage.input_tokens if usage else None,
        completion_tokens=usage.output_tokens if usage else None,
        started_at=record.started_at,
        finished_at=record.finished_at,
        request_id=record.request_id,
        prompt=record.prompt,
        completion=record.completion,
        llm_model_name=record.llm_model_name or "unknown",
        llm_provider_name=record.llm_provider_name or "unknown",
    )


def _record_calls(record: RailCallRecord) -> list[LLMCallInfo]:
    if record.llm_calls:
        return list(record.llm_calls)
    return [_call_info(record)] if _record_has_llm_call(record) else []


def _activated_rail(record: RailCallRecord) -> ActivatedRail:
    """Report the action and its instrumented calls under the configured rail."""
    action = ExecutedAction(
        action_name=record.action_name or record.flow,
        action_params={},
        return_value=record.return_value,
        llm_calls=_record_calls(record),
        started_at=record.started_at,
        finished_at=record.finished_at,
        duration=record.duration,
    )
    return ActivatedRail(
        type=record.rail_type,
        name=record.flow,
        executed_actions=[action],
        stop=not record.is_safe,
        started_at=record.started_at,
        finished_at=record.finished_at,
        duration=record.duration,
    )


def _build_generation_stats(
    records: list[RailCallRecord], call_records: list[LLMCallInfo], total_duration: Optional[float]
) -> GenerationStats:
    """Aggregate per-phase durations and token totals across every recorded call."""

    def _phase_duration(*rail_types: str) -> Optional[float]:
        total = sum((r.duration or 0.0) for r in records if r.rail_type in rail_types)
        return total or None

    return GenerationStats(
        input_rails_duration=_phase_duration("input", "tool_result"),
        output_rails_duration=_phase_duration("output", "tool_call"),
        generation_rails_duration=_phase_duration("generation"),
        total_duration=total_duration,
        llm_calls_duration=sum((r.duration or 0.0) for r in call_records) or None,
        llm_calls_count=len(call_records),
        llm_calls_total_prompt_tokens=sum(r.prompt_tokens or 0 for r in call_records),
        llm_calls_total_completion_tokens=sum(r.completion_tokens or 0 for r in call_records),
        llm_calls_total_tokens=sum(r.total_tokens or 0 for r in call_records),
    )


def _build_generation_log(
    records: list[RailCallRecord], options: Optional[GenerationOptions], total_duration: Optional[float]
) -> Optional[GenerationLog]:
    """Synthesize a ``GenerationLog`` from collected rail + generation records.

    Returns ``None`` unless ``options.log`` requests ``activated_rails`` or ``llm_calls``.
    ``stats`` is always included when either is requested (matching LLMRails); the
    per-rail ``activated_rails`` and flat ``llm_calls`` are gated on their own flags.
    ``internal_events`` / ``colang_history`` are rejected earlier (Colang-only).
    """
    log_options = options.log if options else None
    if not log_options or not (log_options.activated_rails or log_options.llm_calls):
        return None

    call_records = [call for record in records for call in _record_calls(record)]
    generation_log = GenerationLog()
    generation_log.stats = _build_generation_stats(records, call_records, total_duration)
    if log_options.activated_rails:
        generation_log.activated_rails = [_activated_rail(record) for record in records]
    if log_options.llm_calls:
        generation_log.llm_calls = call_records
    return generation_log


def _build_generation_response(
    response_text: str,
    response: LLMResponse,
    log: Optional[GenerationLog] = None,
) -> GenerationResponse:
    """Build the structured ``GenerationResponse`` returned when ``options`` are supplied.

    Reasoning goes to the ``reasoning_content`` field with clean message content (no
    inline ``<think>`` prefix — that is the bare-return shape). Tool calls use the
    canonical ``ToolCall.to_dict()`` shape (dict arguments), matching LLMRails'
    ``GenerationResponse.tool_calls`` rather than the OpenAI-wire JSON-string shape
    used for the bare message. ``llm_output`` stays ``None`` to match LLMRails, whose
    ``raw_response`` source is never populated. ``log`` is set when the caller requested
    log details via ``options.log``.
    """
    result = GenerationResponse(response=[{"role": "assistant", "content": response_text}])
    if response.reasoning:
        result.reasoning_content = response.reasoning
    if response.tool_calls:
        result.tool_calls = [tool_call.to_dict() for tool_call in response.tool_calls]
    llm_metadata = _build_llm_metadata(response)
    if llm_metadata:
        result.llm_metadata = llm_metadata
    if log is not None:
        result.log = log
    return result


def _finalize_block(
    content: str, structured: bool, log: Optional[GenerationLog] = None
) -> Union[LLMMessage, GenerationResponse]:
    """Shape *content* for the active return contract (structured vs bare).

    On the structured path the collected ``log`` (rails that ran up to the block) is
    attached when the caller requested it.
    """
    message: LLMMessage = {"role": "assistant", "content": content}
    if not structured:
        return message
    result = GenerationResponse(response=[message])
    if log is not None:
        result.log = log
    return result


def _response_content_for_capture(result: Union[LLMMessage, GenerationResponse]) -> Optional[str]:
    """Extract the assistant content for content capture from either return shape."""
    if isinstance(result, GenerationResponse):
        response = result.response
        if isinstance(response, list) and response:
            last = response[-1]
            content = last.get("content") if isinstance(last, dict) else None
            return content if isinstance(content, str) else None
        return response if isinstance(response, str) else None
    return result.get("content")


def _raise_on_unsupported_options(options: Optional[GenerationOptions], state: object) -> None:
    """Raise for ``GenerationOptions``/``state`` features IORails cannot honor.

    ``state`` and ``output_vars``/``output_data`` require Colang runtime state that
    IORails does not have and raise ``ValueError``. ``log.internal_events`` /
    ``log.colang_history`` are Colang-runtime-only and raise ``NotImplementedError``;
    ``log.activated_rails`` / ``log.llm_calls`` are supported. These raise rather than
    silently returning empty data, mirroring how LLMRails rejects options it cannot fulfill.
    """
    if state is not None:
        raise ValueError("state is not supported by IORails; it is a stateless input/output rails engine")
    if options is None:
        return
    if options.output_vars:
        raise ValueError("output_vars/output_data is not supported by IORails; it has no Colang context to return")
    log_options = options.log
    if log_options and (log_options.internal_events or log_options.colang_history):
        raise NotImplementedError(
            "GenerationLog `internal_events` and `colang_history` are not supported by IORails "
            "(no Colang runtime); use `activated_rails` and/or `llm_calls`"
        )


def _coerce_generation_options(options: Optional[Union[dict, GenerationOptions]]) -> Optional[GenerationOptions]:
    """Normalize the request ``options`` argument into a ``GenerationOptions`` or None."""
    if isinstance(options, GenerationOptions):
        return options
    if isinstance(options, dict):
        return GenerationOptions(**options)
    return None


def _unsupported_flows_reason(flows: list[str], supported: frozenset[str], label: str) -> Optional[str]:
    """Return a fallback reason when any flow in *flows* is outside *supported*, else None.

    Each flow id is normalized (call args / ``$model=`` suffix stripped) before the
    membership check, so ``"content safety check input $model=x"`` matches the bare
    flow name. A flow whose name normalizes to empty carries no recognizable rail name
    and is ignored. *label* names the rail family in the message (e.g. ``"input"``,
    ``"tool call"``); offending names are reported sorted and de-duplicated.
    """
    unsupported = set()
    for flow in flows:
        name = _get_flow_name(flow)
        if name and name not in supported:
            unsupported.add(name)
    if not unsupported:
        return None
    return f"config has unsupported {label} flows: {sorted(unsupported)}"


def _duplicate_flows_reason(flows: list[str], label: str) -> Optional[str]:
    """Return a fallback reason when *flows* contains a duplicate flow, else None.

    A duplicate tool flow raises ``RuntimeError`` in RailsManager at construction, so
    surfacing it here lets the config route to LLMRails cleanly instead of failing init.
    Flow ids are normalized (call args / ``$model=`` suffix stripped) before comparison
    -- matching :func:`_unsupported_flows_reason` -- so two entries that differ only by a
    suffix the tool rails ignore are still caught as duplicates rather than running twice.
    A flow whose name normalizes to empty carries no recognizable rail name and is skipped.
    """
    seen = set()
    for flow in flows:
        name = _get_flow_name(flow)
        if not name:
            continue
        if name in seen:
            return f"config has duplicate {label} flows: {flows}"
        seen.add(name)
    return None


# TODO: _determine_rails_from_messages and _get_last_content_by_role are duplicated
# from nemoguardrails.rails.llm.llmrails. They should move to a shared checks-helper
# module that both engines import, rather than IORails depending on the heavy LLMRails
# module. Tracked for a future refactor.
def _determine_rails_from_messages(messages: list[dict]) -> Optional[dict]:
    """Pick which rails to run from message roles.

    user-only -> input, assistant-only -> output, both -> input and output.
    Returns ``{"rails": [...]}`` or ``None`` when there is no user/assistant
    message to check.
    """
    roles = {msg.get("role") for msg in messages}
    has_user = "user" in roles
    has_assistant = "assistant" in roles

    if not has_user and not has_assistant:
        log.warning(
            "check() called with no user or assistant messages. "
            "Only system, context, or tool messages found. "
            "Returning passing result without running rails."
        )
        return None

    if has_user and has_assistant:
        return {"rails": ["input", "output"]}
    if has_user:
        return {"rails": ["input"]}
    return {"rails": ["output"]}


def _get_last_content_by_role(messages: list[dict], role: str) -> str:
    """Return the content of the last message with the given role, or "".

    Non-string content (e.g. ``None`` on an assistant tool-call message) is
    normalized to "" so it can flow into the ``str``-typed ``RailsResult.content``.
    """
    for msg in reversed(messages):
        if msg.get("role") == role:
            content = msg.get("content")
            return content if isinstance(content, str) else ""
    return ""


def _rail_type_configured(config: RailsConfig, rail_type: RailType) -> bool:
    """Whether *config* has rails for *rail_type*; for a tool rail type, per-tool rails count too."""
    section = getattr(config.rails, rail_type.value)
    if rail_type in TOOL_RAIL_TYPES:
        # A per_tool entry with no flows runs nothing, so it does not count.
        return bool(section.flows) or any(section.per_tool.values())
    return bool(section.flows)


def _main_model_tools(config: RailsConfig) -> Optional[list]:
    """The tools the `main` model's parameters declare, or None without a `main` model."""
    main = next((model for model in config.models if model.type == "main"), None)
    return None if main is None else main.parameters.get("tools")


def _reject_unread_tools(rail_types: Optional[list[RailType]], tools: Optional[list[dict]]) -> None:
    """Raise when *tools* is passed to a check that runs no tool_call rails, which would leave it unread."""
    # Refused rather than ignored, so a caller who expected its tool calls validated learns they were not.
    if tools is None:
        return
    if rail_types is not None and RailType.TOOL_CALL in rail_types:
        return
    raise InvalidCheckRequestError(
        "tools is read only by a tool_call check; include tool_call in rail_types or leave tools out"
    )


def _reject_unreadable_tools(tools: Optional[list[dict]]) -> None:
    """Raise when *tools* holds entries a check can't read as Chat Completions function tools, which it would drop."""
    # Refused rather than dropped: a dropped entry would turn the caller's tool into "not an allowed tool".
    if tools is None:
        return
    if not isinstance(tools, list):
        raise InvalidCheckRequestError("tools must be a list of Chat Completions function tools")
    # Entries are reported by position only: their content is the caller's, and can be large.
    unreadable = [str(index) for index, entry in enumerate(tools) if not parse_tool_definitions([entry])]
    if not unreadable:
        return
    if len(unreadable) == 1:
        which = f"tools entry {unreadable[0]} isn't a Chat Completions function tool"
    else:
        which = f"tools entries {', '.join(unreadable)} aren't Chat Completions function tools"
    raise InvalidCheckRequestError(f"{which}: a function tool needs a `function` object with a non-empty `name`")


def _has_tool_traffic(messages: LLMMessages) -> bool:
    """Whether *messages* carry a tool result or an assistant turn that calls tools."""
    for message in messages:
        if message.get("role") == "tool":
            return True
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return True
    return False


def _reports_assistant_content(rails_to_run: list[str]) -> bool:
    """Whether a check reports the assistant turn's text rather than the user's."""
    if "output" in rails_to_run:
        return True
    # A tool-call check reports the turn it checked, unless input rails run, whose rewrite must stay visible.
    return "tool_call" in rails_to_run and "input" not in rails_to_run


def _rewrite_last_assistant_message(messages: LLMMessages, text: str) -> LLMMessages:
    """Return a copy of *messages* with the last assistant message's content rewritten to *text*."""
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            rewritten = list(messages)
            rewritten[index] = {**messages[index], "content": text}
            return rewritten
    raise ValueError("no assistant message to rewrite")


def _apply_input_rewrite_before_block(messages: LLMMessages, blocked: RailResult) -> LLMMessages:
    """Return *messages* with the user turn as the input rails rewrote it before one of them blocked."""
    if blocked.rewrite_before_block is None:
        return messages
    return rewrite_user_message(messages, blocked.rewrite_before_block)


def _apply_output_rewrite_before_block(messages: LLMMessages, blocked: RailResult) -> LLMMessages:
    """Return *messages* with the checked response as the output rails rewrote it before one of them blocked."""
    if blocked.rewrite_before_block is None:
        return messages
    return _rewrite_last_assistant_message(messages, blocked.rewrite_before_block)


def _blocked_message(result: RailResult) -> str:
    """The text a blocked turn returns, which says whether the rail broke or fired."""
    if result.failed:
        return INTERNAL_ERROR_MESSAGE
    refusal_message = result.outcome.metadata.get("refusal_message")
    if isinstance(refusal_message, str) and refusal_message:
        return refusal_message
    return REFUSAL_MESSAGE


def _blocked_check_result(result: RailResult) -> RailsResult:
    """The check result for a block, naming the rail that blocked and why."""
    return RailsResult(
        status=RailStatus.BLOCKED,
        content=_blocked_message(result),
        rail=result.triggered_rail,
        reason=client_reason(result),
        tool_violations=list(result.tool_violations) or None,
    )


def _rewritten_user_message(result: RailResult) -> Optional[str]:
    """What the input rails rewrote the user message to, or None when they left it as it came."""
    return result.outcome.transform_text.get(TransformTarget.USER_MESSAGE.value)


def _rewritten_bot_message(result: RailResult) -> Optional[str]:
    """What the output rails rewrote the response to, or None when they left it as generated."""
    return result.outcome.transform_text.get(TransformTarget.BOT_MESSAGE.value)


@dataclass(slots=True)
class _TurnConversation:
    """The messages a turn is running against, mutable so a rewrite reaches what was built first.

    The output-rail wrapper and the request span are both built before the input rails run.
    """

    messages: LLMMessages
    # The directions whose configured masks have yet to decide on their text, which the request
    # span then withholds. Seeded before any rail runs, so an exit nobody foresaw withholds the
    # text rather than records it unmasked.
    masks_pending: set[RailDirection] = field(default_factory=set)
    # Whose text a check reports back, and so which direction's masks its content waits on.
    reported_direction: Optional[RailDirection] = None
    manager: Optional[RailsManager] = None

    def record_masks(self, direction: RailDirection, *, pending: bool) -> None:
        """Note whether *direction*'s masks have all decided on its text, as its rails reported."""
        if pending:
            self.masks_pending.add(direction)
        else:
            self.masks_pending.discard(direction)

    def withhold(self, direction: RailDirection) -> None:
        """Keep *direction*'s text off the span, whatever its own masks decide on it later."""
        self.masks_pending.add(direction)


def _carries_text_to_mask(messages: LLMMessages, direction: RailDirection) -> bool:
    """Whether *messages* hold the text *direction*'s rails check: a user turn, or a response."""
    if direction is RailDirection.INPUT:
        return current_user_turn_index(messages) is not None
    return bool(_get_last_content_by_role(messages, "assistant"))


def _generation_input_for_capture(conversation: _TurnConversation) -> Optional[LLMMessages]:
    """A generation's messages for the span, or None while an input mask has yet to decide on the user turn."""
    if RailDirection.INPUT in conversation.masks_pending:
        return None
    return conversation.messages


def _generation_output_for_capture(conversation: _TurnConversation, text: Optional[str]) -> Optional[str]:
    """The response text for the span, or None when it went out with a configured output mask unrun."""
    if RailDirection.OUTPUT in conversation.masks_pending:
        return None
    return text


def _check_input_for_capture(conversation: _TurnConversation) -> Optional[LLMMessages]:
    """A check's messages for the span, or None while a mask has yet to decide on text in them."""
    # A check's messages carry the checked response as well as the user turn, so either side pending withholds them.
    if conversation.masks_pending:
        return None
    return conversation.messages


def _check_output_for_capture(result: RailsResult, conversation: _TurnConversation) -> Optional[str]:
    """A check's content for the span, or None while it is text a configured mask has yet to decide on."""
    # A block's content is IORails' own message, which carries none of the caller's text.
    if result.status == RailStatus.BLOCKED:
        return result.content
    if conversation.reported_direction in conversation.masks_pending:
        return None
    return result.content


@dataclass(frozen=True, slots=True)
class _GeneratedTurn:
    """The main model's response and the messages it read, or on a block no response and the messages the rails left.

    ``blocked_by`` carries the verdict that stopped the turn, because the caller renders the
    message from it and a rail that broke reads differently from one that fired.
    ``input_rewrite_pending`` says a configured input mask never decided on the user turn.
    """

    response: Optional[LLMResponse]
    messages: LLMMessages
    blocked_by: Optional[RailResult] = None
    input_rewrite_pending: bool = False


def _compile_only_deps(config: RailsConfig, llm: Optional[LLMModel] = None) -> RailDependencies:
    """Trial compile with the same resource selection as live construction."""
    plan = resolve_model_resources(config.models, main_model=llm)
    model_keys = {model.type for model in plan.specialized_configs}
    if plan.main_model is not None or plan.main_config is not None:
        model_keys.add("main")
    decision_bindings: dict[str, Any] = dict.fromkeys(model.type for model in plan.decision_configs)
    return RailDependencies(
        llms={key: None for key in model_keys},
        decision_models=decision_bindings,
        llm_task_manager=LLMTaskManager(config),
        config=config,
    )


class IORails(BaseGuardrails):
    """Workflow engine for accelerated Input/Output rails inference."""

    # Rail sections and flows that this engine can handle. Configs using anything
    # outside these sets fall back to LLMRails.
    SUPPORTED_RAILS = frozenset({"input", "output", "config", "tool_result", "tool_call"})
    # Tool-rail flows are direction-specific: tool_call may only carry the
    # tool-call validator and tool_result only the tool-result validator. The
    # supported sets double as the direction check so a misdirected flow falls
    # back to LLMRails rather than raising in RailsManager at construction.
    SUPPORTED_TOOL_CALL_FLOWS = IORAILS_GLOBAL_TOOL_FLOWS[SurfaceDirection.TOOL_CALL]
    SUPPORTED_TOOL_RESULT_FLOWS = IORAILS_GLOBAL_TOOL_FLOWS[SurfaceDirection.TOOL_RESULT]

    @classmethod
    def unsupported_reason(cls, config: RailsConfig, llm: Optional[LLMModel] = None) -> Optional[str]:
        """Return None if IORails can handle (config, llm), else a human-readable reason."""
        if llm is not None and not isinstance(llm, LLMModel):
            return "the supplied `llm` does not implement the LLMModel protocol"

        if config.colang_version != "1.0":
            return f"IORails supports Colang 1.0 only; config uses Colang {config.colang_version}"

        unsupported_rails = sorted(config.rails.model_fields_set - cls.SUPPORTED_RAILS)
        if unsupported_rails:
            return f"config has rails outside the IORails-supported set: {unsupported_rails}"

        # Each rail family accepts only its own direction-specific flows, so an unknown
        # or misdirected flow routes the config to LLMRails. The supported sets double
        # as the direction check (tool_call allows only the call validator, etc.).
        rail_checks = (
            (config.rails.input.flows, SurfaceDirection.INPUT),
            (config.rails.output.flows, SurfaceDirection.OUTPUT),
        )
        deps = _compile_only_deps(config, llm)
        for flows, direction in rail_checks:
            reason = cls._unservable_rails_reason(flows, direction, deps)
            if reason is not None:
                return reason

        tool_checks = (
            ("tool call", config.rails.tool_call.flows, cls.SUPPORTED_TOOL_CALL_FLOWS),
            ("tool result", config.rails.tool_result.flows, cls.SUPPORTED_TOOL_RESULT_FLOWS),
        )
        for label, flows, supported in tool_checks:
            reason = _unsupported_flows_reason(flows, supported, label)
            if reason is not None:
                return reason

        # Per-tool flows are manifest surfaces, like input/output, so check them the same
        # way rather than let a bad one raise in RailsManager at construction.
        per_tool_checks = (
            (config.rails.tool_call.per_tool, SurfaceDirection.TOOL_CALL),
            (config.rails.tool_result.per_tool, SurfaceDirection.TOOL_RESULT),
        )
        for per_tool, direction in per_tool_checks:
            flows = [flow for tool_flows in per_tool.values() for flow in tool_flows]
            reason = cls._unservable_rails_reason(flows, direction, deps)
            if reason is not None:
                return reason

        # A duplicate tool flow raises RuntimeError in RailsManager at construction;
        # surface it here as a fallback reason so the config routes to LLMRails
        # cleanly instead of failing IORails init (matching how unsupported flows
        # are handled).
        for label, tool_flows in (
            ("tool call", config.rails.tool_call.flows),
            ("tool result", config.rails.tool_result.flows),
        ):
            reason = _duplicate_flows_reason(tool_flows, label)
            if reason is not None:
                return reason

        return None

    @classmethod
    def _unservable_rails_reason(
        cls, flows: list[str], direction: SurfaceDirection, deps: RailDependencies
    ) -> Optional[str]:
        """Return why a configured input/output flow cannot run here, or None when all can.

        Scope is decided by the manifest rather than by a list held here: a surface this engine
        cannot run is one whose declared contract it cannot satisfy, which is what
        ``unservable_reason`` reports. Nothing enumerates the runnable rails, so adding one to
        the catalog needs no change in this engine.
        """
        # Surface-level refusals come first because they need no action import, so a config
        # naming an optional integration is not made to pay for one just to be refused.
        application = deps.config.application_rails
        catalog = application.catalog if application else None
        for flow in flows:
            reason = unservable_reason(flow, direction, catalog)
            if reason is not None:
                return reason

        # Only now, for a flow this engine will actually run, is the action worth importing.
        for flow in flows:
            try:
                if application and (direction, normalize_configured_surface_name(flow)) in application.surfaces:
                    continue
                compile_rail(flow, direction, deps)
            except RailCompilationError as exc:
                return str(exc)
        return None

    @classmethod
    def can_handle(cls, config: RailsConfig, llm: Optional[LLMModel] = None) -> bool:
        """Return True iff IORails can handle the given config and llm argument."""
        return cls.unsupported_reason(config, llm) is None

    @classmethod
    def unconfigured_rail_type_reason(cls, config: RailsConfig, rail_type: RailType) -> Optional[str]:
        """Return why ``check_async()`` refuses to run *rail_type* on *config*, or None when it can run it."""
        if not _rail_type_configured(config, rail_type):
            return f"Requested rail type '{rail_type.value}' has no configured rails."
        return None

    def __init__(
        self,
        config: RailsConfig,
        llm: Optional[LLMModel] = None,
        *,
        _report_usage: bool = True,
        _registrations: Optional[tuple[dict[str, Callable], dict[str, Any]]] = None,
    ) -> None:
        """Build the engine registry and rails manager from the given config."""
        self._running = False
        self._owned_components: set[str] = set()
        self._lifecycle_lock = asyncio.Lock()
        self.config = config
        self._injected_main = llm
        self._actions: dict[str, Callable] = {}
        self._action_params: dict[str, Any] = {}
        self._registration_lock = RLock()
        self._bindings_ready = False
        if _registrations is not None:
            self._actions, self._action_params = _registrations
        elif config.selects_application_rail():
            initialize_config_modules(load_config_modules(config.application_hook_files()), self)

        # Create the OTEL tracer (if enabled in config).
        # Pass to shared model instrumentation and RailsManager under the request parent
        self._tracing_enabled = is_tracing_enabled(config.tracing)
        self._tracer = get_tracer() if self._tracing_enabled else None
        self._metrics_enabled = are_metrics_enabled(config.metrics)
        # Content capture only makes sense when tracing is on — there's no
        # point recording prompts/responses onto spans that won't be exported.
        # The flag itself is resolved from config + env var by the helper.
        self._content_capture_enabled = self._tracing_enabled and is_content_capture_enabled(config.tracing)

        self.engine_registry = ModelRuntime(
            config.models,
            main_model=llm,
            tracer=self._tracer,
            metrics_enabled=self._metrics_enabled,
            content_capture_enabled=self._content_capture_enabled,
        )
        self.rails_manager = RailsManager(
            engine_registry=self.engine_registry,
            task_manager=LLMTaskManager(config),
            input_flows=config.rails.input.flows,
            output_flows=config.rails.output.flows,
            input_parallel=config.rails.input.parallel or False,
            output_parallel=config.rails.output.parallel or False,
            tool_call_parallel=config.rails.tool_call.parallel or False,
            tool_result_parallel=config.rails.tool_result.parallel or False,
            tool_call_flows=config.rails.tool_call.flows,
            tool_result_flows=config.rails.tool_result.flows,
            per_tool_call_flows=config.rails.tool_call.per_tool,
            per_tool_result_flows=config.rails.tool_result.per_tool,
            tracer=self._tracer,
            content_capture_enabled=self._content_capture_enabled,
        )
        self._speculative_generation = self._speculative_generation_allowed(config)
        self._speculative_max_buffered_chunks = config.rails.input.speculative_max_buffered_chunks

        # Streaming speculation supports check-first only: during the speculation
        # window tokens cannot reach the client, so a configured stream_first is
        # overridden.  Decided once here rather than per request so the warning is
        # visible at startup instead of only once traffic arrives.
        self._speculative_forces_check_first = (
            self._speculative_generation
            and self._has_streaming_output_rails
            and config.rails.output.streaming.stream_first
        )
        if self._speculative_forces_check_first:
            message = (
                "speculative_generation with stream_first=True is not supported for streaming; "
                "check-first behavior will be used for speculative streaming requests"
            )
            # Both: warnings.warn reaches Python callers, and the log line reaches operators tailing server logs.
            warnings.warn(message, stacklevel=2)
            log.warning(message)

        # Non-streaming admission queue + worker pool (owned by IORails so
        # all request-path concurrency controls sit under one roof).  The
        # queue auto-starts lazily on first submit(); ``start()`` below
        # starts it explicitly alongside the engine registry.
        self._generate_async_queue = AsyncWorkQueue(
            name="iorails_generate_queue",
            max_queue_size=NONSTREAM_QUEUE_DEPTH,
            max_concurrency=NONSTREAM_MAX_CONCURRENCY,
            reject_on_full=True,
        )

        # Semaphore for streaming concurrency control / load shedding
        self._stream_semaphore = asyncio.Semaphore(STREAM_MAX_CONCURRENCY)

        # ObservableGauges are created lazily on first ``start()`` because
        # they need a reference to an AsyncWorkQueue which has been started.
        self._gauges_registered = False

        if _report_usage:
            from nemoguardrails.telemetry import RailsEngineEnum, report_usage

            report_usage(config, deployment_type="library", rails_engine=RailsEngineEnum.IORAILS.value)

    def register_action(self, action: Callable, name: Optional[str] = None) -> "IORails":
        """Register an instance-local action referenced by a manifest."""
        key = registered_action_name(action, name)
        with self._registration_lock:
            actions = {**self._actions, key: action}
            if self._bindings_ready:
                self.rails_manager = self.rails_manager.with_registered_actions(actions, self._action_params)
            self._actions = actions
        return self

    def register_action_param(self, name: str, value: Any) -> "IORails":
        """Provide a named argument for application rail actions."""
        with self._registration_lock:
            params = {**self._action_params, name: value}
            if self._bindings_ready:
                self.rails_manager = self.rails_manager.with_registered_actions(self._actions, params)
            self._action_params = params
        return self

    def _masks_awaiting(self, messages: LLMMessages, directions: tuple[RailDirection, ...]) -> set[RailDirection]:
        """Which of *directions* have configured masks yet to decide on text *messages* carry."""
        if not self._content_capture_enabled:
            return set()
        # Malformed entries are left for the request itself to reject, inside its span and its error log.
        well_formed = [message for message in messages if isinstance(message, dict)]
        return {
            direction
            for direction in directions
            if self.rails_manager.transform_flows[direction] and _carries_text_to_mask(well_formed, direction)
        }

    def _speculative_generation_allowed(self, config: RailsConfig) -> bool:
        """Whether input rails may race the main call, which a rewriting input rail rules out.

        The model reads the text before the rails finish with it, so a rewrite arrives too late.
        """
        if not config.rails.input.speculative_generation:
            return False
        rewriting = self.rails_manager.transform_flows[RailDirection.INPUT]
        if not rewriting:
            return True
        warnings.warn(
            f"rails.input.speculative_generation is not honored alongside an input rail that rewrites the "
            f"user message ({', '.join(rewriting)}); generation waits for the input rails so the model reads "
            f"the rewritten text.",
            stacklevel=3,
        )
        return False

    @property
    def _has_streaming_output_rails(self) -> bool:
        """True when output rails are configured and streaming is enabled for them."""
        streaming = self.config.rails.output.streaming
        return streaming is not None and streaming.enabled and len(self.config.rails.output.flows) > 0

    @property
    def is_running(self) -> bool:
        """Report readiness independently of resources still owned for cleanup."""
        return self._running

    async def start(self) -> None:
        """Start components, rolling back failures and cancellation.

        Incomplete cleanup is retained and must finish before restarting.
        Rollback is best effort under a cooperative, shielded timeout; stop()
        remains available to retry resources it could not release.
        """
        async with self._lifecycle_lock:
            await self._start()

    async def _start(self) -> None:
        if self._running:
            return
        if self._owned_components:
            await self._stop()

        self._bind_registered_actions()
        self._owned_components.add("registry")
        try:
            await self.engine_registry.start()
            self._owned_components.add("queue")
            await self._generate_async_queue.start()
            # Queue is now live; register the state-observing ObservableGauges.
            # ``lambda: self._running`` is checked at collect time so the gauges
            # report empty lists once the engine has been stopped.
            if self._metrics_enabled and not self._gauges_registered:
                register_nonstream_saturation_gauges(
                    self._generate_async_queue,
                    is_running=lambda: self._running,
                )
                self._gauges_registered = True
        except BaseException:
            await rollback_startup(self._stop)
            raise

        self._owned_components.add("rails")
        self._running = True

    async def stop(self) -> None:
        """Stop owned components, retaining failed or interrupted ones for retry.

        Readiness is cleared immediately. Successful components are not closed
        again on retry; cancellation takes precedence over ordinary failures.
        """
        async with self._lifecycle_lock:
            await self._stop()

    async def _stop(self) -> None:
        self._running = False
        failure: BaseException | None = None
        for name, stop in (
            ("queue", self._generate_async_queue.stop),
            ("rails", self.rails_manager.stop),
            ("registry", self.engine_registry.stop),
        ):
            if name not in self._owned_components:
                continue
            try:
                await stop()
            except BaseException as error:
                if isinstance(error, Exception):
                    log.warning("Failed to stop IORails component %s", name, exc_info=True)
                if failure is None or not isinstance(error, Exception):
                    failure = error
            else:
                self._owned_components.discard(name)
        if failure is not None:
            raise failure

    async def __aenter__(self):
        """Context manager (used for testing rather than long-lived instance)"""
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Context manager (used for testing rather than long-lived instance)"""
        await self.stop()

    @staticmethod
    def _convert_to_messages(
        prompt: Optional[Union[str, LLMMessages]] = None,
        messages: Optional[Union[LLMMessages, str]] = None,
    ) -> LLMMessages:
        """Normalize a prompt string or a message list into the standard messages format.

        Argument order mirrors the ``Guardrails`` facade and LLMRails (prompt first).
        ``messages`` takes priority when both are supplied; a prompt string becomes a
        single user turn. A wrong-typed value — a list passed as ``prompt`` or a string
        passed as ``messages`` (the common positional mix-ups) — raises ``TypeError``;
        neither provided raises ``ValueError``.
        """
        if messages is not None and not isinstance(messages, list):
            raise TypeError("messages must be a list of {'role', 'content'} dicts; pass a string via prompt=")
        if prompt is not None and not isinstance(prompt, str):
            raise TypeError("prompt must be a string; pass a message list via messages=")
        if messages:
            return messages
        if prompt:
            return [{"role": "user", "content": prompt}]
        raise ValueError("Neither prompt nor messages provided for generation")

    def _bind_registered_actions(self) -> tuple[dict[str, Callable], dict[str, Any]]:
        with self._registration_lock:
            if not self._bindings_ready:
                self.rails_manager = self.rails_manager.with_registered_actions(self._actions, self._action_params)
                self._bindings_ready = True
            return self._actions, self._action_params

    def _sync_engine(self) -> "IORails":
        updates = {
            name: settings.model_copy(update={"enabled": False})
            for name, settings in (("tracing", self.config.tracing), ("metrics", self.config.metrics))
            if settings is not None
        }
        config = self.config.model_copy(update=updates)
        if config.selects_application_rail():
            registrations = self._bind_registered_actions()
            return IORails(config, llm=self._injected_main, _report_usage=False, _registrations=registrations)
        return IORails(config, llm=self._injected_main, _report_usage=False)

    def generate(
        self,
        prompt: Optional[str] = None,
        messages: Optional[LLMMessages] = None,
        options: Optional[Union[dict, GenerationOptions]] = None,
        **kwargs,
    ) -> Union[LLMMessage, GenerationResponse]:
        """Synchronous version of generate_async.

        Telemetry is disabled for the ephemeral IORails object used for
        the ``generate()`` call. For production use, use the asynchronous
        `generate_async()` and `stream_async()` methods for non-streaming
        and streaming requests respectively.
        """
        messages = self._convert_to_messages(prompt, messages)

        async def _run_sync_iorails():
            """Spin up a short-lived IORails engine for one synchronous generate call."""
            # Avoid counting this sync-API bridge as a separate user-created IORails instance.
            async with self._sync_engine() as iorails_engine:
                return await iorails_engine.generate_async(messages=messages, options=options, **kwargs)

        return asyncio.run(_run_sync_iorails())

    async def generate_async(
        self,
        prompt: Optional[str] = None,
        messages: Optional[LLMMessages] = None,
        options: Optional[Union[dict, GenerationOptions]] = None,
        **kwargs,
    ) -> Union[LLMMessage, GenerationResponse]:
        """Public entry: submit the request to the internal work queue.

        The queue enforces non-streaming concurrency limits
        (``NONSTREAM_MAX_CONCURRENCY`` workers draining up to
        ``NONSTREAM_QUEUE_DEPTH`` pending items).  Callers receive
        ``NonStreamingWorkQueueFullError`` when the admission buffer is
        full and ``guardrails.nonstream.rejections`` increments if metrics
        are enabled.

        Request-level metrics (``guardrails.requests``,
        ``guardrails.request.duration``, ``guardrails.requests.errors``)
        wrap the queue submission, so duration includes queue-wait time
        (OTEL HTTP semconv).  A ``NonStreamingWorkQueueFullError``
        rejection shows up in BOTH
        ``requests.errors{error.type=NonStreamingWorkQueueFullError}`` and
        ``nonstream.rejections`` — honest dual-signal reporting.
        """
        messages = self._convert_to_messages(prompt, messages)
        await self.start()
        metrics_ctx = request_metrics() if self._metrics_enabled else nullcontext()
        with metrics_ctx:
            try:
                return await self._generate_async_queue.submit(
                    self._run_generate, self.rails_manager, messages, options=options, **kwargs
                )
            except asyncio.QueueFull as e:
                if self._metrics_enabled:
                    record_nonstream_rejected()
                # Same message, more specific type: the server needs to tell
                # this apart from a full streaming semaphore.
                raise NonStreamingWorkQueueFullError(*e.args) from e

    async def _run_generate(
        self,
        manager: RailsManager,
        /,
        messages: LLMMessages,
        options: Optional[Union[dict, GenerationOptions]] = None,
        **kwargs,
    ) -> Union[LLMMessage, GenerationResponse]:
        """Runs inside a queue worker task.  Wraps the pipeline in
        ``traced_request`` so each request gets its own span + request ID,
        then delegates to ``_do_generate`` for the actual input rails →
        LLM → output rails flow.  Metrics are emitted at the outer
        lifecycle scope by ``generate_async``, not here.
        """
        tracer = self._tracer if self._tracing_enabled else None
        # A generation's messages carry no response to mask, only the user turn.
        conversation = _TurnConversation(
            manager=manager, messages=messages, masks_pending=self._masks_awaiting(messages, (RailDirection.INPUT,))
        )
        with traced_request(tracer) as (request_span, req_id):
            t0 = time.monotonic()
            try:
                result = await self._do_generate(
                    messages, req_id, request_span, conversation=conversation, options=options, **kwargs
                )
            except Exception:
                elapsed_ms = (time.monotonic() - t0) * 1000
                log.error("[%s] generate_async failed time=%.1fms", req_id, elapsed_ms, exc_info=True)
                raise
            # Captured at the traced_request boundary, so a future early-return in _do_generate
            # is covered. The messages are the ones the rails left, which the model read unless a
            # rail blocked: a span carrying the text a mask removed would defeat the mask, and
            # text a configured mask never decided on is withheld rather than recorded as sent.
            if self._content_capture_enabled:
                set_request_content(
                    request_span,
                    _generation_input_for_capture(conversation),
                    _generation_output_for_capture(conversation, _response_content_for_capture(result)),
                )
            elapsed_ms = (time.monotonic() - t0) * 1000
            log.info("[%s] generate_async completed time=%.1fms", req_id, elapsed_ms)
            return result

    @staticmethod
    def _guardrails_violation_payload(message: str, param: str) -> str:
        """Build the JSON error payload emitted when a streaming rail blocks the request.

        Shared by every streaming block path so they all surface the same
        ``guardrails_violation`` / ``content_blocked`` shape; ``param`` distinguishes which
        rail family blocked (``input_rails`` / ``tool_result_rails`` / ``tool_call_rails`` /
        ``output_rails``).
        """
        return _StreamErrorPayload(
            json.dumps(
                {
                    "error": {
                        "message": message,
                        "type": "guardrails_violation",
                        "param": param,
                        "code": "content_blocked",
                    }
                }
            )
        )

    async def _do_generate(
        self,
        messages: LLMMessages,
        req_id: str,
        request_span: Optional["Span"] = None,
        *,
        conversation: Optional["_TurnConversation"] = None,
        options: Optional[Union[dict, GenerationOptions]] = None,
        **kwargs,
    ) -> Union[LLMMessage, GenerationResponse]:
        """Core pipeline: tool-result rails -> input rails -> LLM call -> tool-call + output rails."""
        manager = conversation.manager if conversation and conversation.manager else self.rails_manager
        log.info("[%s] generate_async called", req_id)
        log.debug("[%s] generate_async messages=%s", req_id, truncate(messages))

        options = _coerce_generation_options(options)
        _raise_on_unsupported_options(options, kwargs.get("state"))
        # When options are supplied we return a structured GenerationResponse
        # (mirroring LLMRails' `if gen_options:` branch); otherwise a bare LLMMessage.
        has_generation_options = options is not None
        # Pass llm_params (including tool definitions) unchanged to the LLM call.
        llm_kwargs = options.llm_params if (options and options.llm_params) else {}
        input_enabled = options.rails.input if options else True
        output_enabled = options.rails.output if options else True
        tool_result_enabled = options.rails.tool_result if options else True
        tool_call_enabled = options.rails.tool_call if options else True

        # Per-rail + generation records accumulated for the GenerationLog (built only when
        # options.log requests it). Each rail check and the main call append their record.
        t_start = time.monotonic()
        records: list[RailCallRecord] = []

        def _blocked_return(blocked_by: RailResult) -> Union[LLMMessage, GenerationResponse]:
            """The block shaped for the return contract, carrying the log of rails run so far."""
            log_obj = (
                _build_generation_log(records, options, time.monotonic() - t_start) if has_generation_options else None
            )
            return _finalize_block(_blocked_message(blocked_by), has_generation_options, log_obj)

        # Agent/client executes tool-calls and sends results to Main LLM with prior conversation history.
        # Symmetric with INPUT rails
        log.info("[%s] Running tool result rails", req_id)
        tool_result = await manager.are_tool_results_safe(messages, enabled=tool_result_enabled)
        records.extend(tool_result.records)
        if not tool_result.is_safe:
            log.info("[%s] Tool result blocked: %s", req_id, display_reason(tool_result))
            if self._metrics_enabled:
                record_request_blocked(RailDirection.INPUT)
            return _blocked_return(tool_result)

        if self._speculative_generation:
            turn = await self._do_generate_speculative(
                messages,
                req_id,
                llm_kwargs,
                request_span,
                input_enabled=input_enabled,
                records_out=records,
                manager=manager,
            )
        else:
            turn = await self._do_generate_sequential(
                messages, req_id, llm_kwargs, input_enabled=input_enabled, records_out=records, manager=manager
            )

        # Before the blocked return, so a block behind a mask still records the masked messages.
        if conversation is not None:
            conversation.messages = turn.messages
            conversation.record_masks(RailDirection.INPUT, pending=turn.input_rewrite_pending)
        if turn.blocked_by is not None:
            return _blocked_return(turn.blocked_by)

        # What the model read: judging the text an input rail replaced would judge the wrong turn.
        response = turn.response
        if response is None:
            # Unreachable: both generation paths name the verdict on the one branch that drops
            # the response. Raising rather than refusing keeps a future path from reporting a
            # generation bug to the caller as a guardrail decision.
            raise RuntimeError("generation returned no response without naming a blocking rail")
        messages = turn.messages

        log.debug("[%s] Model response: %s", req_id, truncate(response.content))

        response_text = response.content

        # Main LLM returns function calls to make based on available tools and conversation
        # Symmetric with OUTPUT rails
        if response.tool_calls:
            tool_call = await manager.are_tool_calls_safe(response.tool_calls, llm_kwargs, enabled=tool_call_enabled)
            records.extend(tool_call.records)
            if not tool_call.is_safe:
                log.info("[%s] Tool call blocked: %s", req_id, display_reason(tool_call))
                if self._metrics_enabled:
                    record_request_blocked(RailDirection.OUTPUT)
                return _blocked_return(tool_call)

        # Output rails check the final answer, not reasoning traces.
        # Reasoning is re-attached as <think> tags only below so reasoning intentionally bypasses output
        # rails, matching LLMRails.
        # A tool-call-only response skips output rails (no text to check)
        # Tool calls have their own `ToolCallRails` set of rails separate to `OutputRails`
        is_tool_call_only = bool(response.tool_calls) and not response_text
        if not is_tool_call_only:
            log.info("[%s] Running output rails", req_id)
            output_result = await manager.is_output_safe(messages, response_text, enabled=output_enabled)
            records.extend(output_result.records)
            if not output_result.is_safe:
                log.info("[%s] Output blocked: %s", req_id, display_reason(output_result))
                if self._metrics_enabled:
                    record_request_blocked(RailDirection.OUTPUT)
                return _blocked_return(output_result)
            # The model read a turn the input mask never decided on, so its response may repeat it.
            if conversation is not None and (turn.input_rewrite_pending or output_result.rewrite_pending):
                conversation.withhold(RailDirection.OUTPUT)

            rewritten = _rewritten_bot_message(output_result)
            if rewritten is not None:
                log.info("[%s] Output rails rewrote the response", req_id)
                response_text = rewritten

        if has_generation_options:
            log_obj = _build_generation_log(records, options, time.monotonic() - t_start)
            return _build_generation_response(response_text, response, log_obj)

        # Preserve the legacy <think> prefix for callers requesting a bare message.
        if response.reasoning:
            response_text = f"<think>{response.reasoning}</think>\n" + response_text
            if conversation is not None and self.rails_manager.transform_flows[RailDirection.OUTPUT]:
                # The prefix was added after output masking, so keep this message off the request span.
                conversation.withhold(RailDirection.OUTPUT)

        return _build_assistant_message(response_text, response.tool_calls)

    async def _timed_main_call(self, messages: LLMMessages, llm_kwargs: dict) -> TimedLLMResponse:
        """Call the main model, returning the response with wall-clock start/finish and a monotonic duration.

        Shared by the sequential and speculative paths so the main call's ``RailCallRecord``
        always carries real timing (the speculative path previously left it None).
        """
        started_at = time.time()
        t0 = time.monotonic()
        response = await self.engine_registry.model_call("main", messages, **llm_kwargs)
        return TimedLLMResponse(
            response=response,
            started_at=started_at,
            finished_at=time.time(),
            duration=time.monotonic() - t0,
        )

    async def _do_generate_sequential(
        self,
        messages: LLMMessages,
        req_id: str,
        llm_kwargs: dict,
        *,
        input_enabled: Union[bool, list[str]] = True,
        records_out: Optional[list[RailCallRecord]] = None,
        manager: Optional[RailsManager] = None,
    ) -> _GeneratedTurn:
        """Sequential path: input rails block, or rewrite, before LLM generation starts."""
        log.info("[%s] Running input rails", req_id)
        manager = manager or self.rails_manager
        input_result = await manager.is_input_safe(messages, enabled=input_enabled)
        if records_out is not None:
            records_out.extend(input_result.records)
        if not input_result.is_safe:
            log.info("[%s] Input blocked: %s", req_id, display_reason(input_result))
            if self._metrics_enabled:
                record_request_blocked(RailDirection.INPUT)
            rewritten_messages = _apply_input_rewrite_before_block(messages, input_result)
            return _GeneratedTurn(
                response=None,
                messages=rewritten_messages,
                blocked_by=input_result,
                input_rewrite_pending=input_result.rewrite_pending,
            )

        rewritten = _rewritten_user_message(input_result)
        if rewritten is not None:
            log.info("[%s] Input rails rewrote the user message", req_id)
            messages = rewrite_user_message(messages, rewritten)

        log.info("[%s] Calling main LLM", req_id)
        timed_llm_response = await self._timed_main_call(messages, llm_kwargs)
        if records_out is not None:
            provider = self.engine_registry.provider_name("main")
            prompt = serialize_prompt(messages)
            records_out.append(_make_generation_record(timed_llm_response, provider, prompt))
        return _GeneratedTurn(
            response=timed_llm_response.response,
            messages=messages,
            input_rewrite_pending=input_result.rewrite_pending,
        )

    async def _do_generate_speculative(
        self,
        messages: LLMMessages,
        req_id: str,
        llm_kwargs: dict,
        request_span: Optional["Span"] = None,
        *,
        input_enabled: Union[bool, list[str]] = True,
        records_out: Optional[list[RailCallRecord]] = None,
        manager: Optional[RailsManager] = None,
    ) -> _GeneratedTurn:
        """Speculative path: input rails and LLM generation race, so no rewrite can arrive."""
        log.info("[%s] Speculative generation: launching input rails + LLM concurrently", req_id)

        manager = manager or self.rails_manager
        rails_task = asyncio.create_task(manager.is_input_safe(messages, enabled=input_enabled))
        gen_task = asyncio.create_task(self._timed_main_call(messages, llm_kwargs))

        try:
            turn = await self._parallel_input_rail_and_response_generation(
                rails_task,
                gen_task,
                req_id,
                messages,
                request_span,
                records_out=records_out,
            )
        except BaseException as outer_exc:
            for t in (rails_task, gen_task):
                if not t.done():
                    t.cancel()
            # Drain all tasks (including done) to retrieve their exceptions and
            # avoid asyncio "Task exception was never retrieved" warnings, then
            # log any genuine errors that get swallowed here (i.e. not the
            # exception being re-raised and not cancellations from above).
            rails_exc, gen_exc = await asyncio.gather(rails_task, gen_task, return_exceptions=True)
            for name, exc in (("input_rails", rails_exc), ("generation", gen_exc)):
                if (
                    isinstance(exc, BaseException)
                    and not isinstance(exc, asyncio.CancelledError)
                    and exc is not outer_exc
                ):
                    log.warning(
                        "[%s] %s task error discarded during cleanup: %r",
                        req_id,
                        name,
                        exc,
                    )
            raise

        return turn

    async def _parallel_input_rail_and_response_generation(
        self,
        rails_task: asyncio.Task,
        gen_task: asyncio.Task,
        req_id: str,
        messages: LLMMessages,
        request_span: Optional["Span"] = None,
        *,
        records_out: Optional[list[RailCallRecord]] = None,
    ) -> _GeneratedTurn:
        """Race input rails against LLM generation, returning the turn either outcome produces."""
        main_prompt = serialize_prompt(messages)

        def _record_generation(timed: TimedLLMResponse) -> None:
            if records_out is not None:
                provider = self.engine_registry.provider_name("main")
                records_out.append(_make_generation_record(timed, provider, main_prompt))

        done, _ = await asyncio.wait({rails_task, gen_task}, return_when=asyncio.FIRST_COMPLETED)

        first_completed = (
            GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_INPUT_RAILS
            if rails_task in done
            else GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_GENERATION
        )

        if rails_task in done:
            input_result = rails_task.result()
            if records_out is not None:
                records_out.extend(input_result.records)

            if not input_result.is_safe:
                log.info("[%s] Input blocked (speculative): %s", req_id, display_reason(input_result))
                gen_task.cancel()
                # Use gather(return_exceptions=True) instead of bare await: when both
                # tasks finish simultaneously, gen_task may hold a stored exception that
                # would leak through suppress(CancelledError). gather drains it safely.
                gen_result = (await asyncio.gather(gen_task, return_exceptions=True))[0]
                if isinstance(gen_result, TimedLLMResponse):
                    # Generation completed before cancellation took effect — record the call that was made.
                    _record_generation(gen_result)
                elif isinstance(gen_result, BaseException) and not isinstance(gen_result, asyncio.CancelledError):
                    log.warning("[%s] LLM generation error suppressed: %s", req_id, gen_result)
                if self._metrics_enabled:
                    record_request_blocked(RailDirection.INPUT)
                set_speculative_span_attrs(
                    request_span, first_completed, GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_INPUT_RAILS
                )
                return _GeneratedTurn(
                    response=None,
                    messages=messages,
                    blocked_by=input_result,
                    input_rewrite_pending=input_result.rewrite_pending,
                )

            # Rails passed — wait for generation to finish
            timed = await gen_task
            set_speculative_span_attrs(
                request_span, first_completed, GuardrailsAttributes.SPECULATIVE_FIRST_REJECTOR_NONE
            )
        else:
            # Generation finished first — wait for rails verdict
            timed = gen_task.result()

            input_result = await rails_task
            if records_out is not None:
                records_out.extend(input_result.records)

            if not input_result.is_safe:
                log.info("[%s] Input blocked (speculative, gen-first): %s", req_id, display_reason(input_result))
                _record_generation(timed)
                if self._metrics_enabled:
                    record_request_blocked(RailDirection.INPUT)
                set_speculative_span_attrs(
                    request_span, first_completed, GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_INPUT_RAILS
                )
                return _GeneratedTurn(
                    response=None,
                    messages=messages,
                    blocked_by=input_result,
                    input_rewrite_pending=input_result.rewrite_pending,
                )

            set_speculative_span_attrs(
                request_span, first_completed, GuardrailsAttributes.SPECULATIVE_FIRST_REJECTOR_NONE
            )

        log.debug("[%s] Main LLM response: %s", req_id, truncate(timed.response.content))
        _record_generation(timed)
        return _GeneratedTurn(
            response=timed.response, messages=messages, input_rewrite_pending=input_result.rewrite_pending
        )

    def check(
        self,
        messages: LLMMessages,
        rail_types: Optional[list[RailType]] = None,
        *,
        tools: Optional[list[dict]] = None,
    ) -> RailsResult:
        """Synchronous version of ``check_async``.

        Mirrors ``generate``: spins up a short-lived IORails engine with tracing
        and metrics disabled and runs the check on it. For production use, prefer
        the asynchronous ``check_async``.

        Raises:
            RailTypeNotConfiguredError: If a requested rail type has no
                configured rails.
        """
        if check_sync_call_from_async_loop():
            raise RuntimeError(
                "You are using the sync `check` inside async code. You should replace with `await check_async(...)`."
            )

        async def _run_sync_iorails():
            """Spin up a short-lived IORails engine for one synchronous check call."""
            async with self._sync_engine() as iorails_engine:
                return await iorails_engine.check_async(messages, rail_types=rail_types, tools=tools)

        return asyncio.run(_run_sync_iorails())

    async def check_async(
        self,
        messages: LLMMessages,
        rail_types: Optional[list[RailType]] = None,
        *,
        tools: Optional[list[dict]] = None,
    ) -> RailsResult:
        """Run input, output and tool rails on messages without main-LLM generation.

        When ``rail_types`` is None the rails to run are auto-detected from the
        message roles (user-only -> input, assistant-only -> output, both ->
        input and output); tool rails never run unless named. When provided,
        exactly the named rail types run, in the order generation runs them:
        tool_result, input, tool_call, output. An empty list (``[]``) runs no
        rails and returns PASSED.

        ``tools`` declares the tools a ``tool_call`` check validates calls
        against, in the Chat Completions format. It replaces the tools declared
        on the ``main`` model's parameters, rather than adding to them; ``[]``
        declares none. Tool checks read messages and tools as Chat Completions,
        whatever the ``main`` model is, and need no ``main`` model.

        Submitted through the same admission queue as ``generate_async`` so the
        check path shares non-streaming concurrency limits, request metrics, and
        the per-request trace span.

        Raises:
            InvalidCheckRequestError: If ``tools`` is given but ``rail_types``
                does not include ``RailType.TOOL_CALL``, or ``tools`` holds an
                entry that isn't a Chat Completions function tool.
            RailTypeNotConfiguredError: If a requested rail type has no
                configured rails.
        """
        # Before queueing: a request the check cannot serve takes no queue slot and is not logged as a failed check.
        _reject_unread_tools(rail_types, tools)
        _reject_unreadable_tools(tools)
        if rail_types is not None:
            self._validate_requested_rail_types(rail_types)
        await self.start()
        metrics_ctx = request_metrics() if self._metrics_enabled else nullcontext()
        with metrics_ctx:
            try:
                return await self._generate_async_queue.submit(
                    self._run_check, self.rails_manager, messages, rail_types, tools
                )
            except asyncio.QueueFull as e:
                if self._metrics_enabled:
                    record_nonstream_rejected()
                # Same message, more specific type: the server needs to tell
                # this apart from a full streaming semaphore.
                raise NonStreamingWorkQueueFullError(*e.args) from e

    async def _run_check(
        self,
        manager: RailsManager,
        messages: LLMMessages,
        rail_types: Optional[list[RailType]],
        tools: Optional[list[dict]],
    ) -> RailsResult:
        """Queue-worker entry for ``check_async``: wrap the rails in a request span."""
        tracer = self._tracer if self._tracing_enabled else None
        conversation = _TurnConversation(
            messages=messages,
            manager=manager,
            masks_pending=self._masks_awaiting(messages, (RailDirection.INPUT, RailDirection.OUTPUT)),
        )
        with traced_request(tracer) as (request_span, req_id):
            t0 = time.monotonic()
            try:
                result = await self._do_check(messages, rail_types, req_id, tools=tools, conversation=conversation)
            except Exception:
                elapsed_ms = (time.monotonic() - t0) * 1000
                log.error("[%s] check failed time=%.1fms", req_id, elapsed_ms, exc_info=True)
                raise
            # The messages as the rails masked them, as _run_generate captures them. A check's
            # messages carry the checked response too, so an output mask must reach them as well,
            # and text a configured mask never decided on is withheld rather than recorded as sent.
            if self._content_capture_enabled:
                set_request_content(
                    request_span,
                    _check_input_for_capture(conversation),
                    _check_output_for_capture(result, conversation),
                )
            elapsed_ms = (time.monotonic() - t0) * 1000
            log.info(
                "[%s] check completed time=%.1fms status=%s",
                req_id,
                elapsed_ms,
                result.status.value,
            )
            return result

    async def _do_check(
        self,
        messages: LLMMessages,
        rail_types: Optional[list[RailType]],
        req_id: str,
        *,
        tools: Optional[list[dict]] = None,
        conversation: "_TurnConversation",
    ) -> RailsResult:
        """Core check pipeline: run the requested input, output and tool rails on messages."""
        manager = conversation.manager or self.rails_manager
        log.info("[%s] check called", req_id)
        log.debug("[%s] check messages=%s", req_id, truncate(messages))

        if rail_types is not None:
            rails_to_run = [rail_type.value for rail_type in rail_types]
        else:
            self._log_unrequested_tool_rails(messages, req_id)
            determined = _determine_rails_from_messages(messages)
            if determined is None:
                last = messages[-1].get("content") if messages else ""
                return RailsResult(status=RailStatus.PASSED, content=last if isinstance(last, str) else "")
            rails_to_run = determined["rails"]

        # Which direction's text the caller gets back, and so which rewrites it can observe: with
        # output rails in play the answer is the response, and an input rewrite is internal to the
        # check. Matches how LLMRails decides what ``check`` reports.
        reports_output = _reports_assistant_content(rails_to_run)
        if reports_output:
            pass_content = _get_last_content_by_role(messages, "assistant")
            conversation.reported_direction = RailDirection.OUTPUT
        else:
            pass_content = _get_last_content_by_role(messages, "user")
            conversation.reported_direction = RailDirection.INPUT
        original_content = pass_content

        if "tool_result" in rails_to_run:
            blocked = await self._check_tool_results(manager, messages, req_id)
            if blocked is not None:
                return blocked

        if "input" in rails_to_run:
            user_content = _get_last_content_by_role(messages, "user")
            # Skip when there is no user content: the content-safety action requires
            # user_input and would otherwise raise, surfacing a false BLOCK.
            if user_content:
                log.info("[%s] Running input rails", req_id)
                input_result = await manager.is_input_safe(messages)
                conversation.record_masks(RailDirection.INPUT, pending=input_result.rewrite_pending)
                if not input_result.is_safe:
                    log.info("[%s] Input blocked: %s", req_id, display_reason(input_result))
                    if self._metrics_enabled:
                        record_request_blocked(RailDirection.INPUT)
                    conversation.messages = _apply_input_rewrite_before_block(messages, input_result)
                    return _blocked_check_result(input_result)
                rewritten = _rewritten_user_message(input_result)
                if rewritten is not None:
                    log.info("[%s] Input rails rewrote the user message", req_id)
                    messages = rewrite_user_message(messages, rewritten)
                    conversation.messages = messages
                    if not reports_output:
                        pass_content = rewritten
            else:
                log.info("[%s] Input rails requested but no user content to check; skipping", req_id)

        if "tool_call" in rails_to_run:
            blocked = await self._check_latest_tool_calls(manager, messages, tools, req_id)
            if blocked is not None:
                return blocked

        if "output" in rails_to_run:
            bot_response = _get_last_content_by_role(messages, "assistant")
            # Skip when there is no assistant content: the content-safety action requires
            # bot_response and would otherwise raise, surfacing a false BLOCK.
            if bot_response:
                log.info("[%s] Running output rails", req_id)
                output_result = await manager.is_output_safe(messages, bot_response)
                conversation.record_masks(RailDirection.OUTPUT, pending=output_result.rewrite_pending)
                if not output_result.is_safe:
                    log.info("[%s] Output blocked: %s", req_id, display_reason(output_result))
                    if self._metrics_enabled:
                        record_request_blocked(RailDirection.OUTPUT)
                    conversation.messages = _apply_output_rewrite_before_block(messages, output_result)
                    return _blocked_check_result(output_result)
                rewritten = _rewritten_bot_message(output_result)
                if rewritten is not None:
                    log.info("[%s] Output rails rewrote the response", req_id)
                    pass_content = rewritten
                    messages = _rewrite_last_assistant_message(messages, rewritten)
                    conversation.messages = messages
            else:
                log.info("[%s] Output rails requested but no assistant content to check; skipping", req_id)

        # MODIFIED is decided by comparing content, as LLMRails does, and names no rail: a rewrite
        # is not a rail "triggering", and several rails may have contributed to the final text.
        if pass_content != original_content:
            return RailsResult(status=RailStatus.MODIFIED, content=pass_content)
        return RailsResult(status=RailStatus.PASSED, content=pass_content)

    def _validate_requested_rail_types(self, rail_types: list[RailType]) -> None:
        """Raise when a requested rail type has no rails to run."""
        for rail_type in rail_types:
            reason = self.unconfigured_rail_type_reason(self.config, rail_type)
            if reason is not None:
                raise RailTypeNotConfiguredError(reason)

    def _log_unrequested_tool_rails(self, messages: LLMMessages, req_id: str) -> None:
        """Say at INFO when auto-detection skips tool rails that could check this conversation."""
        tool_rails_configured = any(_rail_type_configured(self.config, rail_type) for rail_type in TOOL_RAIL_TYPES)
        if tool_rails_configured and _has_tool_traffic(messages):
            log.info(
                "[%s] tool rails are configured but were not requested; "
                "name tool_call or tool_result in rail_types to run them",
                req_id,
            )

    async def _check_tool_results(
        self, manager: RailsManager, messages: LLMMessages, req_id: str
    ) -> Optional[RailsResult]:
        """Run the tool-result rails, returning the blocked check result or None to continue."""
        log.info("[%s] Running tool result rails", req_id)
        result = await manager.are_tool_results_safe(messages)
        if result.is_safe:
            return None
        log.info("[%s] Tool results blocked: %s", req_id, display_reason(result))
        if self._metrics_enabled:
            record_request_blocked(RailDirection.INPUT)
        return _blocked_check_result(result)

    async def _check_latest_tool_calls(
        self, manager: RailsManager, messages: LLMMessages, tools: Optional[list[dict]], req_id: str
    ) -> Optional[RailsResult]:
        """Run the tool-call rails on the last assistant turn, returning the blocked check result or None."""
        log.info("[%s] Running tool call rails", req_id)
        llm_params = {"tools": tools if tools is not None else _main_model_tools(self.config)}
        result = await manager.are_latest_tool_calls_safe(messages, llm_params)
        if result.is_safe:
            return None
        log.info("[%s] Tool calls blocked: %s", req_id, display_reason(result))
        if self._metrics_enabled:
            record_request_blocked(RailDirection.OUTPUT)
        return _blocked_check_result(result)

    def _validate_streaming_with_output_rails(self) -> None:
        """Raise if output rails exist but streaming is not enabled for them."""
        if len(self.config.rails.output.flows) > 0 and not self._has_streaming_output_rails:
            raise StreamingNotSupportedError(
                "stream_async() cannot be used when output rails are configured but "
                "rails.output.streaming.enabled is False. Either set "
                "rails.output.streaming.enabled to True in your configuration, or use "
                "generate_async() instead of stream_async()."
            )

    def stream_async(
        self,
        messages: LLMMessages,
        options: Optional[Union[dict, GenerationOptions]] = None,
        include_metadata: Optional[bool] = False,
    ) -> AsyncIterator[Union[str, dict, ToolCallChunk]]:
        """Stream LLM response tokens with input/output rails applied.

        Returns an async iterator that yields string chunks (or dicts when
        ``include_metadata=True``) and completed ``ToolCallChunk`` events.
        Input rails run before any tokens are streamed.  If output rails are configured and streaming is enabled,
        tokens are buffered and checked using the same ``RollingBuffer`` /
        ``stream_first`` semantics as LLMRails.

        Args:
            messages: Conversation messages in OpenAI format.
            options: Optional GenerationOptions (llm_params are forwarded to
                the main LLM call).
            include_metadata: When True, chunks are dicts with ``text`` and
                ``metadata`` keys instead of plain strings.

        Returns:
            An async iterator of text chunks and completed ``ToolCallChunk`` events.

        Raises:
            StreamingNotSupportedError: If output rails are present but
                ``rails.output.streaming.enabled`` is False.
            ValueError: If ``include_metadata=True`` with output rails
                streaming enabled (BufferStrategy requires plain string chunks).
            StreamingCapacityExceededError: If the streaming concurrency
                limit is reached (load shedding).
        """
        self._validate_streaming_with_output_rails()

        # Speculative streaming (SG2): input rails race the LLM instead of blocking
        # before it.  Only check-first is supported — during the speculation window
        # tokens cannot reach the client, so stream_first is overridden to
        # check-first for speculative requests.  The warning for that override is
        # issued once at construction (see __init__), not per request.
        use_speculative = self._speculative_generation
        force_check_first = self._speculative_forces_check_first

        if include_metadata and self._has_streaming_output_rails:
            raise ValueError(
                "include_metadata=True is not supported when output rails streaming is enabled. "
                "BufferStrategy requires plain string chunks. Use include_metadata=False or "
                "disable output rails streaming."
            )

        # Normalize options once; the inner tasks below read both llm_params
        # (passed unchanged to the LLM call, including tool definitions) and the
        # per-request tool-rail toggles off the coerced GenerationOptions.
        options = _coerce_generation_options(options)
        llm_kwargs: dict = options.llm_params if (options and options.llm_params) else {}
        input_enabled = options.rails.input if options else True
        output_enabled = options.rails.output if options else True
        tool_result_enabled = options.rails.tool_result if options else True
        tool_call_enabled = options.rails.tool_call if options else True

        streaming_handler = StreamingHandler(include_metadata=include_metadata)
        # The output-rail wrapper is built before the generation task runs, so it cannot be handed
        # the messages by value: an input rail may rewrite them after that point.
        conversation = _TurnConversation(
            messages=messages, masks_pending=self._masks_awaiting(messages, (RailDirection.INPUT,))
        )
        # Tool calls assembled by the stream: _generation_task rebinds this (via
        # nonlocal) to the engine's finalized list and _wrapped_iterator reads it
        # after the content stream drains. The engine emits the complete list once
        # (see the shared model adapter), so a plain rebind is sufficient.
        accumulated_tool_calls: list[ToolCall] = []

        async def _tool_results_pass(manager) -> bool:
            """Run the tool-result rails; on a block, end the stream with the violation and return False."""
            req_id = get_request_id()
            log.info("[%s] Running tool result rails", req_id)
            tool_result = await manager.are_tool_results_safe(messages, enabled=tool_result_enabled)
            if tool_result.is_safe:
                return True
            log.info("[%s] Tool result blocked: %s", req_id, display_reason(tool_result))
            if self._metrics_enabled:
                record_request_blocked(RailDirection.INPUT)
            await streaming_handler.push_chunk(
                self._guardrails_violation_payload(
                    f"Blocked by tool result rails: {client_reason(tool_result)}", "tool_result_rails"
                )
            )
            await streaming_handler.push_chunk(END_OF_STREAM)  # type: ignore[arg-type]
            return False

        async def _end_stream_with_error(request_span, e: Exception) -> None:
            """Record a failure the stream swallows, then end the stream with its error payload."""
            # Mark the request span ERROR; record_span_error no-ops when
            # request_span is None (tracing disabled), so no extra guard
            # is needed and there's no ambient-context lookup to worry about.
            record_span_error(request_span, e)
            # Bump guardrails.requests.errors explicitly: the exception is
            # about to be swallowed (converted to an error-payload chunk),
            # so request_metrics's except branch never fires for the
            # streaming path.
            if self._metrics_enabled:
                record_request_error(e)
            await _end_stream_with_payload(e)

        async def _end_stream_with_payload(e: Exception) -> None:
            """End the stream with the error payload for ``e``, leaving the recording to the caller."""
            await streaming_handler.push_chunk(_stream_error_payload(e))
            await streaming_handler.push_chunk(END_OF_STREAM)  # type: ignore[arg-type]

        async def _speculation_admitted(request_span, manager) -> bool:
            """Run the tool-result rails ahead of the speculative race, as the non-streaming path does."""
            try:
                return await _tool_results_pass(manager)
            except Exception as e:
                log.error(
                    "[%s] Tool result rails failed before speculative generation", get_request_id(), exc_info=True
                )
                await _end_stream_with_error(request_span, e)
                return False

        async def _generation_task(request_span, manager, *, run_input_rails: bool = True, spec_stats: Optional[dict] = None):
            """Background task: input rails → stream LLM chunks → push to handler.

            ``request_span`` is the IORails request span (or ``None`` when
            tracing is disabled), captured by the caller from
            ``traced_request`` and passed in explicitly — never fetched via
            ``trace.get_current_span()`` which could return the host app's
            ambient span and pollute unrelated traces.

            When ``run_input_rails`` is False (speculative streaming), the
            tool-result and input rails are skipped here — the caller has run
            the tool-result rails already and runs the input rails in a
            concurrent task so LLM tokens start flowing immediately.  When
            ``spec_stats`` is provided, the task records its wall-clock duration
            into it (``generation_duration_ms``) for speculative telemetry, and
            leaves a failure there (``generation_error``) for the gate to
            record once its payload reaches the caller, since a verdict or a
            refusal may end the stream first.

            Inherits the request ID from the caller context via create_task().
            """
            nonlocal accumulated_tool_calls, messages
            req_id = get_request_id()
            t0 = time.monotonic()
            try:
                if run_input_rails:
                    # Step 0: Tool-result rails. Client/agent harness executes tool calls and sends
                    # results of execution to Main LLM along with prior conversation history
                    # Symmetric with INPUT rails for dialog use-case
                    if not await _tool_results_pass(manager):
                        return

                    # Step 1: Input rails (non-streaming)
                    log.info("[%s] Running input rails", req_id)
                    input_result = await manager.is_input_safe(messages, enabled=input_enabled)
                    if not input_result.is_safe:
                        log.info("[%s] Input blocked: %s", req_id, display_reason(input_result))
                        if self._metrics_enabled:
                            record_request_blocked(RailDirection.INPUT)
                        # The request span records ``conversation`` once the stream ends, so a mask applied
                        # ahead of the block has to reach it before the caller can see the stream close.
                        messages = _apply_input_rewrite_before_block(messages, input_result)
                        conversation.messages = messages
                        conversation.record_masks(RailDirection.INPUT, pending=input_result.rewrite_pending)
                        await streaming_handler.push_chunk(
                            self._guardrails_violation_payload(
                                f"Blocked by input rails: {client_reason(input_result)}", "input_rails"
                            )
                        )
                        await streaming_handler.push_chunk(END_OF_STREAM)  # type: ignore[arg-type]
                        return

                    # Input rails finish before the first token, so the rewrite reaches the model
                    # here, and the output rails through ``conversation`` rather than a stale capture.
                    rewritten = _rewritten_user_message(input_result)
                    if rewritten is not None:
                        log.info("[%s] Input rails rewrote the user message", req_id)
                        messages = rewrite_user_message(messages, rewritten)
                    conversation.messages = messages
                    conversation.record_masks(RailDirection.INPUT, pending=input_result.rewrite_pending)
                    # The model reads a turn the input mask never decided on, so its response may repeat it.
                    if input_result.rewrite_pending:
                        conversation.withhold(RailDirection.OUTPUT)

                # Step 2: Stream main LLM content from structured response.
                # delta_content is forwarded as text chunks; delta_tool_calls are
                # accumulated and surfaced as a terminal ToolCallChunk after the text
                # stream ends. Reasoning is dropped for LLMRails compatibility.
                log.info("[%s] Streaming main LLM", req_id)
                # Usage from the terminal usage-only chunk is folded into the END_OF_STREAM
                # frame below (not its own frame), matching LLMRails' single terminal frame.
                pending_usage_metadata: Optional[dict] = None

                async def consume_chunk(chunk: LLMResponseChunk) -> None:
                    nonlocal pending_usage_metadata
                    chunk_metadata = stream_chunk_metadata(chunk)
                    if chunk.delta_content:
                        await streaming_handler.push_chunk(chunk.delta_content, chunk_metadata)
                    elif chunk.usage is not None:
                        pending_usage_metadata = chunk_metadata

                response = await self.engine_registry.stream_model_call(
                    "main", messages, chunk_consumer=consume_chunk, **llm_kwargs
                )

                # While LLMResponseChunk.delta_reasoning is dropped explicitly,
                # think-tags embedded in delta_content are not. Give a warning
                # to reflect this asymmetry (once-per-request).
                accumulated_tool_calls = response.tool_calls or []
                full_content = response.content or ""
                if "<think>" in full_content or "</think>" in full_content:
                    log.warning(
                        "[%s] Streamed content contains <think> tags; model is leaking "
                        "reasoning via delta_content rather than delta_reasoning "
                        "(output rails will process reasoning tokens)",
                        req_id,
                    )

                if accumulated_tool_calls and not full_content:
                    log.info("[%s] Tool-call-only stream: output rails skipped", req_id)

                await streaming_handler.push_chunk(END_OF_STREAM, pending_usage_metadata)  # type: ignore[arg-type]
            except Exception as e:
                elapsed_ms = (time.monotonic() - t0) * 1000
                log.error(
                    "[%s] generation task failed time=%.1fms",
                    req_id,
                    elapsed_ms,
                    exc_info=True,
                )
                if spec_stats is None:
                    await _end_stream_with_error(request_span, e)
                else:
                    spec_stats["generation_error"] = e
                    await _end_stream_with_payload(e)
            finally:
                elapsed_ms = (time.monotonic() - t0) * 1000
                if spec_stats is not None:
                    spec_stats["generation_duration_ms"] = elapsed_ms
                log.info("[%s] generation task completed time=%.1fms", req_id, elapsed_ms)

        async def _wrapped_iterator():
            """Wrap the base iterator with semaphore-based concurrency control.

            Request-level metrics (``guardrails.requests``,
            ``guardrails.request.duration``, ``guardrails.requests.errors``)
            wrap the entire stream lifecycle, so a
            ``StreamingCapacityExceededError`` on the semaphore check bumps
            BOTH ``stream.rejections`` and
            ``requests.errors{error.type=StreamingCapacityExceededError}``
            — dual-signal semantics matching the non-streaming path.
            """
            # Ensure engines are running (idempotent if already started).
            # Kept outside ``request_metrics`` so duration matches the
            # non-streaming path (excludes one-time engine startup cost).
            await self.start()

            metrics_ctx = request_metrics() if self._metrics_enabled else nullcontext()
            with metrics_ctx:
                # Non-blocking acquire; raises immediately if all slots are taken.
                # locked() returns True when the semaphore value is 0.  Because there
                # is no await between the check and acquire(), no other coroutine can
                # interleave in asyncio's cooperative model, so this is race-free.
                if self._stream_semaphore.locked():
                    if self._metrics_enabled:
                        record_stream_rejected()
                    raise StreamingCapacityExceededError(
                        f"Streaming concurrency limit of {STREAM_MAX_CONCURRENCY} reached"
                    )
                await self._stream_semaphore.acquire()

                tracer = self._tracer if self._tracing_enabled else None
                # Track this stream as active while it holds the semaphore
                # permit; the CM decrements in its finally, just before the
                # outer ``semaphore.release()`` below.
                stream_active_ctx = stream_active_metric() if self._metrics_enabled else nullcontext()
                try:
                    with stream_active_ctx:
                        # traced_request is entered inside the async generator so the
                        # request span is the current OTEL context when create_task()
                        # below snapshots contextvars — that's what makes rail / LLM
                        # spans raised inside _generation_task attach as children.
                        with traced_request(tracer) as (request_span, req_id):
                            t0 = time.monotonic()
                            # Accumulate chunks the consumer actually receives.
                            # Declared outside the try so the outer finally can
                            # always reference it, even if the try body raises
                            # before any chunk is yielded.  Captured at stream end
                            # on the request span so we record exactly what reached
                            # the caller (including any output-rails error JSON
                            # injected on block).
                            delivered: list[str] = []
                            # Set if an error / guardrails-violation payload reaches
                            # the consumer, so the terminal tool-call chunk is
                            # suppressed (never surface tool calls after a failure/block).
                            error_emitted = False
                            # Speculative-streaming state, declared before the try so
                            # the outer finally can always reference them (defined even
                            # if the try body raises before assignment).
                            spec_stats: Optional[dict[str, Any]] = None
                            input_task: Optional[asyncio.Task] = None
                            task: Optional[asyncio.Task] = None
                            gate: Optional[AsyncGenerator[Union[str, dict], None]] = None
                            try:
                                log.info("[%s] stream_async called", req_id)
                                log.debug("[%s] stream_async messages=%s", req_id, truncate(messages))

                                manager = self.rails_manager
                                # Speculative streaming (SG2): once the tool-result rails
                                # pass, run input rails in a concurrent task so the LLM
                                # starts streaming right away, and skip input rails inside
                                # the generation task.  spec_stats collects telemetry filled
                                # by the input task, the generation task, and the gate.
                                if not use_speculative:
                                    task = asyncio.create_task(_generation_task(request_span, manager))
                                elif await _speculation_admitted(request_span, manager):
                                    spec_stats = {
                                        "first_completed": None,
                                        "first_rejector": GuardrailsAttributes.SPECULATIVE_FIRST_REJECTOR_NONE,
                                        # Set by the release only, so a request abandoned before the verdict saves nothing.
                                        "safe": False,
                                        "output_rails_early_reject": False,
                                        "cancellation_event": GuardrailsAttributes.SPECULATIVE_CANCELLATION_NONE,
                                    }
                                    input_task = asyncio.create_task(
                                        self._check_speculative_input_safety(
                                            messages, manager=manager, input_enabled=input_enabled, spec_stats=spec_stats
                                        )
                                    )
                                    task = asyncio.create_task(
                                        _generation_task(request_span, manager, run_input_rails=False, spec_stats=spec_stats)
                                    )
                                try:
                                    if self._has_streaming_output_rails:
                                        inner_iterator = self._run_output_rails_in_streaming(
                                            streaming_handler=streaming_handler,
                                            conversation=conversation,
                                            manager=manager,
                                            enabled=output_enabled,
                                            include_metadata=include_metadata,
                                            force_check_first=force_check_first,
                                        )
                                    else:
                                        # SG2 buffer-and-release: with no output rails configured,
                                        # speculation still runs.  Raw LLM tokens flow straight from
                                        # the streaming handler; when speculating, the gate below holds
                                        # them in the bounded release buffer until input rails pass,
                                        # then flushes.
                                        inner_iterator = streaming_handler

                                    if input_task is not None and spec_stats is not None and task is not None:
                                        gate = self._gate_on_input(
                                            inner_iterator,
                                            input_task,
                                            spec_stats,
                                            generation_task=task,
                                            include_metadata=include_metadata,
                                        )
                                        base_iterator = gate
                                    else:
                                        base_iterator = inner_iterator

                                    async for chunk in base_iterator:
                                        if chunk is not None:
                                            if _is_stream_error_chunk(chunk):
                                                error_emitted = True
                                            if self._content_capture_enabled:
                                                # Plain strings are the normal path.
                                                # Dicts arrive when include_metadata=True;
                                                # skip empty-string text fields so
                                                # metadata-only frames don't pollute
                                                # the captured output.
                                                if isinstance(chunk, str):
                                                    delivered.append(chunk)
                                                elif isinstance(chunk, dict):
                                                    text = chunk.get("text")
                                                    if isinstance(text, str) and text:
                                                        delivered.append(text)
                                            yield chunk
                                    # Emit assembled tool calls as the terminal chunk once
                                    # text + output rails finish, but only on a clean stream:
                                    # suppress after an error/guardrails block so the caller
                                    # never receives a tool call following a failure.
                                    if accumulated_tool_calls and not error_emitted:
                                        # ToolCallRail checks tool calls from the main LLM (OUTPUT)
                                        tool_call = await manager.are_tool_calls_safe(
                                            accumulated_tool_calls, llm_kwargs, enabled=tool_call_enabled
                                        )
                                        if not tool_call.is_safe:
                                            log.info(
                                                "[%s] Streamed tool call blocked: %s",
                                                req_id,
                                                display_reason(tool_call),
                                            )
                                            if self._metrics_enabled:
                                                record_request_blocked(RailDirection.OUTPUT)
                                            if spec_stats is not None:
                                                spec_stats["safe"] = False
                                            violation = self._guardrails_violation_payload(
                                                f"Blocked by tool call rails: {client_reason(tool_call)}",
                                                "tool_call_rails",
                                            )
                                            if self._content_capture_enabled:
                                                delivered.append(violation)
                                            yield _frame_for_stream(violation, include_metadata)
                                        else:
                                            if self._content_capture_enabled:
                                                delivered.append(
                                                    json.dumps(
                                                        {"tool_calls": _serialize_tool_calls(accumulated_tool_calls)}
                                                    )
                                                )
                                            yield ToolCallChunk(accumulated_tool_calls)
                                finally:
                                    try:
                                        if gate is not None:
                                            # Close now rather than at garbage collection, before the span is stamped.
                                            await gate.aclose()
                                    finally:
                                        # Runs even when closing the gate raises, so generation never outlives the stream.
                                        if task is not None:
                                            await _cancel_and_drain((task,), req_id)
                            except Exception:
                                elapsed_ms = (time.monotonic() - t0) * 1000
                                log.error("[%s] stream_async failed time=%.1fms", req_id, elapsed_ms, exc_info=True)
                                if spec_stats is not None:
                                    # A request that ends in an error saved nothing, whatever the input verdict was.
                                    spec_stats["safe"] = False
                                raise
                            finally:
                                elapsed_ms = (time.monotonic() - t0) * 1000
                                log.info("[%s] stream_async completed time=%.1fms", req_id, elapsed_ms)
                                # Capture input + accumulated output onto the request
                                # span before it closes.  Always runs (normal exit,
                                # error, or consumer cancellation) so an errored
                                # stream still records whatever reached the caller.
                                # Empty `delivered` -> output_text=None so we don't
                                # falsely claim an "" assistant message was produced.
                                # Text a configured mask never decided on is withheld.
                                if self._content_capture_enabled:
                                    output_text = "".join(delivered) if delivered else None
                                    set_request_content(
                                        request_span,
                                        _generation_input_for_capture(conversation),
                                        _generation_output_for_capture(conversation, output_text),
                                    )
                                # Stamp speculative-generation telemetry on the request
                                # span.  Runs after teardown so both task durations are
                                # recorded (the generation task's finally has run once it
                                # was awaited above).  overlap ≈ min(both durations) since
                                # both tasks start together; time_saved is the overlap for
                                # safe requests and 0 for rejected ones.
                                if use_speculative and spec_stats is not None:
                                    # The gate turned this error into a chunk, so no exception reached request_metrics.
                                    stream_error = spec_stats.get("error")
                                    if stream_error is not None:
                                        record_span_error(request_span, stream_error)
                                        if self._metrics_enabled:
                                            record_request_error(stream_error)
                                    rails_ms = spec_stats.get("rails_duration_ms")
                                    gen_ms = spec_stats.get("generation_duration_ms")
                                    overlap_ms = (
                                        min(rails_ms, gen_ms) if rails_ms is not None and gen_ms is not None else None
                                    )
                                    time_saved_ms = (
                                        None if overlap_ms is None else (overlap_ms if spec_stats.get("safe") else 0.0)
                                    )
                                    set_speculative_span_attrs(
                                        request_span,
                                        spec_stats.get("first_completed")
                                        or GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_GENERATION,
                                        spec_stats.get(
                                            "first_rejector", GuardrailsAttributes.SPECULATIVE_FIRST_REJECTOR_NONE
                                        ),
                                        rails_duration_ms=rails_ms,
                                        generation_duration_ms=gen_ms,
                                        overlap_ms=overlap_ms,
                                        time_saved_ms=time_saved_ms,
                                        cancellation_event=spec_stats.get("cancellation_event"),
                                        # Only meaningful when output rails are in the
                                        # pipeline: with none configured, stamping False
                                        # would assert they did not early-reject when
                                        # there were none to reject.  Gate at the single
                                        # read site — the writes are spread across the
                                        # gate and are easy to miss one of.
                                        output_rails_early_reject=(
                                            spec_stats.get("output_rails_early_reject")
                                            if self._has_streaming_output_rails
                                            else None
                                        ),
                                        output_rails_speculation_chunks=spec_stats.get(
                                            "output_rails_speculation_chunks"
                                        ),
                                        output_rails_wasted_chunks=spec_stats.get("output_rails_wasted_chunks"),
                                        release_queue_duration_ms=spec_stats.get("release_queue_duration_ms"),
                                        release_queue_chunk_count=spec_stats.get("release_queue_chunk_count"),
                                    )
                finally:
                    self._stream_semaphore.release()

        return _wrapped_iterator()

    async def _check_speculative_input_safety(
        self,
        messages: LLMMessages,
        *,
        manager: RailsManager,
        input_enabled: Union[bool, list[str]] = True,
        spec_stats: Optional[dict] = None,
    ) -> Union[RailResult, _RailFailure]:
        """Run the input rails for speculative streaming, returning an escaped exception as ``_RailFailure``."""
        req_id = get_request_id()
        t0 = time.monotonic()
        try:
            return await manager.is_input_safe(messages, enabled=input_enabled)
        except Exception as e:
            # Not re-raised: stream_async has already sent 200 OK, so a raise would truncate the stream.
            log.error("[%s] Speculative input rails failed: %s", req_id, e, exc_info=True)
            return _RailFailure(e)
        finally:
            if spec_stats is not None:
                spec_stats["rails_duration_ms"] = (time.monotonic() - t0) * 1000

    async def _gate_on_input(
        self,
        base_iterator: AsyncIterator[Union[str, dict]],
        input_task: "asyncio.Task",
        spec_stats: dict,
        *,
        generation_task: "asyncio.Task",
        include_metadata: Optional[bool] = False,
    ) -> AsyncGenerator[Union[str, dict], None]:
        """Hold streamed chunks until the input rails decide, then release or drop them (SG2)."""
        req_id = get_request_id()
        input_rails = GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_INPUT_RAILS
        generation = GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_GENERATION
        output_rails = GuardrailsAttributes.SPECULATIVE_FIRST_COMPLETED_OUTPUT_RAILS
        no_rejector = GuardrailsAttributes.SPECULATIVE_FIRST_REJECTOR_NONE
        no_cancellation = GuardrailsAttributes.SPECULATIVE_CANCELLATION_NONE

        held: list = []
        hold_start: Optional[float] = None
        # Kept current as chunks arrive: a caller that stops at the final frame never runs this gate's finally.
        spec_stats["output_rails_speculation_chunks"] = 0

        def _mark_reject_input(reason, first_completed, cancellation_event):
            spec_stats["first_completed"] = first_completed
            spec_stats["first_rejector"] = input_rails
            spec_stats["cancellation_event"] = cancellation_event
            spec_stats["output_rails_wasted_chunks"] = len(held)
            spec_stats["safe"] = False
            return _frame_for_stream(
                self._guardrails_violation_payload(f"Blocked by input rails: {reason}", "input_rails"),
                include_metadata,
            )

        def _mark_error(exc, first_completed, cancellation_event):
            """End the stream on an error rather than a rejection; the caller's ``finally`` records it."""
            spec_stats["error"] = exc
            spec_stats["first_completed"] = first_completed
            spec_stats["first_rejector"] = no_rejector
            spec_stats["cancellation_event"] = cancellation_event
            spec_stats["output_rails_wasted_chunks"] = len(held)
            spec_stats["safe"] = False
            return _frame_for_stream(_stream_error_payload(exc), include_metadata)

        def _mark_release(first_completed):
            spec_stats["first_completed"] = first_completed
            spec_stats["safe"] = True
            spec_stats["release_queue_chunk_count"] = len(held)
            if hold_start is not None:
                spec_stats["release_queue_duration_ms"] = (time.monotonic() - hold_start) * 1000

        def _mark_final_chunk(chunk):
            """Record the output-rail refusal or the generation error that ``chunk`` ends the stream with."""
            if _is_output_refusal(chunk):
                spec_stats["first_rejector"] = output_rails
            else:
                # Recorded only here, as a generation error queued behind a refusal never reaches the caller.
                spec_stats["error"] = spec_stats.get("generation_error")
                spec_stats["first_rejector"] = no_rejector
            spec_stats["safe"] = False

        def _verdict_frame(first_completed, cancellation_event):
            """The frame that ends the stream on the input verdict, or None to release the held chunks."""
            input_result = input_task.result()
            if isinstance(input_result, _RailFailure):
                # Logged with its traceback where it was caught.
                log.info("[%s] Input rails failed (speculative streaming)", req_id)
                return _mark_error(input_result.exc, first_completed, cancellation_event)
            if not input_result.is_safe:
                log.info("[%s] Input blocked (speculative streaming): %s", req_id, display_reason(input_result))
                if self._metrics_enabled:
                    record_request_blocked(RailDirection.INPUT)
                return _mark_reject_input(client_reason(input_result), first_completed, cancellation_event)
            _mark_release(first_completed)
            return None

        chunks = aiter(base_iterator)
        next_chunk: Optional[asyncio.Future] = None
        stream_ended = False
        # A generation error read before the input verdict, sent after the held chunks if the input rails pass.
        generation_error_chunk: Optional[Union[str, dict]] = None

        async def _stop_in_flight(pending_read: Optional[asyncio.Future]) -> None:
            """Cancel the work still running before a frame that ends the stream, since the caller may stop reading there."""
            await _cancel_and_drain((pending_read, input_task, generation_task), req_id)

        try:
            # Race each chunk against the verdict, so held chunks go out as soon as the verdict lands.
            while not input_task.done():
                if next_chunk is None:
                    next_chunk = asyncio.ensure_future(anext(chunks, _END_OF_CHUNKS))
                await asyncio.wait({next_chunk, input_task}, return_when=asyncio.FIRST_COMPLETED)
                if not next_chunk.done():
                    break
                arrived, next_chunk = next_chunk, None
                try:
                    chunk = arrived.result()
                except Exception:
                    # Stopped first, since generation keeps filling an unbounded queue while the verdict is pending.
                    await _cancel_and_drain((generation_task,), req_id)
                    # Without speculation the input verdict comes before any output rail runs, so it wins here too.
                    await input_task
                    frame = _verdict_frame(input_rails, GuardrailsAttributes.SPECULATIVE_CANCELLATION_GENERATION)
                    if frame is None:
                        raise
                    held.clear()
                    yield frame
                    return
                if chunk is _END_OF_CHUNKS:
                    stream_ended = True
                    break

                if _is_stream_error_chunk(chunk):
                    if not _is_output_refusal(chunk):
                        # Without speculation the input verdict comes before generation starts, so it wins here too.
                        generation_error_chunk = chunk
                        stream_ended = True
                        break
                    # An output-rail refusal refuses the request whatever the input verdict, so it goes out at once.
                    _mark_final_chunk(chunk)
                    spec_stats["first_completed"] = output_rails
                    spec_stats["output_rails_early_reject"] = True
                    spec_stats["cancellation_event"] = GuardrailsAttributes.SPECULATIVE_CANCELLATION_INPUT_RAILS
                    spec_stats["output_rails_wasted_chunks"] = len(held)
                    held.clear()
                    log.info("[%s] Speculative stream short-circuit (%s)", req_id, spec_stats["first_rejector"])
                    await _stop_in_flight(next_chunk)
                    yield chunk
                    return

                spec_stats["output_rails_speculation_chunks"] += 1
                if hold_start is None:
                    hold_start = time.monotonic()
                held.append(chunk)

                if not input_task.done() and len(held) >= self._speculative_max_buffered_chunks:
                    # Aborting rather than waiting for the verdict stops generation, which caps what the request holds.
                    log.warning("[%s] Speculative release buffer full (%d) before the input verdict", req_id, len(held))
                    overflow = SpeculationBufferOverflowError(
                        f"Generation filled rails.input.speculative_max_buffered_chunks ({len(held)}) "
                        "before the input rails finished"
                    )
                    error_chunk = _mark_error(
                        overflow, generation, GuardrailsAttributes.SPECULATIVE_CANCELLATION_GENERATION
                    )
                    held.clear()
                    await _stop_in_flight(next_chunk)
                    yield error_chunk
                    return

            if stream_ended:
                # Generation finished first, so nothing is cancelled whatever the verdict.
                await input_task
                frame = _verdict_frame(generation, no_cancellation)
            else:
                frame = _verdict_frame(input_rails, GuardrailsAttributes.SPECULATIVE_CANCELLATION_GENERATION)
            if frame is not None:
                held.clear()
                await _stop_in_flight(next_chunk)
                yield frame
                return

            for held_chunk in held:
                yield held_chunk
            held.clear()
            # A refusal or error from here on is the last chunk, and generation stops before it goes out.
            if generation_error_chunk is not None:
                _mark_final_chunk(generation_error_chunk)
                await _stop_in_flight(None)
                yield generation_error_chunk
                return
            if next_chunk is not None:
                pending, next_chunk = next_chunk, None
                chunk = await pending
                if chunk is _END_OF_CHUNKS:
                    return
                if _is_stream_error_chunk(chunk):
                    _mark_final_chunk(chunk)
                    await _stop_in_flight(None)
                    yield chunk
                    return
                yield chunk
            if not stream_ended:
                async for chunk in chunks:
                    if _is_stream_error_chunk(chunk):
                        _mark_final_chunk(chunk)
                        await _stop_in_flight(None)
                        yield chunk
                        return
                    yield chunk
        finally:
            await _cancel_and_drain((next_chunk, input_task), req_id)

    async def _run_output_rails_in_streaming(
        self,
        streaming_handler: AsyncIterator[Union[str, dict]],
        conversation: "_TurnConversation",
        *,
        manager: Optional[RailsManager] = None,
        enabled: Union[bool, list[str]] = True,
        include_metadata: Optional[bool] = False,
        force_check_first: bool = False,
    ) -> AsyncGenerator[Union[str, dict], None]:
        """Buffer streamed chunks and run output rails on each batch.

        Uses the same ``RollingBuffer`` and ``stream_first`` semantics as
        LLMRails:
        - ``stream_first=True``: yield chunks immediately, then run output
          rails.  If unsafe, inject an error and stop.
        - ``stream_first=False``: run output rails first, only yield chunks
          if safe.

        A rewrite is applied rather than declined, which holds only where it maps onto what is
        still to be sent -- hence the ``RailsConfig`` refusal of ``stream_first`` and a context
        window alongside a rewriting rail.

        ``force_check_first`` overrides the configured ``stream_first`` to
        check-first behavior.  Speculative streaming (SG2) sets this so that
        validated chunks are produced (never pre-yielded) — during the
        speculation window tokens cannot reach the client before the input
        rails verdict is known.
        """

        # Unpack streaming config and get the buffer strategy
        output_streaming_config = self.config.rails.output.streaming
        stream_first = output_streaming_config.stream_first and not force_check_first
        manager = manager or self.rails_manager
        buffer_strategy = get_buffer_strategy(output_streaming_config)

        async for chunk_batch in buffer_strategy(streaming_handler):
            user_output_chunks = chunk_batch.user_output_chunks
            bot_response_chunk = buffer_strategy.format_chunks(chunk_batch.processing_context)

            # If the batch contains an error chunk (generation or downstream HTTP),
            # yield it directly and stop — don't feed error JSON through output rails.
            for chunk in user_output_chunks:
                if _is_stream_error_chunk(chunk):
                    yield chunk
                    return

            if stream_first:
                for chunk in user_output_chunks:
                    yield chunk

            # Run output rails on the accumulated context. Skip when content is empty
            # (e.g. tool-call-only response) to avoid a pointless is_output_safe("") call.
            req_id = get_request_id()
            if not bot_response_chunk:
                if not stream_first:
                    for chunk in user_output_chunks:
                        yield chunk
                continue

            log.info("[%s] Running output rails", req_id)
            output_result = await manager.is_output_safe(conversation.messages, bot_response_chunk, enabled=enabled)
            if not output_result.is_safe:
                log.info("[%s] Output blocked: %s", req_id, display_reason(output_result))
                if self._metrics_enabled:
                    record_request_blocked(RailDirection.OUTPUT)
                violation = self._guardrails_violation_payload(
                    f"Blocked by output rails: {client_reason(output_result)}", "output_rails"
                )
                yield _frame_for_stream(violation, include_metadata)
                return
            if output_result.rewrite_pending:
                # This batch goes out with a configured mask unrun, and a later batch cannot take that back.
                conversation.withhold(RailDirection.OUTPUT)

            rewritten = _rewritten_bot_message(output_result)
            if rewritten is not None and stream_first:
                # No config reaches here: ``RailsConfig`` refuses ``stream_first`` alongside a
                # rail that declares a rewrite, and one the catalog cannot describe never runs on
                # this engine. What is left is a manifest declaring no target whose action rewrites
                # anyway -- and the batch has gone, so stopping is all that remains.
                log.error("[%s] Output rewrite arrived after the batch was streamed", req_id)
                violation = self._guardrails_violation_payload(
                    "Blocked by output rails: a rewrite could not be applied to the stream", "output_rails"
                )
                yield _frame_for_stream(violation, include_metadata)
                return

            if not stream_first:
                if rewritten is None:
                    for chunk in user_output_chunks:
                        yield chunk
                else:
                    # One frame: with ``context_size`` at zero the judged window is this batch.
                    log.info("[%s] Output rails rewrote the streamed batch", req_id)
                    yield _frame_for_stream(rewritten, include_metadata)
