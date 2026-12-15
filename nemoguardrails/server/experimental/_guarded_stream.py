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

"""Apply buffered output checks to provider-native event streams."""

import logging
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from nemoguardrails.server.experimental._buffered_kernel import (
    InspectionStage,
    OperationBlocked,
    OperationCheckFailed,
    OperationModificationUnsupported,
    OperationProjectionFailed,
)
from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentChecker,
    ContentCheckFailed,
    OutputContentCheck,
    StreamBufferingPolicy,
    UnsupportedContentModification,
    _ResolvedContentChecker,
    prepare_stream_context,
    validate_content_check_decision,
)
from nemoguardrails.server.experimental._guarded_operation import UnsupportedGuardedPayload
from nemoguardrails.server.experimental._http_kernel import BufferedHttpResponse
from nemoguardrails.server.experimental._stream_cleanup import StreamClose, close_stream
from nemoguardrails.server.experimental.provider.inspection import InspectionCheck, InspectionView
from nemoguardrails.server.experimental.provider.sse import (
    AmbiguousServerSentEvent,
    ServerSentEvent,
    ServerSentEventTooLarge,
    TruncatedServerSentEvent,
    iter_sse_events,
)
from nemoguardrails.server.experimental.provider.stream import (
    ProviderStreamAdapter,
    StreamEventRole,
    UnsupportedProviderStream,
    validate_stream_event,
)
from nemoguardrails.server.experimental.provider.types import GuardedMessage

log = logging.getLogger(__name__)


class UnsupportedStreamInspection(ValueError):
    """Report an output policy that cannot safely release a guarded stream."""


class PendingStreamBufferTooLarge(ValueError):
    """Report unchecked provider events that exceed the buffering limit."""


class StreamSnapshotHistoryTooLarge(ValueError):
    """Report snapshot verification state that exceeds the stream limit."""


@dataclass(frozen=True, slots=True)
class StreamUpstreamFailed:
    """Stop a stream when its upstream byte iterator fails."""

    failure: BaseException


@dataclass(frozen=True, slots=True)
class StreamProcessingFailed:
    """Stop a stream when guarded stream processing fails unexpectedly."""

    failure: BaseException


@dataclass(frozen=True, slots=True)
class StreamInspectionUnsupported:
    """Stop before dispatch when output inspection cannot guard a stream."""

    failure: UnsupportedStreamInspection


StreamOutcome = (
    OperationBlocked
    | OperationCheckFailed
    | OperationModificationUnsupported
    | OperationProjectionFailed
    | StreamInspectionUnsupported
    | StreamUpstreamFailed
    | StreamProcessingFailed
)
StreamOutcomeRenderer = Callable[[StreamOutcome], BufferedHttpResponse]


@dataclass(frozen=True, slots=True)
class _PendingStreamEvent:
    event: ServerSentEvent
    has_guarded_text: bool


@dataclass(frozen=True, slots=True)
class _TextWindow:
    processing: tuple[str, ...]
    release_count: int


class _UpstreamStreamFailure(Exception):
    def __init__(self, failure: BaseException):
        super().__init__(str(failure))
        self.failure = failure


def validate_streaming_policy(streaming_policy: StreamBufferingPolicy | None) -> None:
    """Require output streams to buffer every guarded delta before release."""

    if streaming_policy is None:
        raise UnsupportedStreamInspection("Guarded output streaming requires a buffering policy.")
    if streaming_policy.release_before_check:
        raise UnsupportedStreamInspection("Guarded streams cannot release output before checking it.")


def _take_checked_events(
    pending: list[_PendingStreamEvent],
    text_count: int,
) -> tuple[ServerSentEvent, ...]:
    checked_count = 0
    end = 0
    for end, event in enumerate(pending, start=1):
        if event.has_guarded_text:
            checked_count += 1
        if checked_count == text_count:
            break
    checked = pending[:end]
    del pending[:end]
    return tuple(event.event for event in checked)


async def _text_windows(
    source: AsyncIterator[str | ServerSentEvent],
    *,
    chunk_size: int,
    context_size: int,
) -> AsyncIterator[_TextWindow | ServerSentEvent]:
    context: list[str] = []
    pending: list[str] = []
    async for text in source:
        if isinstance(text, ServerSentEvent):
            yield text
            continue
        pending.append(text)
        if len(pending) < chunk_size:
            continue
        processing = context + pending
        yield _TextWindow(tuple(processing), len(pending))
        context = processing[-context_size:] if context_size else []
        pending = []
    if pending:
        yield _TextWindow(tuple(context + pending), len(pending))


async def _guard_upstream(source: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    try:
        async for chunk in source:
            if not isinstance(chunk, bytes):
                raise TypeError("A provider stream must yield bytes.")
            yield chunk
    except Exception as failure:
        raise _UpstreamStreamFailure(failure) from failure


def _log_outcome(outcome: StreamOutcome) -> None:
    """Record why a guarded stream stopped, by type and stage only.

    Failure messages and tracebacks can carry provider or checked text, so
    they are never logged. Blocks are normal checker decisions and are not
    logged here.
    """
    if isinstance(outcome, OperationBlocked):
        return
    failure = outcome.failure
    if isinstance(failure, ContentCheckFailed):
        failure = failure.cause
    staged = OperationCheckFailed | OperationModificationUnsupported | OperationProjectionFailed
    stage = outcome.stage.value if isinstance(outcome, staged) else "stream"
    log.warning("Guarded stream stopped: %s at %s stage (%s)", type(outcome).__name__, stage, type(failure).__name__)


def _encoded_outcome(
    outcome: StreamOutcome,
    *,
    adapter: ProviderStreamAdapter,
    render_outcome: StreamOutcomeRenderer,
) -> tuple[bytes, ...]:
    _log_outcome(outcome)
    response = render_outcome(outcome)
    return tuple(adapter.encode_error(response.body))


async def guard_provider_stream(
    source: AsyncIterator[bytes],
    *,
    checker: ContentChecker | _ResolvedContentChecker,
    streaming_policy: StreamBufferingPolicy | None,
    input_message: GuardedMessage | InspectionView | None,
    adapter: ProviderStreamAdapter,
    render_outcome: StreamOutcomeRenderer,
    max_event_bytes: int = 1024 * 1024,
    max_pending_bytes: int = 10 * 1024 * 1024,
    close: StreamClose | None = None,
) -> AsyncIterator[bytes]:
    """Release provider SSE events only after required output checks pass.

    Output context is independent of input inspection. Resolved checkers declare
    their context requirements; legacy callbacks require one user text message.
    The input_message argument also accepts an inspection view or absent context
    and is normalized before any events are consumed.

    Iteration attempts bounded, shielded cleanup of ``source`` and the optional
    resource-owner ``close`` callback, including when arguments are rejected.
    Iterator termination alone cannot recover interrupted generator cleanup;
    callers owning external resources must supply their independent closer.
    A stream never iterated does not run cleanup, so its caller retains ownership.
    Validated data-less keepalive prefixes are
    released promptly; they never overtake pending payloads or terminal events.
    """

    try:
        context = prepare_stream_context(checker, input_message, inspecting=streaming_policy is not None)
        if any(type(limit) is not int or limit <= 0 for limit in (max_event_bytes, max_pending_bytes)):
            raise ValueError("Stream byte limits must be positive.")
    except (TypeError, ValueError):
        await close_stream(source, close=close)
        raise

    try:
        if streaming_policy is None:
            async for chunk in source:
                yield chunk
            return
        validate_streaming_policy(streaming_policy)

        pending: list[_PendingStreamEvent] = []
        pending_bytes = 0
        observed_text: list[str] = []
        observed_text_bytes = 0
        snapshot_history_complete = True

        async def text_deltas() -> AsyncIterator[str | ServerSentEvent]:
            nonlocal observed_text_bytes, pending_bytes, snapshot_history_complete
            async for event in iter_sse_events(_guard_upstream(source), max_event_bytes=max_event_bytes):
                classified = adapter.classify_event(event)
                validate_stream_event(adapter.contract, classified)
                if not pending and event.data is None and classified.role is StreamEventRole.OPAQUE_METADATA:
                    yield event
                    continue
                if classified.role is StreamEventRole.TEXT_SNAPSHOT:
                    if not snapshot_history_complete:
                        raise StreamSnapshotHistoryTooLarge(
                            "Provider stream text exceeds the configured snapshot verification limit."
                        )
                    if classified.text != "".join(observed_text):
                        raise UnsupportedProviderStream(
                            "A provider stream text snapshot does not match the guarded text deltas."
                        )
                text = classified.text if classified.role is StreamEventRole.GUARDED_TEXT else None
                pending.append(_PendingStreamEvent(event, has_guarded_text=bool(text)))
                pending_bytes += len(event.raw)
                if pending_bytes > max_pending_bytes:
                    raise PendingStreamBufferTooLarge(
                        "Unchecked provider stream events exceed the configured buffering limit."
                    )
                if text:
                    if snapshot_history_complete:
                        # JSON escapes can produce lone surrogates, for example half of a
                        # pair split across deltas. Clients receive them as sent, so the
                        # proxy relays them too and only needs a byte count here.
                        observed_text_bytes += len(text.encode("utf-8", "surrogatepass"))
                        if observed_text_bytes > max_event_bytes:
                            observed_text.clear()
                            snapshot_history_complete = False
                        else:
                            observed_text.append(text)
                    yield text
            adapter.validate_end_of_stream()

        async for window in _text_windows(
            text_deltas(),
            chunk_size=streaming_policy.chunk_size,
            context_size=streaming_policy.context_size,
        ):
            if isinstance(window, ServerSentEvent):
                yield window.raw
                continue
            checked_events = _take_checked_events(pending, window.release_count)
            pending_bytes -= sum(len(event.raw) for event in checked_events)
            try:
                output_content = "".join(window.processing)
                if isinstance(checker, _ResolvedContentChecker):
                    view = InspectionView.text(GuardedMessage("assistant", output_content))
                    result = await checker.inspect(InspectionCheck(view, view.subjects[0], context))
                else:
                    assert context is not None
                    result = await checker.check_output(OutputContentCheck(context.single_text("user"), output_content))
                decision = validate_content_check_decision(result)
            except UnsupportedContentModification as failure:
                outcome: StreamOutcome = OperationModificationUnsupported(InspectionStage.OUTPUT, failure)
            except Exception as failure:
                outcome = OperationCheckFailed(
                    InspectionStage.OUTPUT,
                    ContentCheckFailed("The output content check failed.", failure),
                )
            else:
                if isinstance(decision, ContentAllowed):
                    for event in checked_events:
                        yield event.raw
                    continue
                if isinstance(decision, ContentBlocked):
                    outcome = OperationBlocked(InspectionStage.OUTPUT, decision)
                else:
                    outcome = OperationCheckFailed(InspectionStage.OUTPUT, decision)
            for chunk in _encoded_outcome(outcome, adapter=adapter, render_outcome=render_outcome):
                yield chunk
            return

        for event in pending:
            yield event.event.raw
    except (
        AmbiguousServerSentEvent,
        PendingStreamBufferTooLarge,
        ServerSentEventTooLarge,
        TruncatedServerSentEvent,
        StreamSnapshotHistoryTooLarge,
        UnsupportedProviderStream,
    ) as failure:
        outcome = OperationProjectionFailed(
            InspectionStage.OUTPUT,
            UnsupportedGuardedPayload(str(failure) or "The provider stream does not match the guarded content schema."),
        )
        for chunk in _encoded_outcome(outcome, adapter=adapter, render_outcome=render_outcome):
            yield chunk
    except _UpstreamStreamFailure as failure:
        for chunk in _encoded_outcome(
            StreamUpstreamFailed(failure.failure),
            adapter=adapter,
            render_outcome=render_outcome,
        ):
            yield chunk
    except Exception as failure:
        for chunk in _encoded_outcome(
            StreamProcessingFailed(failure),
            adapter=adapter,
            render_outcome=render_outcome,
        ):
            yield chunk
    finally:
        await close_stream(source, close=close)
