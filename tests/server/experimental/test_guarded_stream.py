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
import json

import anyio
import pytest

from nemoguardrails.server.experimental import _stream_cleanup
from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentCheckFailed,
    StreamBufferingPolicy,
    UnsupportedContentModification,
)
from nemoguardrails.server.experimental._guarded_stream import (
    StreamInspection,
    StreamProcessingFailed,
    StreamUpstreamFailed,
    UnsupportedStreamInspection,
    guard_provider_stream,
    validate_streaming_policy,
)
from nemoguardrails.server.experimental._http_kernel import BufferedHttpResponse
from nemoguardrails.server.experimental._inspection import (
    OperationBlocked,
    OperationCheckFailed,
    OperationModificationUnsupported,
    OperationProjectionFailed,
)
from nemoguardrails.server.experimental._json_payload import parse_json_object
from nemoguardrails.server.experimental.provider.inspection import (
    InspectionContext,
    InspectionMessage,
)
from nemoguardrails.server.experimental.provider.stream import (
    ClassifiedStreamAdapter,
    GuardedStreamEvent,
    StreamCapabilityProfile,
    StreamEventRole,
    StreamProjectionContract,
    StreamShapeCoverage,
    UnsupportedProviderStream,
)
from tests.server.experimental.checkers import resolved_stream_checker

_CONTRACT = StreamProjectionContract(
    projection_id="test.stream",
    profile=StreamCapabilityProfile.SINGLE_TEXT_DELTA_V1,
    shapes=StreamShapeCoverage(
        guarded_shapes=frozenset({"text"}),
        snapshot_shapes=frozenset({"snapshot"}),
        opaque_shapes=frozenset({"metadata", "end"}),
        provider_error_shapes=frozenset({"error"}),
    ),
)


class StaticChecker:
    def __init__(self, decisions=()):
        self.decisions = list(decisions)
        self.calls = []

    async def inspect(self, check):
        self.calls.append(check)
        decision = self.decisions.pop(0) if self.decisions else ContentAllowed()
        if isinstance(decision, Exception):
            raise decision
        return decision


class Classifier:
    contract = _CONTRACT

    def classify_event(self, event):
        if event.data == b"[END]":
            return GuardedStreamEvent("end", StreamEventRole.OPAQUE_METADATA)
        try:
            payload = parse_json_object(event.data or b"")
        except ValueError as error:
            raise UnsupportedProviderStream("unsupported fake stream event") from error
        if "error" in payload:
            return GuardedStreamEvent("error", StreamEventRole.PROVIDER_ERROR)
        if "snapshot" in payload:
            return GuardedStreamEvent("snapshot", StreamEventRole.TEXT_SNAPSHOT, payload["snapshot"])
        if "text" in payload:
            return GuardedStreamEvent("text", StreamEventRole.GUARDED_TEXT, payload["text"])
        return GuardedStreamEvent("metadata", StreamEventRole.OPAQUE_METADATA)


class Hooks:
    def __init__(self):
        self.observed = []
        self.finished = False
        self.encoded = []

    def observe_event(self, event, classified):
        self.observed.append((event, classified))

    def validate_end_of_stream(self):
        self.finished = True

    def encode_error(self, rendered_body):
        self.encoded.append(rendered_body)
        return (b"data: " + rendered_body + b"\n\n", b"data: [END]\n\n")


class Source:
    def __init__(self, chunks, failure=None):
        self.chunks = iter(chunks)
        self.failure = failure
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.chunks)
        except StopIteration:
            if self.failure is not None:
                failure, self.failure = self.failure, None
                raise failure
            raise StopAsyncIteration

    async def aclose(self):
        self.closed = True


def render_outcome(outcome):
    if isinstance(outcome, OperationBlocked):
        code = "blocked"
    elif isinstance(outcome, OperationCheckFailed):
        code = "check_failed"
    elif isinstance(outcome, OperationModificationUnsupported):
        code = "modification_unsupported"
    elif isinstance(outcome, OperationProjectionFailed):
        code = "unsupported_stream"
    elif isinstance(outcome, StreamUpstreamFailed):
        code = "upstream_failed"
    elif isinstance(outcome, StreamProcessingFailed):
        code = "processing_failed"
    else:
        raise AssertionError("unknown outcome")
    return BufferedHttpResponse(200, (), json.dumps({"code": code}).encode())


def stream_event(payload):
    return b"data: " + json.dumps(payload, separators=(",", ":")).encode() + b"\n\n"


async def collect(source, checker, hooks, policy=StreamBufferingPolicy(1, 0), **limits):
    return b"".join(
        [
            chunk
            async for chunk in guard_provider_stream(
                source,
                inspection=StreamInspection(
                    resolved_stream_checker(checker, policy),
                    InspectionContext((InspectionMessage("user", "question"),)),
                ),
                adapter=ClassifiedStreamAdapter(Classifier(), hooks),
                render_outcome=render_outcome,
                **limits,
            )
        ]
    )


@pytest.mark.asyncio
async def test_guarded_stream_checks_windows_before_releasing_original_events():
    events = [
        stream_event({"meta": 1}),
        stream_event({"text": "one "}),
        stream_event({"text": "two "}),
        stream_event({"text": "three"}),
        b"data: [END]\n\n",
    ]
    source = Source([b"".join(events)[:23], b"".join(events)[23:]])
    checker = StaticChecker()
    hooks = Hooks()

    result = await collect(source, checker, hooks, StreamBufferingPolicy(chunk_size=2, context_size=1))

    assert result == b"".join(events)
    assert [call.text for call in checker.calls] == ["one two ", "two three"]
    assert hooks.finished is True
    assert source.closed is True


@pytest.mark.asyncio
async def test_zero_context_does_not_retain_the_previous_window():
    events = [stream_event({"text": text}) for text in ("one ", "two ", "three ", "four")]
    checker = StaticChecker()

    result = await collect(
        Source([b"".join(events)]),
        checker,
        Hooks(),
        StreamBufferingPolicy(chunk_size=2, context_size=0),
    )

    assert result == b"".join(events)
    assert [call.text for call in checker.calls] == ["one two ", "three four"]


class KeepaliveClassifier(Classifier):
    """Recognize data-less transport events without inventing text."""

    def classify_event(self, event):
        if event.data is None:
            return GuardedStreamEvent("metadata", StreamEventRole.OPAQUE_METADATA)
        return super().classify_event(event)


@pytest.mark.asyncio
async def test_keepalive_prefix_is_released_before_reading_the_next_event():
    """A live idle stream must make progress without waiting for text or EOF."""
    checker = StaticChecker()
    closed = []

    async def source():
        try:
            yield b": keepalive\n\n"
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    stream = guard_provider_stream(
        source(),
        inspection=StreamInspection(
            resolved_stream_checker(checker, StreamBufferingPolicy(2, 0)),
            InspectionContext((InspectionMessage("user", "question"),)),
        ),
        adapter=ClassifiedStreamAdapter(KeepaliveClassifier(), Hooks()),
        render_outcome=render_outcome,
    )
    try:
        assert await asyncio.wait_for(anext(stream), 1) == b": keepalive\n\n"
        assert checker.calls == []
    finally:
        await stream.aclose()
    assert closed == [True]


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [b"", stream_event({"text": "pending"}), b"data: [END]\n\n"])
async def test_keepalives_preserve_pending_payload_order_and_bounds(prefix):
    """Only a transport-only prefix can bypass the pending payload window."""
    keepalives = b": alive\n\n" * 30
    source = Source([prefix + keepalives])
    checker = StaticChecker()
    result = b"".join(
        [
            part
            async for part in guard_provider_stream(
                source,
                inspection=StreamInspection(
                    resolved_stream_checker(checker, StreamBufferingPolicy(2, 0)),
                    InspectionContext((InspectionMessage("user", "question"),)),
                ),
                adapter=ClassifiedStreamAdapter(KeepaliveClassifier(), Hooks()),
                render_outcome=render_outcome,
                max_event_bytes=128,
                max_pending_bytes=128,
            )
        ]
    )
    if prefix:
        assert b"unsupported_stream" in result
        assert b": alive" not in result
        assert b"pending" not in result
    else:
        assert result == keepalives
    assert checker.calls == []
    assert source.closed is True


@pytest.mark.asyncio
async def test_stream_block_suppresses_the_complete_pending_window():
    first = stream_event({"text": "unsafe "})
    second = stream_event({"text": "content"})
    checker = StaticChecker([ContentBlocked("blocked", "rule")])

    result = await collect(
        Source([first + second + b"data: [END]\n\n"]),
        checker,
        Hooks(),
        StreamBufferingPolicy(2, 0),
    )

    assert first not in result
    assert second not in result
    assert b'"code": "blocked"' in result
    assert result.endswith(b"data: [END]\n\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [ContentCheckFailed("failed"), RuntimeError("checker failed")])
async def test_stream_check_failure_is_distinct_from_provider_drift(decision):
    result = await collect(Source([stream_event({"text": "answer"})]), StaticChecker([decision]), Hooks())

    assert b'"code": "check_failed"' in result
    assert b"unsupported_stream" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", [ContentAllowed(replacement="changed"), UnsupportedContentModification("changed")])
async def test_stream_replacement_is_rejected_without_releasing_pending_text(decision):
    event = stream_event({"text": "answer"})

    result = await collect(Source([event]), StaticChecker([decision]), Hooks())

    assert event not in result
    assert b'"code": "modification_unsupported"' in result


@pytest.mark.asyncio
async def test_provider_error_events_are_preserved_without_being_checked_as_text():
    error = stream_event({"error": {"message": "upstream failed"}})
    terminal = b"data: [END]\n\n"
    checker = StaticChecker()

    result = await collect(Source([error + terminal]), checker, Hooks(), StreamBufferingPolicy(2, 0))

    assert result == error + terminal
    assert checker.calls == []


@pytest.mark.asyncio
async def test_snapshot_must_equal_the_guarded_delta_history():
    source = Source([stream_event({"text": "answer"}) + stream_event({"snapshot": "different"})])

    result = await collect(source, StaticChecker(), Hooks())

    assert b'"code": "unsupported_stream"' in result


@pytest.mark.asyncio
async def test_unsupported_event_and_pending_limit_fail_closed():
    unsupported = await collect(Source([b"data: not-json\n\n"]), StaticChecker(), Hooks())
    oversized = await collect(
        Source([stream_event({"meta": "long"})]),
        StaticChecker(),
        Hooks(),
        max_pending_bytes=5,
    )

    assert b'"code": "unsupported_stream"' in unsupported
    assert b'"code": "unsupported_stream"' in oversized


@pytest.mark.asyncio
async def test_manual_adapter_contract_mismatch_fails_closed():
    class MismatchedClassifier(Classifier):
        def classify_event(self, _event):
            return GuardedStreamEvent("text", StreamEventRole.OPAQUE_METADATA)

    hooks = Hooks()
    result = b"".join(
        [
            chunk
            async for chunk in guard_provider_stream(
                Source([stream_event({"text": "answer"})]),
                inspection=StreamInspection(
                    resolved_stream_checker(StaticChecker(), StreamBufferingPolicy(1, 0)),
                    InspectionContext((InspectionMessage("user", "question"),)),
                ),
                adapter=ClassifiedStreamAdapter(MismatchedClassifier(), hooks),
                render_outcome=render_outcome,
            )
        ]
    )

    assert b'"code": "unsupported_stream"' in result
    assert hooks.finished is False


@pytest.mark.asyncio
async def test_uninspected_stream_is_relayed_by_chunk_without_parsing():
    chunks = [b"not sse", b" and still opaque"]
    source = Source(chunks)

    result = await collect(source, StaticChecker(), Hooks(), policy=None)

    assert result == b"".join(chunks)
    assert source.closed is True


@pytest.mark.asyncio
async def test_cancelling_downstream_iteration_closes_the_upstream_source():
    source = Source([b"first", b"second"])
    stream = guard_provider_stream(
        source,
        inspection=StreamInspection(
            resolved_stream_checker(StaticChecker(), None), InspectionContext((InspectionMessage("user", "question"),))
        ),
        adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
        render_outcome=render_outcome,
    )

    assert await anext(stream) == b"first"
    await stream.aclose()

    assert source.closed is True


@pytest.mark.asyncio
async def test_upstream_failure_is_distinct_from_processing_failure():
    source = Source([], RuntimeError("upstream disconnected"))

    result = await collect(source, StaticChecker(), Hooks())

    assert b'"code": "upstream_failed"' in result
    assert source.closed is True


def test_stream_policy_must_buffer_before_release():
    with pytest.raises(UnsupportedStreamInspection, match="requires a buffering policy"):
        validate_streaming_policy(None)

    with pytest.raises(UnsupportedStreamInspection, match="cannot release"):
        validate_streaming_policy(StreamBufferingPolicy(1, 0, True))


@pytest.mark.asyncio
async def test_truncation_withholds_pending_bytes_and_error_starts_on_complete_boundary():
    approved = stream_event({"text": "approved"})
    incomplete = stream_event({"text": "hidden"})[:-2]
    source = Source([approved, incomplete])
    hooks = Hooks()

    result = await collect(source, StaticChecker(), hooks)

    assert result.startswith(approved + b"data: ")
    assert b"hidden" not in result
    assert b'"code": "unsupported_stream"' in result
    assert hooks.finished is False
    assert source.closed is True


@pytest.mark.asyncio
async def test_end_validation_failure_withholds_pending_window():
    class RejectingHooks(Hooks):
        def validate_end_of_stream(self):
            raise UnsupportedProviderStream("truncated provider lifecycle")

    checker = StaticChecker()
    source = Source([stream_event({"text": "hidden"})])

    result = await collect(source, checker, RejectingHooks(), policy=StreamBufferingPolicy(2, 0))

    assert b"hidden" not in result
    assert b'"code": "unsupported_stream"' in result
    assert checker.calls == []
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("limits", [{"max_event_bytes": 0}, {"max_pending_bytes": -1}])
async def test_rejected_arguments_raise_and_close_source(limits):
    source = Source([stream_event({"text": "answer"})])
    stream = guard_provider_stream(
        source,
        inspection=StreamInspection(
            resolved_stream_checker(StaticChecker(), StreamBufferingPolicy(1, 0)),
            InspectionContext((InspectionMessage("user", "question"),)),
        ),
        adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
        render_outcome=render_outcome,
        **limits,
    )

    with pytest.raises(ValueError):
        await anext(stream)

    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("split", [0, 1, 2, 3])
async def test_line_leading_bom_mid_stream_fails_closed_without_release(split):
    """An ambiguous line is never forwarded, even when its BOM bytes are fragmented."""
    approved = stream_event({"text": "approved"})
    ambiguous = b"\xef\xbb\xbf" + stream_event({"text": "EVIL"})
    source = Source([approved, ambiguous[:split], ambiguous[split:]])

    result = await collect(source, StaticChecker(), Hooks())

    assert result.startswith(approved)
    assert b"EVIL" not in result
    assert b'"code": "unsupported_stream"' in result
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "text"),
    [
        ([stream_event({"text": "a\ud800b"})], "a\ud800b"),
        ([b'data: {"text":"a\xed\xa0\x80b"}\n\n'], "a\ud800b"),
        ([stream_event({"text": "\ud83d"}), stream_event({"text": "\ude00"})], "\ud83d\ude00"),
    ],
    ids=["escape", "bytes", "split-pair"],
)
async def test_lone_surrogate_text_is_checked_and_relayed_unchanged(events, text):
    """Lone surrogates reach clients as sent, so the proxy checks and relays them too."""
    checker = StaticChecker()
    result = await collect(Source(events), checker, Hooks(), policy=StreamBufferingPolicy(len(events), 0))

    assert result == b"".join(events)
    assert [call.text for call in checker.calls] == [text]


@pytest.mark.asyncio
async def test_checker_that_cannot_encode_lone_surrogates_fails_closed():
    event = stream_event({"text": "a\ud800b"})
    checker = StaticChecker([UnicodeEncodeError("utf-8", "a\ud800b", 1, 2, "surrogates not allowed")])

    result = await collect(Source([event]), checker, Hooks())

    assert b'"code": "check_failed"' in result
    assert b"ud800" not in result


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["stall", "raise"])
@pytest.mark.parametrize("decision", [ContentAllowed(), ContentBlocked("blocked")])
async def test_cleanup_is_bounded_without_replacing_the_stream_outcome(monkeypatch, caplog, failure, decision):
    monkeypatch.setattr(_stream_cleanup, "_STREAM_CLOSE_TIMEOUT_SECONDS", 0.01)

    class FailingClose(Source):
        async def aclose(self):
            if failure == "stall":
                await anyio.sleep_forever()
            raise RuntimeError("private upstream detail")

    event = stream_event({"text": "answer"})
    with anyio.fail_after(1):
        result = await collect(FailingClose([event]), StaticChecker([decision]), Hooks())

    assert result == event if isinstance(decision, ContentAllowed) else b'"code": "blocked"' in result
    assert "Stream cleanup" in caplog.text
    assert "private upstream detail" not in caplog.text


@pytest.mark.asyncio
async def test_explicit_resource_owner_closes_after_iterator_cleanup_fails():
    closed = []

    class FailingClose(Source):
        async def aclose(self):
            raise RuntimeError("iterator cleanup failed")

    async def close_owner():
        await anyio.sleep(0)
        closed.append(True)

    await collect(FailingClose([]), StaticChecker(), Hooks(), close=close_owner)
    assert closed == [True]


@pytest.mark.asyncio
async def test_iterator_close_cancellation_does_not_skip_the_resource_owner():
    closed = []

    class CancelledClose(Source):
        async def aclose(self):
            raise asyncio.CancelledError

    async def close_owner():
        await anyio.sleep(0)
        closed.append(True)

    with pytest.raises(asyncio.CancelledError):
        await collect(CancelledClose([]), StaticChecker(), Hooks(), close=close_owner)
    assert closed == [True]


class SecretRejectingHooks(Hooks):
    def observe_event(self, event, classified):
        raise UnsupportedProviderStream("Duplicate JSON member 'secret' is not supported.")


class FailingEndHooks(Hooks):
    def validate_end_of_stream(self):
        raise RuntimeError("secret")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "checker", "hooks", "expected"),
    [
        (
            lambda: Source([stream_event({"text": "hi"})]),
            lambda: StaticChecker(),
            SecretRejectingHooks,
            "OperationProjectionFailed at output stage (UnsupportedGuardedPayload)",
        ),
        (
            lambda: Source([stream_event({"text": "hi"})]),
            lambda: StaticChecker([RuntimeError("secret")]),
            Hooks,
            "OperationCheckFailed at output stage (RuntimeError)",
        ),
        (
            lambda: Source([stream_event({"text": "hi"})], failure=ConnectionError("secret")),
            lambda: StaticChecker(),
            Hooks,
            "StreamUpstreamFailed at stream stage (ConnectionError)",
        ),
        (
            lambda: Source([stream_event({"text": "hi"})]),
            lambda: StaticChecker(),
            FailingEndHooks,
            "StreamProcessingFailed at stream stage (RuntimeError)",
        ),
    ],
    ids=["projection", "check", "upstream", "processing"],
)
async def test_stream_failures_are_logged_by_type_only(caplog, source, checker, hooks, expected):
    """Failure messages and tracebacks can carry private text, so only types reach the log."""
    caplog.set_level("DEBUG", logger="nemoguardrails.server.experimental._guarded_stream")

    await collect(source(), checker(), hooks(), policy=StreamBufferingPolicy(2, 0))

    records = [record for record in caplog.records if record.name.endswith("_guarded_stream")]
    assert [record.getMessage() for record in records] == [f"Guarded stream stopped: {expected}"]
    assert records[0].exc_info is None
    assert "secret" not in caplog.text


@pytest.mark.asyncio
async def test_blocked_stream_is_not_logged_as_a_failure(caplog):
    caplog.set_level("DEBUG", logger="nemoguardrails.server.experimental._guarded_stream")

    await collect(Source([stream_event({"text": "secret"})]), StaticChecker([ContentBlocked("blocked")]), Hooks())

    assert not [record for record in caplog.records if record.name.endswith("_guarded_stream")]


@pytest.mark.asyncio
async def test_non_byte_provider_chunks_are_upstream_failures():
    result = await collect(Source(["data: text\n\n"]), StaticChecker(), Hooks())

    assert b'"code": "upstream_failed"' in result


@pytest.mark.asyncio
async def test_snapshot_after_unverifiable_history_fails_closed():
    """Once delta history exceeds the limit, a later snapshot cannot be verified and is rejected."""
    deltas = [stream_event({"text": "x" * 10}) for _ in range(5)]
    checker = StaticChecker()

    result = await collect(Source([*deltas, stream_event({"snapshot": "x"})]), checker, Hooks(), max_event_bytes=40)

    assert result.startswith(b"".join(deltas))
    assert b'"code": "unsupported_stream"' in result
    assert b'"snapshot"' not in result
