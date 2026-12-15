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
from dataclasses import replace

import anyio
import pytest
from starlette.requests import ClientDisconnect

from nemoguardrails.server.experimental import _stream_cleanup
from nemoguardrails.server.experimental._buffered_kernel import OperationProjectionFailed
from nemoguardrails.server.experimental._content_checker import ContentAllowed, StreamBufferingPolicy
from nemoguardrails.server.experimental._guarded_stream import (
    StreamInspectionUnsupported,
    StreamProcessingFailed,
    StreamUpstreamFailed,
)
from nemoguardrails.server.experimental._http_kernel import (
    BufferedHttpRequest,
    BufferedHttpResponse,
    HttpDispatchFailed,
)
from nemoguardrails.server.experimental._streaming_http import (
    StreamingHttpResponse,
    _ClosingStreamingResponse,
    execute_streaming_http,
)
from nemoguardrails.server.experimental.provider.inspection import InspectionMessage, InspectionView
from nemoguardrails.server.experimental.provider.sse import ServerSentEvent, iter_sse_events
from nemoguardrails.server.experimental.provider.stream import (
    ClassifiedStreamAdapter,
    GuardedStreamEvent,
    StreamCapabilityProfile,
    StreamEventRole,
    StreamProjectionContract,
    StreamShapeCoverage,
)
from nemoguardrails.server.experimental.providers.openai.chat_completions.stream_classifier import STREAM_CLASSIFIER
from nemoguardrails.server.experimental.providers.openai.chat_completions.stream_hooks import ChatCompletionsStreamHooks
from nemoguardrails.server.experimental.providers.openai.errors import render_openai_error
from tests.server.experimental.checkers import resolved_stream_checker

CONTRACT = StreamProjectionContract(
    projection_id="test.stream",
    profile=StreamCapabilityProfile.SINGLE_TEXT_DELTA_V1,
    shapes=StreamShapeCoverage(
        guarded_shapes=frozenset({"text"}),
        opaque_shapes=frozenset({"end"}),
    ),
)


class Checker:
    def __init__(self):
        self.calls = []

    async def inspect(self, check):
        self.calls.append(check)
        return ContentAllowed()


class Classifier:
    contract = CONTRACT

    def classify_event(self, event: ServerSentEvent):
        if event.data == b"[END]":
            return GuardedStreamEvent("end", StreamEventRole.OPAQUE_METADATA)
        payload = json.loads(event.data or b"")
        return GuardedStreamEvent("text", StreamEventRole.GUARDED_TEXT, payload["text"])


class Hooks:
    def observe_event(self, event, classified):
        pass

    def validate_end_of_stream(self):
        pass

    def encode_error(self, body):
        return (b"data: " + body + b"\n\n", b"data: [END]\n\n")


class Source:
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.closed = False
        self.read_calls = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        self.read_calls += 1
        try:
            return next(self.chunks)
        except StopIteration:
            raise StopAsyncIteration

    async def aclose(self):
        await anyio.sleep(0)
        self.closed = True


class StalledClose(Source):
    def __init__(self):
        super().__init__([])
        self.close_started = anyio.Event()
        self.close_cancelled = False

    async def aclose(self):
        self.close_started.set()
        try:
            await anyio.sleep_forever()
        finally:
            self.close_cancelled = True


REQUEST = BufferedHttpRequest("POST", "/v1/generate", b"/v1/generate", b"", (), b"request")


def render_outcome(outcome):
    if isinstance(outcome, OperationProjectionFailed):
        code = "projection_failed"
    elif isinstance(outcome, StreamUpstreamFailed):
        code = "upstream_failed"
    elif isinstance(outcome, StreamProcessingFailed):
        code = "processing_failed"
    elif isinstance(outcome, StreamInspectionUnsupported):
        code = "inspection_unsupported"
    else:
        code = "stream_failure"
    return BufferedHttpResponse(502, ((b"content-type", b"text/plain"),), code.encode())


async def response_body(response):
    body = getattr(response, "body", None)
    if isinstance(body, bytes):
        return body
    return b"".join([chunk async for chunk in response.body_iterator])


async def execute(dispatch, *, policy=StreamBufferingPolicy(1, 0), checker=None, **limits):
    return await execute_streaming_http(
        REQUEST,
        dispatch=dispatch,
        checker=resolved_stream_checker(checker or Checker(), policy),
        context=InspectionView((InspectionMessage("user", "question"),), ()),
        adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
        render_outcome=render_outcome,
        max_event_bytes=limits.get("max_event_bytes", 1024),
        max_pending_bytes=limits.get("max_pending_bytes", 1024),
    )


@pytest.mark.asyncio
async def test_inspected_stream_preserves_events_and_removes_stale_content_length():
    stream = b'data: {"text":"answer"}\n\ndata: [END]\n\n'
    source = Source([stream[:7], stream[7:]])
    checker = Checker()

    async def dispatch(_request):
        return StreamingHttpResponse(
            200,
            (
                (b"content-type", b"text/event-stream"),
                (b"content-length", str(len(stream)).encode()),
                (b"x-provider-id", b"stream-id"),
            ),
            source,
        )

    response = await execute(dispatch, checker=checker)

    assert await response_body(response) == stream
    assert (b"x-provider-id", b"stream-id") in response.raw_headers
    assert all(name.lower() != b"content-length" for name, _ in response.raw_headers)
    assert checker.calls[0].text == "answer"
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", [b"", b"identity", b" Identity , "])
async def test_inspected_stream_accepts_identity_or_empty_content_encoding(encoding):
    """Empty Content-Encoding elements carry no coding, as in buffered bodies."""
    stream = b'data: {"text":"answer"}\n\ndata: [END]\n\n'
    checker = Checker()

    async def dispatch(_request):
        return StreamingHttpResponse(
            200,
            ((b"content-type", b"text/event-stream"), (b"content-encoding", encoding)),
            Source([stream]),
        )

    response = await execute(dispatch, checker=checker)

    assert response.status_code == 200
    assert await response_body(response) == stream
    assert checker.calls[0].text == "answer"


@pytest.mark.asyncio
async def test_uninspected_stream_preserves_opaque_bytes_and_original_length():
    stream = b"opaque provider bytes"
    source = Source([stream])

    async def dispatch(_request):
        return StreamingHttpResponse(
            200,
            ((b"content-type", b"text/event-stream"), (b"content-length", str(len(stream)).encode())),
            source,
        )

    response = await execute(dispatch, policy=None)

    assert await response_body(response) == stream
    assert (b"content-length", str(len(stream)).encode()) in response.raw_headers
    assert source.closed is True


@pytest.mark.asyncio
async def test_provider_http_error_is_bounded_and_preserved_without_event_inspection():
    async def dispatch(_request):
        return BufferedHttpResponse(429, ((b"content-type", b"application/json"),), b'{"error":"busy"}')

    response = await execute(dispatch)

    assert response.status_code == 429
    assert await response_body(response) == b'{"error":"busy"}'

    oversized = await execute(dispatch, max_pending_bytes=4)
    assert oversized.status_code == 502
    assert await response_body(oversized) == b"upstream_failed"


@pytest.mark.asyncio
async def test_buffered_success_cannot_bypass_stream_inspection():
    async def dispatch(_request):
        return BufferedHttpResponse(200, ((b"content-type", b"text/plain"),), b"unchecked success")

    response = await execute(dispatch)

    assert response.status_code == 502
    assert await response_body(response) == b"projection_failed"


@pytest.mark.asyncio
async def test_dispatch_failure_is_rendered_before_streaming_starts():
    async def dispatch(_request):
        raise HttpDispatchFailed("private upstream detail")

    response = await execute(dispatch)

    assert response.status_code == 502
    assert await response_body(response) == b"upstream_failed"


@pytest.mark.asyncio
async def test_unexpected_dispatch_errors_are_not_reported_as_upstream_failures():
    """As in the buffered path, a dispatcher bug propagates instead of looking like an outage."""

    async def dispatch(_request):
        raise TypeError("dispatcher bug")

    with pytest.raises(TypeError, match="dispatcher bug"):
        await execute(dispatch)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        ((b"content-type", b"application/json"),),
        ((b"content-type", b"text/event-stream"), (b"content-encoding", b"gzip")),
        ((b"content-type", b"text/event-stream"), (b"content-encoding", b"gzip"), (b"content-encoding", b"identity")),
        ((b"content-type", b"text/event-stream"), (b"content-type", b"text/event-stream")),
    ],
)
async def test_unsupported_inspected_success_closes_source_before_headers(headers):
    source = Source([b"hidden provider content"])

    async def dispatch(_request):
        return StreamingHttpResponse(200, headers, source)

    response = await execute(dispatch)

    assert response.status_code == 502
    assert await response_body(response) == b"projection_failed"
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [False, True])
async def test_rejection_cleanup_finishes_under_cancellation(encoded):
    """Cancellation during pre-response rejection cannot abandon an open body."""
    started = anyio.Event()
    release = anyio.Event()

    class DelayedClose(Source):
        async def aclose(self):
            started.set()
            await release.wait()
            self.closed = True

    source = DelayedClose([b"unread provider bytes"])
    headers = (
        ((b"content-type", b"text/event-stream"), (b"content-encoding", b"gzip"))
        if encoded
        else ((b"content-type", b"text/plain"),)
    )

    async def dispatch(_request):
        return StreamingHttpResponse(200, headers, source)

    scope = anyio.CancelScope()

    async def request():
        with scope:
            await execute(dispatch)

    with anyio.fail_after(2):
        async with anyio.create_task_group() as group:
            group.start_soon(request)
            await started.wait()
            scope.cancel()
            await anyio.sleep(0)
            release.set()

    assert source.closed is True
    assert source.read_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("cancel_request", [False, True])
async def test_stalled_rejection_cleanup_preserves_rejection(monkeypatch, caplog, encoded, cancel_request):
    monkeypatch.setattr(_stream_cleanup, "_STREAM_CLOSE_TIMEOUT_SECONDS", 0.01)
    source = StalledClose()
    headers = (
        ((b"content-type", b"text/event-stream"), (b"content-encoding", b"gzip"))
        if encoded
        else ((b"content-type", b"text/plain"),)
    )

    async def dispatch(_request):
        return StreamingHttpResponse(200, headers, source)

    scope = anyio.CancelScope()

    async def request():
        with scope:
            return await execute(dispatch)

    task = asyncio.create_task(request())
    await source.close_started.wait()
    if cancel_request:
        scope.cancel()
    response = await asyncio.wait_for(task, timeout=1)

    assert response.status_code == 502
    assert await response_body(response) == b"projection_failed"
    assert source.close_cancelled is True
    assert source.closed is False
    assert source.read_calls == 0
    assert "Stream cleanup timed out; resources may remain open." in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled_body", [False, True])
async def test_stalled_response_cleanup_preserves_send_failure(monkeypatch, caplog, stalled_body):
    monkeypatch.setattr(_stream_cleanup, "_STREAM_CLOSE_TIMEOUT_SECONDS", 0.01)
    body = StalledClose() if stalled_body else Source([])
    source = Source([]) if stalled_body else StalledClose()
    response = _ClosingStreamingResponse(body, source, status_code=200)

    async def receive():
        await anyio.sleep_forever()

    async def send(_message):
        raise OSError("downstream disconnected")

    with pytest.raises(ClientDisconnect) as failure:
        await asyncio.wait_for(response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send), timeout=1)

    assert isinstance(failure.value.__context__, OSError)
    assert str(failure.value.__context__) == "downstream disconnected"
    stalled, healthy = (body, source) if stalled_body else (source, body)
    assert stalled.close_cancelled is True
    assert healthy.closed is True
    assert "Stream cleanup timed out; resources may remain open." in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("same_source", [False, True])
@pytest.mark.parametrize("close_mode", ["complete", "hang", "raise"])
@pytest.mark.parametrize("with_callback", [False, True])
async def test_response_finalizer_closes_each_owner_once(monkeypatch, same_source, close_mode, with_callback):
    if close_mode == "hang":
        monkeypatch.setattr(_stream_cleanup, "_STREAM_CLOSE_TIMEOUT_SECONDS", 0.1)
    attempts = []

    class ClosingSource(Source):
        def __init__(self, name):
            super().__init__([])
            self.name = name

        async def aclose(self):
            attempts.append(self.name)
            if close_mode == "hang":
                await anyio.sleep_forever()
            if close_mode == "raise":
                raise RuntimeError("cleanup failed")
            await super().aclose()

    async def close_resource():
        await anyio.sleep(0)
        attempts.append("resource")

    body = ClosingSource("body")
    source = body if same_source else ClosingSource("source")
    response = _ClosingStreamingResponse(body, source, status_code=200, close=close_resource if with_callback else None)

    async def receive():
        await anyio.sleep_forever()

    async def send(_message):
        raise OSError("downstream disconnected")

    with anyio.fail_after(1):
        with pytest.raises(ClientDisconnect):
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

    expected = ["body"] if same_source else ["body", "source"]
    if with_callback:
        expected.append("resource")
    assert attempts == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stalled_body", [False, True])
async def test_stalled_response_cleanup_preserves_task_cancellation(monkeypatch, caplog, stalled_body):
    monkeypatch.setattr(_stream_cleanup, "_STREAM_CLOSE_TIMEOUT_SECONDS", 0.01)
    body = StalledClose() if stalled_body else Source([])
    source = Source([]) if stalled_body else StalledClose()
    response = _ClosingStreamingResponse(body, source, status_code=200)
    started = anyio.Event()

    async def receive():
        await anyio.sleep_forever()

    async def send(_message):
        started.set()
        await anyio.sleep_forever()

    task = asyncio.create_task(response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    stalled, healthy = (body, source) if stalled_body else (source, body)
    assert stalled.close_cancelled is True
    assert healthy.closed is True
    assert "Stream cleanup timed out; resources may remain open." in caplog.text


@pytest.mark.asyncio
async def test_unsafe_stream_policy_is_rejected_before_dispatch():
    calls = []

    async def dispatch(_request):
        calls.append(True)
        raise AssertionError("unsafe policy must stop before dispatch")

    response = await execute(dispatch, policy=StreamBufferingPolicy(1, 0, True))

    assert response.status_code == 502
    assert await response_body(response) == b"inspection_unsupported"
    assert calls == []


@pytest.mark.asyncio
async def test_buffered_provider_error_uses_shared_response_framing():
    body = b'{"error":"busy"}'

    async def dispatch(_request):
        return BufferedHttpResponse(
            429,
            (
                (b"content-type", b"application/json"),
                (b"content-length", b"999"),
                (b"connection", b"x-private"),
                (b"x-private", b"hidden"),
                (b"transfer-encoding", b"chunked"),
                (b"set-cookie", b"a=1"),
                (b"set-cookie", b"b=2"),
            ),
            body,
        )

    response = await execute(dispatch)

    assert await response_body(response) == body
    assert response.headers["content-length"] == str(len(body))
    assert response.headers.getlist("set-cookie") == ["a=1", "b=2"]
    assert all(name not in response.headers for name in ("connection", "transfer-encoding", "x-private"))


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, StreamBufferingPolicy(1, 0)])
async def test_stream_filters_connection_headers_and_preserves_provider_headers(policy):
    stream = b'data: {"text":"answer"}\n\ndata: [END]\n\n'
    source = Source([stream])

    async def dispatch(_request):
        return StreamingHttpResponse(
            200,
            (
                (b"content-type", b"text/event-stream"),
                (b"connection", b"X-Private"),
                (b"x-private", b"hidden"),
                (b"transfer-encoding", b"chunked"),
                (b"x-provider-id", b"stream-id"),
                (b"set-cookie", b"a=1"),
                (b"set-cookie", b"b=2"),
            ),
            source,
        )

    response = await execute(dispatch, policy=policy)

    assert await response_body(response) == stream
    assert response.headers["x-provider-id"] == "stream-id"
    assert response.headers.getlist("set-cookie") == ["a=1", "b=2"]
    assert all(name not in response.headers for name in ("connection", "transfer-encoding", "x-private"))
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [204, 205])
async def test_bodyless_success_cannot_be_used_as_a_provider_stream(status):
    source = Source([b"hidden"])

    async def dispatch(_request):
        return StreamingHttpResponse(status, ((b"content-type", b"text/event-stream"),), source)

    response = await execute(dispatch)

    assert response.status_code == 502
    assert await response_body(response) == b"projection_failed"
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("lengths", [(b"-1",), (b"3", b"3"), (b"3,3",)])
async def test_invalid_stream_framing_closes_source_before_headers(lengths):
    source = Source([b"hidden"])

    async def dispatch(_request):
        return StreamingHttpResponse(
            200,
            ((b"content-type", b"text/event-stream"),) + tuple((b"content-length", value) for value in lengths),
            source,
        )

    response = await execute(dispatch, policy=None)

    assert response.status_code == 502
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [b"2", b"4"])
async def test_uninspected_stream_length_mismatch_aborts_and_closes_source(length):
    source = Source([b"abc"])

    async def dispatch(_request):
        return StreamingHttpResponse(
            200, ((b"content-type", b"text/event-stream"), (b"content-length", length)), source
        )

    response = await execute(dispatch, policy=None)

    with pytest.raises(ValueError, match="declared Content-Length"):
        await response_body(response)
    assert source.closed is True


@pytest.mark.asyncio
async def test_assistant_input_message_is_rejected_before_dispatch():
    async def dispatch(_request):
        raise AssertionError("dispatch must not run")

    with pytest.raises(ValueError, match="user text context"):
        await execute_streaming_http(
            REQUEST,
            dispatch=dispatch,
            checker=resolved_stream_checker(Checker(), StreamBufferingPolicy(1, 0)),
            context=InspectionView((InspectionMessage("assistant", "question"),), ()),
            adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
            render_outcome=render_outcome,
            max_event_bytes=1024,
            max_pending_bytes=1024,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, StreamBufferingPolicy(1, 0)])
@pytest.mark.parametrize("spec_version", ["2.0", "2.4"])
@pytest.mark.parametrize("failure_type", ["http.response.start", "http.response.body"])
async def test_http_send_failure_closes_source(policy, spec_version, failure_type):
    source = Source([b'data: {"text":"answer"}\n\n'])

    async def dispatch(_request):
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), source)

    response = await execute(dispatch, policy=policy)

    async def receive():
        await asyncio.Event().wait()

    async def send(message):
        if message["type"] == failure_type:
            raise OSError("downstream disconnected")

    with pytest.raises(Exception):
        await response({"type": "http", "asgi": {"spec_version": spec_version}}, receive, send)

    assert source.closed is True
    if failure_type == "http.response.start":
        assert source.read_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, StreamBufferingPolicy(1, 0)])
async def test_http_disconnect_before_first_iteration_closes_source(policy):
    source = Source([b"unused"])
    started = asyncio.Event()

    async def dispatch(_request):
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), source)

    response = await execute(dispatch, policy=policy)

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(_message):
        started.set()
        await asyncio.Event().wait()

    await response({"type": "http", "asgi": {"spec_version": "2.0"}}, receive, send)

    assert source.closed is True
    assert source.read_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, StreamBufferingPolicy(1, 0)])
async def test_http_task_cancellation_before_first_iteration_closes_source(policy):
    source = Source([b"unused"])
    started = asyncio.Event()

    async def dispatch(_request):
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), source)

    response = await execute(dispatch, policy=policy)

    async def receive():
        await asyncio.Event().wait()

    async def send(_message):
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert source.closed is True
    assert source.read_calls == 0


def openai_block(text, ending=b"\n\n"):
    payload = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": text}}]}
    return b"data: " + json.dumps(payload).encode() + ending


async def openai_response(source, checker, policy=StreamBufferingPolicy(2, 0)):
    async def dispatch(_request):
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), source)

    return await execute_streaming_http(
        REQUEST,
        dispatch=dispatch,
        checker=resolved_stream_checker(checker, policy),
        context=InspectionView((InspectionMessage("user", "question"),), ()),
        adapter=ClassifiedStreamAdapter(STREAM_CLASSIFIER, ChatCompletionsStreamHooks()),
        render_outcome=render_openai_error,
        max_event_bytes=1024,
        max_pending_bytes=4096,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [b"\n\r\n", b"\r\n\n", b"\r\r"])
@pytest.mark.parametrize("fragmented", [False, True])
async def test_openai_classifier_receives_correct_blocks_and_preserves_bom_and_metadata(ending, fragmented):
    raw = (
        b"\xef\xbb\xbf"
        + openai_block("one ", ending)
        + b": comment\n\n\n"
        + openai_block("two", ending)
        + b"data: [DONE]\n\n"
    )
    chunks = [bytes([byte]) for byte in raw] if fragmented else [raw]
    source = Source(chunks)
    checker = Checker()

    response = await openai_response(source, checker)

    assert await response_body(response) == raw
    assert [call.text for call in checker.calls] == ["one two"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", [openai_block("hidden")[:-2], b"event: unknown", b" "])
async def test_openai_truncation_hides_pending_text_and_emits_complete_native_error(tail):
    source = Source([openai_block("pending"), tail])
    checker = Checker()

    response = await openai_response(source, checker)
    result = await response_body(response)

    assert b"pending" not in result
    assert b"hidden" not in result
    assert result.startswith(b'data: {"error":')
    assert result.endswith(b"\n\ndata: [DONE]\n\n")
    assert checker.calls == []


@pytest.mark.asyncio
async def test_openai_comment_tail_is_dropped_after_approved_complete_block():
    block = openai_block("answer", b"\n\r\n") + b"data: [DONE]\n\n"
    source = Source([block, b": unfinished comment"])
    checker = Checker()

    response = await openai_response(source, checker)

    assert await response_body(response) == block
    assert [call.text for call in checker.calls] == ["answer"]


@pytest.mark.asyncio
async def test_openai_error_encoding_is_complete_sse_blocks():
    chunks = ChatCompletionsStreamHooks().encode_error(b'{"error":{"message":"blocked"}}')

    async def source():
        for chunk in chunks:
            yield chunk

    events = [event async for event in iter_sse_events(source())]

    assert b"".join(event.raw for event in events) == b"".join(chunks)
    assert [event.data for event in events] == [b'{"error":{"message":"blocked"}}', b"[DONE]"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_type", [RuntimeError, TimeoutError])
async def test_source_is_closed_when_closing_the_body_fails(failure_type, caplog):
    class FailingBody:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def aclose(self):
            raise failure_type("body cleanup failed")

    source = Source([])
    response = _ClosingStreamingResponse(FailingBody(), source, status_code=200)

    async def receive():
        await asyncio.Event().wait()

    async def send(_message):
        pass

    await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

    assert source.closed is True
    assert "Stream cleanup failed" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, StreamBufferingPolicy(1, 0)])
async def test_body_dependent_headers_are_removed_only_when_the_stream_may_change(policy):
    stream = b'data: {"text":"answer"}\n\ndata: [END]\n\n'
    body_dependent = (
        (b"ETag", b'"provider"'),
        (b"content-md5", b"md5"),
        (b"digest", b"sha-256=digest"),
        (b"content-digest", b"sha-256=:digest:"),
        (b"repr-digest", b"sha-256=:digest:"),
    )

    async def dispatch(_request):
        return StreamingHttpResponse(
            200,
            ((b"content-type", b"text/event-stream"), (b"x-provider-id", b"stream-id"), *body_dependent),
            Source([stream]),
        )

    response = await execute(dispatch, policy=policy)

    assert await response_body(response) == stream
    assert (b"x-provider-id", b"stream-id") in response.raw_headers
    forwarded = [header for header in body_dependent if header in response.raw_headers]
    assert forwarded == ([] if policy is not None else list(body_dependent))


@pytest.mark.asyncio
@pytest.mark.parametrize(("policy", "expected"), [(StreamBufferingPolicy(1, 0), [b"identity"]), (None, [b"gzip, br"])])
async def test_identity_encoding_is_requested_only_for_inspected_streams(policy, expected):
    """Inspected streams need readable bytes; uninspected relays forward the client's preference."""
    dispatched = []

    async def dispatch(request):
        dispatched.append(request)
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), Source([b"data: [END]\n\n"]))

    request = replace(REQUEST, headers=((b"accept-encoding", b"gzip, br"),))
    response = await execute_streaming_http(
        request,
        dispatch=dispatch,
        checker=resolved_stream_checker(Checker(), policy),
        context=InspectionView((InspectionMessage("user", "question"),), ()),
        adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
        render_outcome=render_outcome,
        max_event_bytes=1024,
        max_pending_bytes=1024,
    )
    await response_body(response)

    assert [value for name, value in dispatched[0].headers if name.lower() == b"accept-encoding"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, StreamBufferingPolicy(1, 0)])
async def test_normal_eof_with_stalled_cleanup_sends_final_asgi_body(monkeypatch, policy):
    monkeypatch.setattr(_stream_cleanup, "_STREAM_CLOSE_TIMEOUT_SECONDS", 0.01)
    source = StalledClose()
    source.chunks = iter([b'data: {"text":"answer"}\n\n'])
    messages = []

    async def dispatch(_request):
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), source)

    async def receive():
        await anyio.sleep_forever()

    async def send(message):
        messages.append(message)

    response = await execute(dispatch, policy=policy)
    with anyio.fail_after(1):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    assert messages[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
    assert source.close_cancelled


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", [None, StreamBufferingPolicy(1, 0)])
@pytest.mark.parametrize("cancel_at", ["source_read", "checker", "startup"])
async def test_disconnect_closes_resource_independently_of_generator_finally(policy, cancel_at):
    if policy is None and cancel_at == "checker":
        return
    started = anyio.Event()
    finalizer_started = False
    finalizer_finished = False
    resource_closed = False

    async def source():
        nonlocal finalizer_started, finalizer_finished
        try:
            yield b'data: {"text":"answer"}\n\n'
            started.set()
            await anyio.sleep_forever()
        finally:
            finalizer_started = True
            await anyio.sleep(0)
            finalizer_finished = True

    async def close_resource():
        nonlocal resource_closed
        await anyio.sleep(0)
        resource_closed = True

    class WaitingChecker(Checker):
        async def inspect(self, check):
            if cancel_at == "checker":
                started.set()
                await anyio.sleep_forever()
            return await super().inspect(check)

    body = source()

    async def dispatch(_request):
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), body, close=close_resource)

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if cancel_at == "startup" and message["type"] == "http.response.start":
            started.set()
            await anyio.sleep_forever()

    response = await execute(dispatch, policy=policy, checker=WaitingChecker())
    with anyio.fail_after(1):
        await response({"type": "http", "asgi": {"spec_version": "2.3"}}, receive, send)

    assert resource_closed
    if cancel_at == "source_read":
        assert finalizer_started and not finalizer_finished
    await body.aclose()
    assert resource_closed


@pytest.mark.asyncio
async def test_bare_generator_requires_independent_resource_ownership():
    async def source():
        yield b"data: [END]\n\n"

    body = source()
    try:
        with pytest.raises(TypeError, match="independent resource close"):
            StreamingHttpResponse(200, (), body)
    finally:
        await body.aclose()


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"status_code": 404}, ValueError, "successful status code"),
        ({"body": [b"data: x\n\n"]}, TypeError, "must be an async iterator"),
        ({"headers": (("content-type", "text/event-stream"),)}, TypeError, "byte pairs"),
        ({"close": "not callable"}, TypeError, "close callback must be callable"),
    ],
)
def test_streaming_response_rejects_invalid_values(kwargs, error, message):
    values = {"status_code": 200, "headers": (), "body": Source([]), **kwargs}
    with pytest.raises(error, match=message):
        StreamingHttpResponse(**values)


@pytest.mark.asyncio
async def test_uninspected_relay_rejects_non_byte_chunks_and_closes_source():
    source = Source(["data: text\n\n"])

    async def dispatch(_request):
        return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), source)

    response = await execute(dispatch, policy=None)

    with pytest.raises(TypeError, match="must yield bytes"):
        await response_body(response)
    assert source.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("limits", [{"max_event_bytes": 0}, {"max_pending_bytes": -1}])
async def test_byte_limits_must_be_positive(limits):
    async def dispatch(_request):
        raise AssertionError("dispatch must not run")

    with pytest.raises(ValueError, match="byte limits must be positive"):
        await execute(dispatch, **limits)


@pytest.mark.asyncio
async def test_unsupported_dispatch_result_is_a_processing_failure():
    async def dispatch(_request):
        return "not a response"

    response = await execute(dispatch)

    assert response.status_code == 502
    assert await response_body(response) == b"processing_failed"


@pytest.mark.asyncio
async def test_required_output_inspection_without_buffering_never_dispatches():
    from nemoguardrails.server.experimental._content_checker import InspectionPolicy, validate_content_checker
    from nemoguardrails.server.experimental.provider.inspection import CheckKind

    class RequiresOutput:
        def inspection_policy(self):
            return InspectionPolicy(frozenset({CheckKind.OUTPUT_TEXT}))

        async def inspect(self, check):
            pytest.fail("An unsupported stream cannot reach inspection")

    async def dispatch(_request):
        pytest.fail("An unsupported stream cannot reach the provider")

    response = await execute_streaming_http(
        REQUEST,
        dispatch=dispatch,
        checker=validate_content_checker(RequiresOutput()),
        context=None,
        adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
        render_outcome=render_outcome,
        max_event_bytes=1024,
        max_pending_bytes=1024,
    )
    assert await response_body(response) == b"inspection_unsupported"
