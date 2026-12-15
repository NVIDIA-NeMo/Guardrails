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
import re
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

from nemoguardrails import RailsConfig
from nemoguardrails.server.experimental._buffered_kernel import OperationCompleted, execute_buffered_operation
from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentCheckerConfigurationUnsupported,
    ContentCheckFailed,
    ContentInspectionPolicy,
    InspectionPolicy,
    OutputContextRequirement,
    StreamBufferingPolicy,
    UnsupportedContentCheckerConfiguration,
    validate_content_checker,
)
from nemoguardrails.server.experimental._guarded_operation import BufferedGuardedOperation, UnsupportedGuardedPayload
from nemoguardrails.server.experimental._guarded_stream import guard_provider_stream
from nemoguardrails.server.experimental._http_kernel import (
    BufferedHttpResponse,
    GuardedHttpOperation,
    create_http_proxy_router,
)
from nemoguardrails.server.experimental._http_paths import GuardedOperationPath
from nemoguardrails.server.experimental.provider.inspection import (
    TEXT_CHECKS,
    CheckKind,
    InspectionCheck,
    InspectionMessage,
    InspectionView,
    RequestInspection,
)
from nemoguardrails.server.experimental.provider.stream import ClassifiedStreamAdapter
from nemoguardrails.server.experimental.provider.types import GuardedMessage
from nemoguardrails.server.experimental.rails._adapter import GuardrailsChecker
from tests.server.experimental.checkers import StaticChecker
from tests.server.experimental.test_guarded_stream import Classifier, Hooks
from tests.server.experimental.test_http_kernel import render_test_outcome
from tests.server.experimental.test_streaming_http import Source

OUTPUT = frozenset({CheckKind.OUTPUT_TEXT})
BODY = b'{ "text": "original answer", "opaque": 7 }'
CONTEXT = InspectionView((InspectionMessage("user", "original question"),), ())


class Checker:
    def __init__(self, requirement=OutputContextRequirement.NONE, decision=ContentAllowed(), checks=OUTPUT):
        self.policy = InspectionPolicy(checks, output_context=requirement)
        self.decision = decision
        self.calls = []

    def inspection_policy(self):
        return self.policy

    async def inspect(self, check):
        self.calls.append(check)
        if isinstance(self.decision, BaseException):
            raise self.decision
        return self.decision


@asynccontextmanager
async def retrieval(checker, *, context=None, response_body=BODY):
    forwarded = []
    validated = []
    outcomes = []

    def prepare(request):
        identity = request.path.rsplit("/", 1)[-1]
        if not re.fullmatch(r"[a-z0-9_]+", identity) or request.body or request.query != b"view=plain":
            raise UnsupportedGuardedPayload("Invalid retrieval request.")
        validated.append(request)
        return request

    def project_response(response):
        payload = json.loads(response.body)
        if not isinstance(payload.get("text"), str):
            raise UnsupportedGuardedPayload("Unsupported retrieved content.")
        return InspectionView.text(GuardedMessage("assistant", payload["text"]))

    operation = GuardedHttpOperation(
        GuardedOperationPath("/documents/{document_id}", frozenset({"GET"})),
        BufferedGuardedOperation(
            "documents.retrieve",
            lambda _: RequestInspection(output_context=context),
            project_response,
            capabilities=OUTPUT,
        ),
        prepare_request=prepare,
        forward_request=lambda request: request,
    )

    async def dispatch(request):
        forwarded.append(request)
        return BufferedHttpResponse(200, ((b"content-type", b"application/json"),), response_body)

    def render(outcome):
        outcomes.append(outcome)
        if isinstance(outcome, ContentCheckerConfigurationUnsupported):
            return BufferedHttpResponse(422, (), b"checking_configuration_unsupported")
        return render_test_outcome(outcome)

    app = FastAPI()
    app.include_router(
        create_http_proxy_router(operations=(operation,), checker=checker, dispatch=dispatch, render_outcome=render)
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy") as client:
        yield client, forwarded, validated, outcomes


@pytest.mark.asyncio
async def test_bodyless_get_checks_output_without_fabricating_input():
    checker = Checker()
    async with retrieval(checker) as (client, forwarded, validated, outcomes):
        response = await client.get("/documents/doc_1?view=plain", headers={"x-request-id": "example"})
    assert response.status_code == 200
    assert response.content == BODY
    assert len(forwarded) == len(validated) == 1
    request = forwarded[0]
    assert request.method == "GET"
    assert request.raw_path == b"/documents/doc_1"
    assert request.query == b"view=plain"
    assert request.body == b""
    assert (b"accept-encoding", b"identity") in request.headers
    assert (b"x-request-id", b"example") in request.headers
    assert not any(name == b"content-type" for name, _ in request.headers)
    assert [check.kind for check in checker.calls] == [CheckKind.OUTPUT_TEXT]
    assert checker.calls[0].context is None
    assert outcomes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,body",
    [
        ("/documents/invalid!?view=plain", b""),
        ("/documents/doc_1?bad=query", b""),
        ("/documents/doc_1?view=plain", b"{}"),
    ],
)
async def test_request_validation_remains_mandatory_when_checks_are_disabled(path, body):
    checker = Checker(checks=frozenset())
    async with retrieval(checker) as (client, forwarded, validated, _):
        response = await client.request("GET", path, content=body)
    assert response.status_code == 422
    assert not forwarded and not validated and not checker.calls


@pytest.mark.asyncio
async def test_input_check_cannot_silently_disappear_on_output_only_operation():
    checker = Checker(checks=frozenset(CheckKind))
    async with retrieval(checker) as (client, forwarded, validated, outcomes):
        response = await client.get("/documents/doc_1?view=plain")
    assert response.status_code == 422
    assert len(validated) == 1
    assert not forwarded and not checker.calls
    assert isinstance(outcomes[0], ContentCheckerConfigurationUnsupported)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context",
    [
        None,
        InspectionView((), ()),
        InspectionView((InspectionMessage("assistant", "answer"),), ()),
        InspectionView((InspectionMessage("user", None),), ()),
    ],
)
async def test_missing_user_context_rejects_before_dispatch(context):
    checker = Checker(OutputContextRequirement.USER_TEXT)
    async with retrieval(checker, context=context) as (client, forwarded, validated, outcomes):
        response = await client.get("/documents/doc_1?view=plain")
    assert response.status_code == 422
    assert len(validated) == 1
    assert not forwarded and not checker.calls
    assert isinstance(outcomes[0], ContentCheckerConfigurationUnsupported)


@pytest.mark.asyncio
@pytest.mark.parametrize("requirement", list(OutputContextRequirement))
async def test_output_context_does_not_become_an_input_subject(requirement):
    checker = Checker(requirement)
    async with retrieval(checker, context=CONTEXT) as (client, _, _, _):
        response = await client.get("/documents/doc_1?view=plain")
    assert response.status_code == 200
    assert [check.kind for check in checker.calls] == [CheckKind.OUTPUT_TEXT]
    assert checker.calls[0].context is CONTEXT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision,status",
    [
        (ContentBlocked("blocked"), 400),
        (ContentCheckFailed("failed"), 500),
        (RuntimeError("private backend error"), 500),
        (object(), 500),
        (ContentAllowed(replacement="rewritten"), 422),
    ],
)
async def test_output_only_operation_enforces_decisions(decision, status):
    checker = Checker(decision=decision)
    async with retrieval(checker) as (client, forwarded, _, _):
        response = await client.get("/documents/doc_1?view=plain")
    assert response.status_code == status
    assert len(forwarded) == 1
    assert len(checker.calls) == 1
    assert b"original answer" not in response.content
    assert b"rewritten" not in response.content
    assert b"private backend error" not in response.content


@pytest.mark.asyncio
async def test_unsupported_retrieved_content_is_not_released():
    checker = Checker()
    async with retrieval(checker, response_body=b'{"image":"unsupported"}') as (client, forwarded, _, _):
        response = await client.get("/documents/doc_1?view=plain")
    assert response.status_code == 422
    assert len(forwarded) == 1
    assert checker.calls == []
    assert b"image" not in response.content


@pytest.mark.asyncio
async def test_input_subject_and_output_context_can_be_different():
    input_view = InspectionView.text(GuardedMessage("user", "current request text"))
    checker = Checker(OutputContextRequirement.USER_TEXT, checks=frozenset(CheckKind))
    operation = BufferedGuardedOperation(
        "example.invoke",
        lambda _: RequestInspection(input_view, CONTEXT),
        lambda _: InspectionView.text(GuardedMessage("assistant", "answer")),
        capabilities=TEXT_CHECKS,
    )
    outcome = await execute_buffered_operation(operation, checker, object(), AsyncMock(return_value=object()))
    assert isinstance(outcome, OperationCompleted)
    assert checker.calls[0].view is input_view
    assert checker.calls[0].context is None
    assert checker.calls[1].context is CONTEXT


@pytest.mark.asyncio
async def test_input_subject_does_not_implicitly_satisfy_explicitly_missing_context():
    input_view = InspectionView.text(GuardedMessage("user", "unrelated text"))
    checker = Checker(OutputContextRequirement.USER_TEXT, checks=frozenset(CheckKind))
    dispatch = AsyncMock()
    operation = BufferedGuardedOperation(
        "example.invoke",
        lambda _: RequestInspection(input_view),
        lambda _: InspectionView((), ()),
        capabilities=TEXT_CHECKS,
    )
    outcome = await execute_buffered_operation(operation, checker, object(), dispatch)
    assert isinstance(outcome, ContentCheckerConfigurationUnsupported)
    assert checker.calls == []
    dispatch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context,allowed",
    [
        (None, False),
        (CONTEXT, True),
        (InspectionView((InspectionMessage("system", "context"), *CONTEXT.messages), ()), False),
    ],
)
async def test_legacy_callbacks_keep_their_single_user_context_requirement(context, allowed):
    checker = StaticChecker(ContentInspectionPolicy(False, True))
    async with retrieval(checker, context=context) as (client, forwarded, _, _):
        response = await client.get("/documents/doc_1?view=plain")
    assert response.status_code == (200 if allowed else 422)
    assert len(forwarded) == int(allowed)
    assert len(checker.calls) == int(allowed)
    if allowed:
        assert checker.calls[0][1].input_message.content == "original question"


@pytest.mark.asyncio
async def test_library_adapter_conservatively_requires_user_context_before_dispatch():
    rails = MagicMock(
        config=RailsConfig.from_content(config={"models": [], "rails": {"output": {"flows": ["regex check output"]}}}),
        check_async=AsyncMock(),
    )
    checker = GuardrailsChecker(rails)
    assert checker.inspection_policy().output_context == OutputContextRequirement.USER_TEXT
    async with retrieval(checker) as (client, forwarded, _, _):
        response = await client.get("/documents/doc_1?view=plain")
    assert response.status_code == 422
    assert forwarded == []
    rails.check_async.assert_not_awaited()
    view = InspectionView.text(GuardedMessage("assistant", "answer"))
    assert isinstance(await checker.inspect(InspectionCheck(view, view.subjects[0])), ContentCheckFailed)
    rails.check_async.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancellation_during_output_check_propagates():
    entered = asyncio.Event()
    closed = asyncio.Event()

    class WaitingChecker(Checker):
        async def inspect(self, check):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

    async with retrieval(WaitingChecker()) as (client, forwarded, _, _):
        task = asyncio.create_task(client.get("/documents/doc_1?view=plain"))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert closed.is_set()
            assert len(forwarded) == 1
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("context", [None, CONTEXT])
async def test_stream_windows_receive_independent_output_context(context):
    checker = Checker()
    source = Source([b'data: {"text":"answer"}\n\n'])
    chunks = [
        chunk
        async for chunk in guard_provider_stream(
            source,
            checker=validate_content_checker(checker),
            streaming_policy=StreamBufferingPolicy(1, 0),
            input_message=context,
            adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
            render_outcome=render_test_outcome,
        )
    ]
    assert b"answer" in b"".join(chunks)
    assert checker.calls[0].context is context
    assert source.closed


@pytest.mark.asyncio
async def test_missing_stream_context_closes_source_without_reading():
    checker = Checker(OutputContextRequirement.USER_TEXT)
    source = Source([b'data: {"text":"answer"}\n\n'])
    with pytest.raises(UnsupportedContentCheckerConfiguration):
        async for _ in guard_provider_stream(
            source,
            checker=validate_content_checker(checker),
            streaming_policy=StreamBufferingPolicy(1, 0),
            input_message=None,
            adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
            render_outcome=render_test_outcome,
        ):
            pytest.fail("No content may be released")
    assert source.closed
    assert source.read_calls == 0


@pytest.mark.asyncio
async def test_stream_context_requirement_is_checked_before_http_dispatch():
    from nemoguardrails.server.experimental._http_kernel import BufferedHttpRequest
    from nemoguardrails.server.experimental._streaming_http import execute_streaming_http

    dispatch = AsyncMock()
    request = BufferedHttpRequest("GET", "/events", b"/events", b"", (), b"")
    with pytest.raises(UnsupportedContentCheckerConfiguration):
        await execute_streaming_http(
            request,
            dispatch=dispatch,
            checker=validate_content_checker(Checker(OutputContextRequirement.USER_TEXT)),
            streaming_policy=StreamBufferingPolicy(1, 0),
            input_message=None,
            adapter=ClassifiedStreamAdapter(Classifier(), Hooks()),
            render_outcome=render_test_outcome,
            max_event_bytes=1000,
            max_pending_bytes=1000,
        )
    dispatch.assert_not_awaited()


@pytest.mark.parametrize("requirement", [True, "none", None])
def test_context_requirements_are_explicit_typed_policy(requirement):
    with pytest.raises(TypeError, match="OutputContextRequirement"):
        InspectionPolicy(OUTPUT, output_context=requirement)


def test_output_context_requirement_cannot_be_attached_to_disabled_output_checks():
    with pytest.raises(ValueError, match="require output inspection"):
        InspectionPolicy(frozenset(), output_context=OutputContextRequirement.USER_TEXT)
