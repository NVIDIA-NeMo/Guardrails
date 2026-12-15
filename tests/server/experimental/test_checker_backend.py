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
from unittest.mock import AsyncMock, MagicMock

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.rails.llm.options import RailsResult, RailStatus, RailType
from nemoguardrails.server.experimental._buffered_kernel import execute_buffered_operation
from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentCheckFailed,
    InspectionPolicy,
    StreamBufferingPolicy,
    validate_content_checker,
)
from nemoguardrails.server.experimental._guarded_operation import BufferedGuardedOperation
from nemoguardrails.server.experimental._http_kernel import BufferedHttpResponse
from nemoguardrails.server.experimental._streaming_http import StreamingHttpResponse
from nemoguardrails.server.experimental.provider.inspection import (
    TEXT_CHECKS,
    CheckKind,
    InspectionCheck,
    InspectionMessage,
    InspectionSubject,
    InspectionView,
)
from nemoguardrails.server.experimental.provider.types import GuardedMessage
from nemoguardrails.server.experimental.rails._adapter import GuardrailsChecker
from tests.server.experimental.chat_fixtures import request_body, stream_event
from tests.server.experimental.test_openai_chat_streaming_integration import Source, make_client, post_stream


class ReplacementChecker:
    def __init__(self, output_decision):
        self.output_decision = output_decision
        self.calls = []
        self.policy_reads = 0

    def inspection_policy(self):
        self.policy_reads += 1
        return InspectionPolicy(TEXT_CHECKS, StreamBufferingPolicy(1, 0))

    async def inspect(self, check):
        self.calls.append(check)
        if check.kind == CheckKind.INPUT_TEXT:
            return ContentAllowed()
        if isinstance(self.output_decision, Exception):
            raise self.output_decision
        return self.output_decision


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "decision,code",
    [
        (ContentAllowed(), None),
        (ContentBlocked("blocked"), "content_blocked"),
        (ContentCheckFailed("unavailable"), "guardrails_output_check_failed"),
        (RuntimeError("backend-private-detail"), "guardrails_output_check_failed"),
        (ContentAllowed(replacement="rewritten"), "response_content_not_replaceable"),
        (object(), "guardrails_output_check_failed"),
    ],
)
async def test_replacement_checker_preserves_server_enforcement_and_transport(streaming, decision, code):
    checker = ReplacementChecker(decision)
    body = request_body(stream=streaming)
    buffered_body = b'{"choices":[{"message":{"role":"assistant","content":"original-answer"}}]}'
    stream_body = stream_event("original-answer") + b"data: [DONE]\n\n"
    source = Source([stream_body])
    forwarded = []

    async def dispatch(request):
        forwarded.append(request)
        if streaming:
            return StreamingHttpResponse(200, ((b"content-type", b"text/event-stream"),), source)
        return BufferedHttpResponse(200, ((b"content-type", b"application/json"),), buffered_body)

    async with make_client(checker, dispatch, dispatch) as client:
        response = await post_stream(client, body)

    assert len(forwarded) == 1
    assert forwarded[0].body == body
    assert checker.policy_reads == 1
    assert [check.kind for check in checker.calls] == [CheckKind.INPUT_TEXT, CheckKind.OUTPUT_TEXT]
    assert checker.calls[1].context == checker.calls[0].view.messages
    if code is None:
        assert response.status_code == 200
        assert response.content == (stream_body if streaming else buffered_body)
    else:
        assert code.encode() in response.content
        assert b"original-answer" not in response.content
        assert b"backend-private-detail" not in response.content
        assert b"rewritten" not in response.content
    if streaming:
        assert source.closed


@pytest.mark.asyncio
async def test_replacement_checker_cancellation_propagates_before_dispatch():
    entered = asyncio.Event()
    cancelled = asyncio.Event()
    dispatched = []

    class WaitingChecker(ReplacementChecker):
        async def inspect(self, check):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

    async def dispatch(request):
        dispatched.append(request)

    view = InspectionView.text(GuardedMessage("user", "question"))
    operation = BufferedGuardedOperation(
        "example", lambda _: view, lambda _: InspectionView((), ()), capabilities=TEXT_CHECKS
    )
    task = asyncio.create_task(
        execute_buffered_operation(
            operation, validate_content_checker(WaitingChecker(ContentAllowed())), object(), dispatch
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
        assert dispatched == []
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind,role,rail_type",
    [(CheckKind.INPUT_TEXT, "user", RailType.INPUT), (CheckKind.OUTPUT_TEXT, "assistant", RailType.OUTPUT)],
)
async def test_library_adapter_owns_target_selection_and_rail_translation(kind, role, rail_type):
    rails = MagicMock(
        config=RailsConfig.from_content(yaml_content="models: []"),
        check_async=AsyncMock(return_value=RailsResult(status=RailStatus.PASSED, content="target")),
    )
    subject = InspectionSubject(kind, 1)
    view = InspectionView(
        (
            InspectionMessage("system", "prefix"),
            InspectionMessage(role, "target"),
            InspectionMessage(role, "later"),
        ),
        (subject,),
    )
    context = (InspectionMessage("user", "original request"),)
    decision = await GuardrailsChecker(rails).inspect(InspectionCheck(view, subject, context))
    assert isinstance(decision, ContentAllowed)
    rails.check_async.assert_awaited_once_with(
        [
            {"role": "user", "content": "original request"},
            {"role": "system", "content": "prefix"},
            {"role": role, "content": "target"},
        ],
        rail_types=[rail_type],
    )


@pytest.mark.asyncio
async def test_library_result_translation_failure_stays_inside_adapter():
    rails = MagicMock(
        config=RailsConfig.from_content(yaml_content="models: []"), check_async=AsyncMock(return_value=None)
    )
    view = InspectionView.text(GuardedMessage("user", "question"))
    decision = await GuardrailsChecker(rails).inspect(InspectionCheck(view, view.subjects[0]))
    assert isinstance(decision, ContentCheckFailed)
    assert isinstance(decision.cause, AttributeError)
    rails.check_async.assert_awaited_once()
