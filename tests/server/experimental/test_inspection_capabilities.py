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

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from nemoguardrails.server.experimental._buffered_kernel import (
    InspectionStage,
    OperationCompleted,
    OperationProjectionFailed,
    execute_buffered_operation,
)
from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentCheckerConfigurationUnsupported,
    InspectionPolicy,
    validate_content_checker,
)
from nemoguardrails.server.experimental._guarded_operation import BufferedGuardedOperation
from nemoguardrails.server.experimental.provider.inspection import (
    TEXT_CHECKS,
    CheckKind,
    InspectionMessage,
    InspectionSubject,
    InspectionView,
    RequestInspection,
)
from nemoguardrails.server.experimental.provider.types import GuardedMessage
from tests.server.experimental.checkers import StaticChecker


class RecordingChecker:
    def __init__(self, checks=frozenset(CheckKind), decision=ContentAllowed()):
        self.checks = checks
        self.decision = decision
        self.calls = []

    def inspection_policy(self):
        return InspectionPolicy(self.checks)

    async def inspect(self, check):
        self.calls.append(check)
        return self.decision


@pytest.mark.asyncio
async def test_multiple_text_subjects_use_one_kernel_and_stop_at_a_block():
    from nemoguardrails.server.experimental._buffered_kernel import OperationBlocked

    checker = RecordingChecker(frozenset({CheckKind.OUTPUT_TEXT}))
    original_inspect = checker.inspect

    async def inspect(check):
        await original_inspect(check)
        return ContentBlocked("second subject") if check.subject.message_index == 1 else ContentAllowed()

    checker.inspect = inspect
    view = InspectionView(
        tuple(InspectionMessage("assistant", text) for text in ("first", "second", "third")),
        tuple(InspectionSubject(CheckKind.OUTPUT_TEXT, i) for i in range(3)),
    )
    operation = BufferedGuardedOperation(
        "other.text", lambda _: InspectionView((), ()), lambda _: view, capabilities=TEXT_CHECKS
    )

    async def dispatch(_):
        return "original bytes"

    outcome = await execute_buffered_operation(operation, validate_content_checker(checker), object(), dispatch)
    assert isinstance(outcome, OperationBlocked)
    assert [check.subject.message_index for check in checker.calls] == [0, 1]


@pytest.mark.parametrize("index", [-1, True, (0,)])
def test_text_subject_requires_one_nonnegative_index(index):
    with pytest.raises(ValueError, match="index"):
        InspectionSubject(CheckKind.INPUT_TEXT, index)


def test_view_rejects_a_subject_that_does_not_match_its_content():
    with pytest.raises(ValueError, match="message role"):
        InspectionView((InspectionMessage("user", "hello"),), (InspectionSubject(CheckKind.OUTPUT_TEXT, 0),))


@pytest.mark.asyncio
async def test_second_provider_shape_uses_the_same_kernel():
    request = {"prompt": "weather?"}
    response = {"answer": "Sunny", "opaque": object()}
    checker = RecordingChecker(frozenset({CheckKind.OUTPUT_TEXT}))
    operation = BufferedGuardedOperation(
        "other.invoke",
        lambda value: InspectionView((InspectionMessage("user", value["prompt"]),), ()),
        lambda value: InspectionView(
            (InspectionMessage("assistant", value["answer"]),),
            (InspectionSubject(CheckKind.OUTPUT_TEXT, 0),),
        ),
        capabilities=frozenset({CheckKind.OUTPUT_TEXT}),
    )

    async def dispatch(value):
        assert value is request
        return response

    outcome = await execute_buffered_operation(operation, validate_content_checker(checker), request, dispatch)
    assert isinstance(outcome, OperationCompleted)
    assert outcome.response is response
    assert checker.calls[0].context[0].content == "weather?"
    unsupported = await execute_buffered_operation(
        replace(operation, capabilities=frozenset()), validate_content_checker(checker), request, dispatch
    )
    assert isinstance(unsupported, ContentCheckerConfigurationUnsupported)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "projection", [RequestInspection(), InspectionView((InspectionMessage("user", "prompt"),), ())]
)
async def test_configured_input_without_a_subject_stops_before_dispatch(projection):
    checker = RecordingChecker(frozenset({CheckKind.INPUT_TEXT}))
    dispatch = AsyncMock()
    operation = BufferedGuardedOperation(
        "example.invoke",
        lambda _: projection,
        lambda _: GuardedMessage("assistant", "answer"),
        capabilities=TEXT_CHECKS,
    )

    result = await execute_buffered_operation(operation, validate_content_checker(checker), object(), dispatch)

    assert isinstance(result, OperationProjectionFailed)
    assert result.stage is InspectionStage.INPUT
    dispatch.assert_not_awaited()
    assert checker.calls == []


@pytest.mark.asyncio
async def test_configured_output_without_a_subject_requires_explicit_non_applicability():
    checker = RecordingChecker(frozenset({CheckKind.OUTPUT_TEXT}))
    operation = BufferedGuardedOperation(
        "example.invoke",
        lambda _: GuardedMessage("user", "prompt"),
        lambda _: InspectionView((), ()),
        capabilities=TEXT_CHECKS,
    )

    result = await execute_buffered_operation(
        operation, validate_content_checker(checker), object(), AsyncMock(return_value="private")
    )

    assert isinstance(result, OperationProjectionFailed)
    assert result.stage is InspectionStage.OUTPUT
    assert checker.calls == []


@pytest.mark.asyncio
async def test_check_exposes_only_the_selected_text():
    checker = StaticChecker(InspectionPolicy(TEXT_CHECKS))

    def project(kind, role, text):
        return InspectionView(
            (InspectionMessage("system", "prefix"), InspectionMessage(role, text), InspectionMessage(role, "later")),
            (InspectionSubject(kind, 1),),
        )

    context = (InspectionMessage("user", "context"),)
    operation = BufferedGuardedOperation(
        "example.invoke",
        lambda _: RequestInspection(project(CheckKind.INPUT_TEXT, "user", "question"), context),
        lambda _: project(CheckKind.OUTPUT_TEXT, "assistant", "answer"),
        capabilities=TEXT_CHECKS,
    )

    result = await execute_buffered_operation(
        operation, validate_content_checker(checker), object(), AsyncMock(return_value="original")
    )

    assert result == OperationCompleted("original")
    assert checker.text_calls == [("input", "question"), ("output", "answer")]
    assert checker.calls[1][1].context[0].content == "context"
