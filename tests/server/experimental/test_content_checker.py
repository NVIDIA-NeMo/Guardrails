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

"""Test private content-checker declarations and validation."""

import pytest

from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentCheckFailed,
    ContentInspectionPolicy,
    InputContentCheck,
    InvalidContentChecker,
    OutputContentCheck,
    StreamBufferingPolicy,
    UnsupportedContentCheckerConfiguration,
    UnsupportedContentModification,
    validate_content_check_decision,
    validate_content_checker,
)
from nemoguardrails.server.experimental.provider.inspection import InspectionCheck, InspectionView
from nemoguardrails.server.experimental.provider.types import GuardedMessage


class StaticChecker:
    """Provide one deterministic checker for contract tests."""

    def __init__(self):
        self.policy_reads = 0

    def inspection_policy(self):
        self.policy_reads += 1
        return ContentInspectionPolicy(True, True)

    async def check_input(self, check):
        return ContentAllowed()

    async def check_output(self, check):
        return ContentAllowed()


def test_guarded_message_preserves_role_and_content():
    """Keep the provider-neutral role and content together."""

    assert GuardedMessage("user", "question").content == "question"
    assert GuardedMessage("assistant", "answer").content == "answer"


@pytest.mark.parametrize("role", ["tool", "system", "User", "", None])
def test_guarded_message_rejects_undeclared_roles(role):
    """Reject roles outside the provider-neutral checker boundary."""

    with pytest.raises(ValueError, match="role"):
        GuardedMessage(role, "question")


@pytest.mark.parametrize("content", [123, None, b"question", object()])
def test_guarded_message_rejects_non_string_content(content):
    """Reject content that a checker cannot inspect as text."""

    with pytest.raises(TypeError, match="content must be a string"):
        GuardedMessage("user", content)


def test_output_check_preserves_source_contract():
    """Carry effective input context alongside generated output text."""

    check = OutputContentCheck(
        input_message=GuardedMessage("user", "question"),
        output_content="answer",
    )

    assert check.input_message.content == "question"
    assert check.output_content == "answer"


def test_checker_validation_propagates_unsupported_configuration():
    """Let a checker reject its own configuration while reporting its policy."""

    checker = StaticChecker()

    def reject_configuration():
        raise UnsupportedContentCheckerConfiguration("retrieval rails")

    checker.inspection_policy = reject_configuration

    with pytest.raises(UnsupportedContentCheckerConfiguration, match="retrieval rails") as failure:
        validate_content_checker(checker)

    assert isinstance(failure.value, ValueError)


@pytest.mark.asyncio
async def test_static_checker_is_validated_once_without_a_resolver():
    """Bind a statically supplied checker to one captured policy."""

    checker = StaticChecker()

    validated = validate_content_checker(checker)

    view = InspectionView.text(GuardedMessage("user", "question"))
    assert await validated.inspect(InspectionCheck(view, view.subjects[0])) == ContentAllowed()
    assert validated.policy == ContentInspectionPolicy(True, True).as_inspection_policy()
    assert checker.policy_reads == 1


@pytest.mark.parametrize("missing_method", ["inspection_policy", "check_input", "check_output"])
def test_checker_validation_rejects_missing_methods(missing_method):
    """Reject objects missing any required checker operation."""

    checker = StaticChecker()
    setattr(checker, missing_method, None)

    with pytest.raises(InvalidContentChecker, match=missing_method):
        validate_content_checker(checker)


def test_checker_validation_rejects_unknown_policy():
    """Reject a checker whose policy has an unknown representation."""

    checker = StaticChecker()
    checker.inspection_policy = lambda: object()

    with pytest.raises(InvalidContentChecker, match="ContentInspectionPolicy"):
        validate_content_checker(checker)


@pytest.mark.parametrize(
    "decision",
    [ContentAllowed(), ContentBlocked("blocked", rule="policy"), ContentCheckFailed("failed")],
)
def test_supported_checker_decisions_are_valid(decision):
    """Accept every decision supported by the checker contract."""

    assert validate_content_check_decision(decision) is decision


def test_content_modification_is_explicitly_unsupported():
    """Reject a requested content replacement."""

    with pytest.raises(UnsupportedContentModification, match="not supported"):
        validate_content_check_decision(ContentAllowed(replacement="modified"))


def test_input_check_carries_the_guarded_message():
    """Pass the projected provider input to the checker unchanged."""

    message = GuardedMessage("user", "question")

    assert InputContentCheck(message).message is message


def test_stream_buffering_policy_is_part_of_output_inspection():
    buffering = StreamBufferingPolicy(chunk_size=2, context_size=1)

    assert ContentInspectionPolicy(True, True, buffering).stream_buffering is buffering


@pytest.mark.parametrize(
    "buffering",
    [
        pytest.param(lambda: StreamBufferingPolicy(0, 0), id="zero-chunk"),
        pytest.param(lambda: StreamBufferingPolicy(1, -1), id="negative-context"),
        pytest.param(lambda: StreamBufferingPolicy(1, 0, 1), id="non-boolean-release"),
    ],
)
def test_stream_buffering_policy_rejects_invalid_values(buffering):
    with pytest.raises((TypeError, ValueError)):
        buffering()


def test_stream_buffering_requires_output_inspection():
    with pytest.raises(ValueError, match="requires output inspection"):
        ContentInspectionPolicy(True, False, StreamBufferingPolicy(1, 0))


def test_stream_buffering_must_be_a_buffering_policy():
    with pytest.raises(TypeError, match="StreamBufferingPolicy"):
        ContentInspectionPolicy(True, True, {"chunk_size": 1})
