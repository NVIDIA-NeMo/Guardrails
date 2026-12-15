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

"""Define private content-checking declarations for guarded operations."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol, TypeAlias, cast

from fastapi import Request

from nemoguardrails.server.experimental.provider.inspection import (
    CheckKind,
    InspectionCheck,
    InspectionView,
)
from nemoguardrails.server.experimental.provider.types import GuardedMessage


class InvalidContentChecker(TypeError):
    """Report an object that does not satisfy the private checker boundary."""


class UnsupportedContentCheckerConfiguration(ValueError):
    """Report checker capabilities unsupported by the proxy pipeline."""


class UnsupportedContentModification(RuntimeError):
    """Report a checker modification that the proxy cannot safely apply."""


@dataclass(frozen=True, slots=True)
class ContentCheckerResolutionFailed:
    """Stop an operation when its trusted checker cannot be resolved."""

    failure: BaseException = field(compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class ContentCheckerConfigurationUnsupported:
    """Stop an operation when its resolved checker uses unsupported capabilities."""

    failure: UnsupportedContentCheckerConfiguration


@dataclass(frozen=True, slots=True)
class StreamBufferingPolicy:
    """Declare how guarded stream deltas are checked before release."""

    chunk_size: int
    context_size: int
    release_before_check: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise ValueError("A stream chunk size must be a positive integer.")
        if not isinstance(self.context_size, int) or self.context_size < 0:
            raise ValueError("A stream context size must be a non-negative integer.")
        if not isinstance(self.release_before_check, bool):
            raise TypeError("The stream release policy must be a boolean.")


@dataclass(frozen=True, slots=True)
class ContentInspectionPolicy:
    """Record whether a checker examines input and output content."""

    inspect_input: bool
    inspect_output: bool
    stream_buffering: StreamBufferingPolicy | None = None

    def __post_init__(self) -> None:
        """Reject non-boolean inspection flags."""

        if not isinstance(self.inspect_input, bool) or not isinstance(self.inspect_output, bool):
            raise TypeError("Content inspection flags must be booleans.")
        if self.stream_buffering is not None and not isinstance(self.stream_buffering, StreamBufferingPolicy):
            raise TypeError("Stream buffering must be a StreamBufferingPolicy.")
        if not self.inspect_output and self.stream_buffering is not None:
            raise ValueError("Stream buffering requires output inspection.")

    def as_inspection_policy(self) -> "InspectionPolicy":
        checks = set()
        if self.inspect_input:
            checks.add(CheckKind.INPUT_TEXT)
        if self.inspect_output:
            checks.add(CheckKind.OUTPUT_TEXT)
        return InspectionPolicy(
            frozenset(checks),
            self.stream_buffering,
            OutputContextRequirement.SINGLE_USER_TEXT if self.inspect_output else OutputContextRequirement.NONE,
        )


class OutputContextRequirement(str, Enum):
    NONE = "none"
    USER_TEXT = "user_text"
    SINGLE_USER_TEXT = "single_user_text"


def validate_output_context(requirement: OutputContextRequirement, context: InspectionView | None) -> None:
    if requirement == OutputContextRequirement.NONE:
        return
    if context is None or not any(
        message.role == "user" and isinstance(message.content, str) for message in context.messages
    ):
        raise UnsupportedContentCheckerConfiguration("The configured output checks require user text context.")
    if requirement == OutputContextRequirement.SINGLE_USER_TEXT and len(context.messages) != 1:
        raise UnsupportedContentCheckerConfiguration("The configured output checks require a single user text context.")


@dataclass(frozen=True, slots=True)
class InspectionPolicy:
    checks: frozenset[CheckKind]
    stream_buffering: StreamBufferingPolicy | None = None
    output_context: OutputContextRequirement = OutputContextRequirement.NONE

    def __post_init__(self) -> None:
        if not isinstance(self.checks, frozenset) or any(not isinstance(kind, CheckKind) for kind in self.checks):
            raise TypeError("Inspection checks must be a frozenset of CheckKind values.")
        if not isinstance(self.output_context, OutputContextRequirement):
            raise TypeError("Output context requirements must be an OutputContextRequirement.")
        if not self.inspect_output and self.output_context != OutputContextRequirement.NONE:
            raise ValueError("Output context requirements require output inspection.")
        if self.stream_buffering is not None:
            if not isinstance(self.stream_buffering, StreamBufferingPolicy):
                raise TypeError("Stream buffering must be a StreamBufferingPolicy.")
            if CheckKind.OUTPUT_TEXT not in self.checks:
                raise ValueError("Text stream buffering requires output text inspection.")

    @property
    def inspect_input(self) -> bool:
        return CheckKind.INPUT_TEXT in self.checks

    @property
    def inspect_output(self) -> bool:
        return CheckKind.OUTPUT_TEXT in self.checks


@dataclass(frozen=True, slots=True)
class InputContentCheck:
    """Carry a provider input subject to one checker."""

    message: GuardedMessage


@dataclass(frozen=True, slots=True)
class OutputContentCheck:
    """Carry generated text and its effective input context to one checker.

    Legacy callbacks require a single user text message as output context.
    The server validates that requirement before dispatch independently of input
    inspection. Other context shapes use the internal InspectionChecker boundary.
    """

    input_message: GuardedMessage
    output_content: str


@dataclass(frozen=True, slots=True)
class ContentAllowed:
    """Allow content without changing its provider representation."""

    replacement: str | None = None

    def __post_init__(self) -> None:
        """Reject replacement values that cannot represent text."""

        if self.replacement is not None and not isinstance(self.replacement, str):
            raise TypeError("A content replacement must be a string.")


@dataclass(frozen=True, slots=True)
class ContentBlocked:
    """Block content with a client-safe explanation and optional rule."""

    message: str
    rule: str | None = None

    def __post_init__(self) -> None:
        """Require a client-safe message and an optional non-empty rule."""

        if not isinstance(self.message, str) or not self.message:
            raise ValueError("A blocked-content message must be a non-empty string.")
        if self.rule is not None and (not isinstance(self.rule, str) or not self.rule):
            raise ValueError("A blocked-content rule must be a non-empty string when supplied.")


@dataclass(frozen=True, slots=True)
class ContentCheckFailed:
    """Report that checking could not produce a decision."""

    message: str
    cause: BaseException | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        """Require a message and preserve only exception-shaped causes."""

        if not isinstance(self.message, str) or not self.message:
            raise ValueError("A checker failure message must be a non-empty string.")
        if self.cause is not None and not isinstance(self.cause, BaseException):
            raise TypeError("A checker failure cause must be an exception when supplied.")


ContentCheckDecision: TypeAlias = ContentAllowed | ContentBlocked | ContentCheckFailed


class ContentChecker(Protocol):
    """Inspect provider-neutral input and output content."""

    def inspection_policy(self) -> ContentInspectionPolicy:
        """Return which input and output checks are enabled."""

        ...

    async def check_input(self, check: InputContentCheck) -> ContentCheckDecision:
        """Inspect one input message."""

        ...

    async def check_output(self, check: OutputContentCheck) -> ContentCheckDecision:
        """Inspect output text with its input context."""

        ...


class InspectionChecker(Protocol):
    def inspection_policy(self) -> InspectionPolicy: ...

    async def inspect(self, check: InspectionCheck) -> ContentCheckDecision: ...


ContentCheckerResolver: TypeAlias = Callable[
    [Request, str, str, str],
    ContentChecker | InspectionChecker | Awaitable[ContentChecker | InspectionChecker],
]


@dataclass(frozen=True, slots=True)
class _ResolvedContentChecker:
    """Bind one checker to the policy validated for its execution."""

    policy: InspectionPolicy
    inspect: Callable[[InspectionCheck], Awaitable[ContentCheckDecision]]


def prepare_stream_checker(
    checker: ContentChecker | _ResolvedContentChecker,
    context: GuardedMessage | InspectionView | None,
    streaming_policy: StreamBufferingPolicy | None,
) -> tuple[_ResolvedContentChecker, InspectionView | None]:
    """Adapt direct stream callbacks using the caller's explicit buffering policy."""
    if not isinstance(checker, _ResolvedContentChecker):
        policy = ContentInspectionPolicy(False, streaming_policy is not None, streaming_policy)
        checker = _ResolvedContentChecker(policy.as_inspection_policy(), TextCheckerAdapter(checker).inspect)
    if isinstance(context, GuardedMessage):
        if context.role != "user":
            raise ValueError("A guarded stream requires a user input message.")
        context = InspectionView.text(context)
    if context is not None and not isinstance(context, InspectionView):
        raise TypeError("Stream checking context must be an inspection view or null.")
    if streaming_policy is not None:
        validate_output_context(checker.policy.output_context, context)
    return checker, context


@dataclass(frozen=True, slots=True)
class TextCheckerAdapter:
    checker: ContentChecker

    async def inspect(self, check: InspectionCheck) -> ContentCheckDecision:
        if check.kind == CheckKind.INPUT_TEXT:
            return await self.checker.check_input(InputContentCheck(GuardedMessage("user", check.text)))
        if check.kind == CheckKind.OUTPUT_TEXT and check.context is not None:
            return await self.checker.check_output(OutputContentCheck(check.context.single_text("user"), check.text))
        raise UnsupportedContentCheckerConfiguration("The text checker cannot inspect this subject.")


def validate_content_checker(checker: object) -> _ResolvedContentChecker:
    """Validate one statically bound checker before operation execution."""

    if not callable(getattr(checker, "inspection_policy", None)):
        raise InvalidContentChecker("The content checker must define callable inspection_policy().")
    policy = cast(ContentChecker | InspectionChecker, checker).inspection_policy()
    if isinstance(policy, InspectionPolicy):
        if not callable(getattr(checker, "inspect", None)):
            raise InvalidContentChecker("The content checker must define callable inspect().")
        return _ResolvedContentChecker(policy, cast(InspectionChecker, checker).inspect)
    if not isinstance(policy, ContentInspectionPolicy):
        raise InvalidContentChecker("The content checker must return a ContentInspectionPolicy or InspectionPolicy.")
    for method_name in ("check_input", "check_output"):
        if not callable(getattr(checker, method_name, None)):
            raise InvalidContentChecker(f"The content checker must define callable {method_name}().")
    adapter = TextCheckerAdapter(cast(ContentChecker, checker))
    return _ResolvedContentChecker(policy.as_inspection_policy(), adapter.inspect)


def validate_content_check_decision(decision: object) -> ContentCheckDecision:
    """Validate one checker decision and reject unsupported modification."""

    if not isinstance(decision, (ContentAllowed, ContentBlocked, ContentCheckFailed)):
        raise TypeError("The content checker returned an unsupported decision.")
    if isinstance(decision, ContentAllowed) and decision.replacement is not None:
        raise UnsupportedContentModification("Content modification is not supported.")
    return decision
