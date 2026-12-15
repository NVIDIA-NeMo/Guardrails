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
    INPUT_CHECKS,
    OUTPUT_CHECKS,
    CheckKind,
    InspectionCheck,
    InspectionContext,
)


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


class OutputContextRequirement(str, Enum):
    NONE = "none"
    USER_TEXT = "user_text"


def validate_output_context(requirement: OutputContextRequirement, context: InspectionContext) -> None:
    if requirement == OutputContextRequirement.NONE:
        return
    if not any(message.role == "user" and isinstance(message.content, str) for message in context.messages):
        raise UnsupportedContentCheckerConfiguration("The configured output checks require user text context.")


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
        return bool(self.checks & INPUT_CHECKS)

    @property
    def inspect_output(self) -> bool:
        return bool(self.checks & OUTPUT_CHECKS)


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


class InspectionChecker(Protocol):
    def inspection_policy(self) -> InspectionPolicy: ...

    async def inspect(self, check: InspectionCheck) -> ContentCheckDecision: ...


ContentCheckerResolver: TypeAlias = Callable[
    [Request, str, str, str],
    InspectionChecker | Awaitable[InspectionChecker],
]


@dataclass(frozen=True, slots=True)
class _ResolvedContentChecker:
    """Bind one checker to the policy validated for its execution."""

    policy: InspectionPolicy
    inspect: Callable[[InspectionCheck], Awaitable[ContentCheckDecision]]


def validate_content_checker(checker: object) -> _ResolvedContentChecker:
    """Resolve the policy once, at registration or request resolution."""

    if not callable(getattr(checker, "inspection_policy", None)):
        raise InvalidContentChecker("The content checker must define callable inspection_policy().")
    inspector = cast(InspectionChecker, checker)
    policy = inspector.inspection_policy()
    if not isinstance(policy, InspectionPolicy):
        raise InvalidContentChecker("The content checker must return an InspectionPolicy.")
    if not callable(getattr(checker, "inspect", None)):
        raise InvalidContentChecker("The content checker must define callable inspect().")
    return _ResolvedContentChecker(policy, inspector.inspect)


def validate_content_check_decision(decision: object) -> ContentCheckDecision:
    """Validate one checker decision and reject unsupported modification."""

    if not isinstance(decision, (ContentAllowed, ContentBlocked, ContentCheckFailed)):
        raise TypeError("The content checker returned an unsupported decision.")
    if isinstance(decision, ContentAllowed) and decision.replacement is not None:
        raise UnsupportedContentModification("Content modification is not supported.")
    return decision
