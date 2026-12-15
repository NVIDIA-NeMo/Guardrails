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

"""Execute buffered provider operations with optional content checks."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Generic, Literal, TypeVar

from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentChecker,
    ContentCheckerConfigurationUnsupported,
    ContentCheckFailed,
    InspectionChecker,
    UnsupportedContentCheckerConfiguration,
    UnsupportedContentModification,
    _ResolvedContentChecker,
    validate_content_check_decision,
    validate_content_checker,
    validate_output_context,
)
from nemoguardrails.server.experimental._guarded_operation import (
    BufferedGuardedOperation,
    InspectionProjection,
    UnsupportedGuardedPayload,
)
from nemoguardrails.server.experimental.provider.inspection import (
    INPUT_CHECKS,
    OUTPUT_CHECKS,
    ContentInspectionNotApplicable,
    InspectionCheck,
    InspectionView,
    RequestInspection,
)
from nemoguardrails.server.experimental.provider.types import GuardedMessage

RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")
PayloadT = TypeVar("PayloadT")


class InspectionStage(str, Enum):
    """Identify whether an operation stopped during input or output checking."""

    INPUT = "input"
    OUTPUT = "output"


@dataclass(frozen=True, slots=True)
class OperationCompleted(Generic[ResponseT]):
    """Return the original provider response after required checks allow it."""

    response: ResponseT


@dataclass(frozen=True, slots=True)
class OperationBlocked:
    """Stop an operation when a content check blocks it."""

    stage: InspectionStage
    decision: ContentBlocked


@dataclass(frozen=True, slots=True)
class OperationCheckFailed:
    """Stop an operation when one required check cannot decide."""

    stage: InspectionStage
    failure: ContentCheckFailed


@dataclass(frozen=True, slots=True)
class OperationModificationUnsupported:
    """Stop an operation when a checker requests unsupported replacement."""

    stage: InspectionStage
    failure: UnsupportedContentModification


@dataclass(frozen=True, slots=True)
class OperationProjectionFailed:
    """Stop an operation when a provider payload cannot be inspected safely."""

    stage: InspectionStage
    failure: UnsupportedGuardedPayload


@dataclass(frozen=True, slots=True)
class PreparedOperationInput(Generic[RequestT]):
    """Carry one projected and inspected input into its response mode."""

    request: RequestT
    input_view: InspectionView
    resolved: _ResolvedContentChecker
    output_context: InspectionView | None


def _project_view(
    projection: InspectionProjection[PayloadT],
    payload: PayloadT,
    expected_role: Literal["user", "assistant"],
) -> InspectionView | ContentInspectionNotApplicable:
    """Project and validate one result for content checking."""

    return _validate_view(projection(payload), expected_role)


def _validate_view(
    message: object, expected_role: Literal["user", "assistant"]
) -> InspectionView | ContentInspectionNotApplicable:
    if isinstance(message, ContentInspectionNotApplicable):
        return message
    if isinstance(message, GuardedMessage):
        if message.role != expected_role:
            raise ValueError(f"A guarded operation {expected_role} projection returned role {message.role!r}.")
        return InspectionView.text(message)
    if not isinstance(message, InspectionView):
        raise TypeError(
            "A guarded operation projection must return GuardedMessage, InspectionView or ContentInspectionNotApplicable."
        )
    allowed = INPUT_CHECKS if expected_role == "user" else OUTPUT_CHECKS
    if any(subject.kind not in allowed for subject in message.subjects):
        raise ValueError("The projection contains subjects for the wrong inspection stage.")
    return message


def _stopped_operation(
    stage: InspectionStage,
    decision: object,
) -> OperationBlocked | OperationCheckFailed | OperationModificationUnsupported | None:
    """Convert a checker decision into an operation outcome."""

    try:
        validated = validate_content_check_decision(decision)
    except UnsupportedContentModification as failure:
        return OperationModificationUnsupported(stage, failure)
    except Exception as failure:
        return OperationCheckFailed(
            stage,
            ContentCheckFailed("The content checker returned an unsupported decision.", failure),
        )
    if isinstance(validated, ContentAllowed):
        return None
    if isinstance(validated, ContentBlocked):
        return OperationBlocked(stage, validated)
    return OperationCheckFailed(stage, validated)


async def _run_check(
    stage: InspectionStage,
    check: Callable[[], Awaitable[object]],
) -> OperationBlocked | OperationCheckFailed | OperationModificationUnsupported | None:
    """Run one checker call and convert errors into failure outcomes."""

    try:
        decision = await check()
    except Exception as failure:
        return OperationCheckFailed(
            stage,
            ContentCheckFailed(f"The {stage.value} content check failed.", failure),
        )
    return _stopped_operation(stage, decision)


async def _inspect_view(
    stage: InspectionStage,
    resolved: _ResolvedContentChecker,
    view: InspectionView,
    context: InspectionView | None = None,
) -> OperationBlocked | OperationCheckFailed | OperationModificationUnsupported | OperationProjectionFailed | None:
    if not view.subjects:
        return OperationProjectionFailed(stage, UnsupportedGuardedPayload("Missing required inspection subject."))
    for subject in view.subjects:
        stopped = await _run_check(stage, lambda: resolved.inspect(InspectionCheck(view, subject, context)))
        if stopped is not None:
            return stopped
    return None


async def prepare_operation_input(
    operation: BufferedGuardedOperation[RequestT, ResponseT],
    checker: ContentChecker | InspectionChecker | _ResolvedContentChecker,
    request: RequestT,
) -> (
    PreparedOperationInput[RequestT]
    | OperationBlocked
    | OperationCheckFailed
    | OperationModificationUnsupported
    | OperationProjectionFailed
    | ContentCheckerConfigurationUnsupported
):
    """Project and inspect one operation input exactly once."""

    validated = checker if isinstance(checker, _ResolvedContentChecker) else validate_content_checker(checker)
    policy = validated.policy
    missing = policy.checks - operation.capabilities
    if missing:
        return ContentCheckerConfigurationUnsupported(
            UnsupportedContentCheckerConfiguration(
                f"The operation cannot project configured checks: {sorted(kind.value for kind in missing)}."
            )
        )
    try:
        projected = operation.input_projection(request)
        if isinstance(projected, RequestInspection):
            input_view = _validate_view(projected.input_view, "user")
            output_context = projected.output_context
        else:
            input_view = _validate_view(projected, "user")
            output_context = input_view if isinstance(input_view, InspectionView) and input_view.messages else None
    except UnsupportedGuardedPayload as failure:
        return OperationProjectionFailed(InspectionStage.INPUT, failure)
    if isinstance(input_view, ContentInspectionNotApplicable):
        raise TypeError("A guarded operation input projection cannot be inapplicable.")

    try:
        validate_output_context(policy.output_context, output_context)
    except UnsupportedContentCheckerConfiguration as failure:
        return ContentCheckerConfigurationUnsupported(failure)

    if policy.inspect_input:
        stopped = await _inspect_view(InspectionStage.INPUT, validated, input_view)
        if stopped is not None:
            return stopped

    return PreparedOperationInput(request, input_view, validated, output_context)


async def execute_prepared_buffered_operation(
    operation: BufferedGuardedOperation[RequestT, ResponseT],
    prepared: PreparedOperationInput[RequestT],
    dispatch: Callable[[RequestT], Awaitable[ResponseT]],
) -> (
    OperationCompleted[ResponseT]
    | OperationBlocked
    | OperationCheckFailed
    | OperationModificationUnsupported
    | OperationProjectionFailed
):
    """Dispatch and inspect a buffered response for one prepared input."""

    response = await dispatch(prepared.request)

    if prepared.resolved.policy.inspect_output:
        try:
            output_view = _project_view(operation.output_projection, response, "assistant")
        except UnsupportedGuardedPayload as failure:
            return OperationProjectionFailed(InspectionStage.OUTPUT, failure)
        if isinstance(output_view, ContentInspectionNotApplicable):
            return OperationCompleted(response)
        stopped = await _inspect_view(InspectionStage.OUTPUT, prepared.resolved, output_view, prepared.output_context)
        if stopped is not None:
            return stopped

    return OperationCompleted(response)


async def execute_buffered_operation(
    operation: BufferedGuardedOperation[RequestT, ResponseT],
    checker: ContentChecker | InspectionChecker | _ResolvedContentChecker,
    request: RequestT,
    dispatch: Callable[[RequestT], Awaitable[ResponseT]],
) -> (
    OperationCompleted[ResponseT]
    | OperationBlocked
    | OperationCheckFailed
    | OperationModificationUnsupported
    | OperationProjectionFailed
    | ContentCheckerConfigurationUnsupported
):
    """Execute one buffered operation with exactly one statically bound checker."""

    prepared = await prepare_operation_input(operation, checker, request)
    if not isinstance(prepared, PreparedOperationInput):
        return prepared
    return await execute_prepared_buffered_operation(operation, prepared, dispatch)
