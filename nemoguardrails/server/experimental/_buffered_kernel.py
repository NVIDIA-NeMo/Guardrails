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
from typing import Generic, TypeVar

from nemoguardrails.server.experimental._content_checker import (
    ContentBlocked,
    ContentCheckerConfigurationUnsupported,
    ContentCheckFailed,
    UnsupportedContentCheckerConfiguration,
    UnsupportedContentModification,
    _ResolvedContentChecker,
    validate_content_check_decision,
    validate_output_context,
)
from nemoguardrails.server.experimental._guarded_operation import (
    BufferedGuardedOperation,
    UnsupportedGuardedPayload,
)
from nemoguardrails.server.experimental.provider.inspection import (
    CheckKind,
    ContentInspectionNotApplicable,
    InspectionCheck,
    InspectionMessage,
    InspectionView,
    RequestInspection,
)

RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")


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
    resolved: _ResolvedContentChecker
    output_context: tuple[InspectionMessage, ...]


async def inspect_view(
    stage: InspectionStage,
    resolved: _ResolvedContentChecker,
    view: InspectionView,
    context: tuple[InspectionMessage, ...] = (),
) -> OperationBlocked | OperationCheckFailed | OperationModificationUnsupported | OperationProjectionFailed | None:
    """Check each required subject in order, stopping before any rejected content is released."""
    if not view.subjects:
        return OperationProjectionFailed(stage, UnsupportedGuardedPayload("Missing required inspection subject."))
    for subject in view.subjects:
        try:
            decision = validate_content_check_decision(await resolved.inspect(InspectionCheck(view, subject, context)))
        except UnsupportedContentModification as failure:
            return OperationModificationUnsupported(stage, failure)
        except Exception as failure:
            return OperationCheckFailed(stage, ContentCheckFailed(f"The {stage.value} content check failed.", failure))
        if isinstance(decision, ContentBlocked):
            return OperationBlocked(stage, decision)
        if isinstance(decision, ContentCheckFailed):
            return OperationCheckFailed(stage, decision)
    return None


async def prepare_operation_input(
    operation: BufferedGuardedOperation[RequestT, ResponseT],
    checker: _ResolvedContentChecker,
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

    policy = checker.policy
    missing = policy.checks - operation.capabilities
    if missing:
        return ContentCheckerConfigurationUnsupported(
            UnsupportedContentCheckerConfiguration(
                f"The operation cannot project configured checks: {sorted(kind.value for kind in missing)}."
            )
        )
    try:
        projected = operation.input_projection(request)
    except UnsupportedGuardedPayload as failure:
        return OperationProjectionFailed(InspectionStage.INPUT, failure)
    if not isinstance(projected, RequestInspection):
        raise TypeError("A request projection must return RequestInspection.")
    if any(subject.kind != CheckKind.INPUT_TEXT for subject in projected.input_view.subjects):
        raise ValueError("A request projection must select input subjects.")

    try:
        validate_output_context(policy.output_context, projected.output_context)
    except UnsupportedContentCheckerConfiguration as failure:
        return ContentCheckerConfigurationUnsupported(failure)

    if policy.inspect_input:
        stopped = await inspect_view(InspectionStage.INPUT, checker, projected.input_view)
        if stopped is not None:
            return stopped

    return PreparedOperationInput(request, checker, projected.output_context)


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
            output_view = operation.output_projection(response)
        except UnsupportedGuardedPayload as failure:
            return OperationProjectionFailed(InspectionStage.OUTPUT, failure)
        if isinstance(output_view, ContentInspectionNotApplicable):
            return OperationCompleted(response)
        if not isinstance(output_view, InspectionView):
            raise TypeError("A response projection must return InspectionView or ContentInspectionNotApplicable.")
        if any(subject.kind != CheckKind.OUTPUT_TEXT for subject in output_view.subjects):
            raise ValueError("A response projection must select output subjects.")
        stopped = await inspect_view(InspectionStage.OUTPUT, prepared.resolved, output_view, prepared.output_context)
        if stopped is not None:
            return stopped

    return OperationCompleted(response)


async def execute_buffered_operation(
    operation: BufferedGuardedOperation[RequestT, ResponseT],
    checker: _ResolvedContentChecker,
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
