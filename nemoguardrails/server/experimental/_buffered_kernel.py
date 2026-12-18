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
from typing import Generic, TypeVar

from nemoguardrails.server.experimental._content_checker import (
    ContentCheckerConfigurationUnsupported,
    UnsupportedContentCheckerConfiguration,
    _ResolvedContentChecker,
    validate_output_context,
)
from nemoguardrails.server.experimental._guarded_operation import (
    BufferedGuardedOperation,
    UnsupportedGuardedPayload,
)
from nemoguardrails.server.experimental._inspection import (
    InspectionStage,
    OperationBlocked,
    OperationCheckFailed,
    OperationModificationUnsupported,
    OperationProjectionFailed,
    inspect_view,
)
from nemoguardrails.server.experimental.provider.inspection import (
    INPUT_CHECKS,
    OUTPUT_CHECKS,
    ContentInspectionNotApplicable,
    InspectionContext,
    InspectionView,
    RequestInspection,
)

RequestT = TypeVar("RequestT")
ResponseT = TypeVar("ResponseT")


@dataclass(frozen=True, slots=True)
class OperationCompleted(Generic[ResponseT]):
    """Return the original provider response after required checks allow it."""

    response: ResponseT


@dataclass(frozen=True, slots=True)
class PreparedOperationInput(Generic[RequestT]):
    """Carry one projected and inspected input into its response mode."""

    request: RequestT
    resolved: _ResolvedContentChecker
    output_context: InspectionContext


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
    if any(subject.kind not in INPUT_CHECKS for subject in projected.input_view.subjects):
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
        if any(subject.kind not in OUTPUT_CHECKS for subject in output_view.subjects):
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
