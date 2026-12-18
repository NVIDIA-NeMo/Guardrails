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

"""Enforce inspection decisions for buffered content and stream windows."""

from dataclasses import dataclass
from enum import Enum

from nemoguardrails.server.experimental._content_checker import (
    ContentBlocked,
    ContentCheckFailed,
    UnsupportedContentModification,
    _ResolvedContentChecker,
    validate_content_check_decision,
)
from nemoguardrails.server.experimental._guarded_operation import (
    UnsupportedGuardedPayload,
)
from nemoguardrails.server.experimental.provider.inspection import (
    INPUT_CHECKS,
    OUTPUT_CHECKS,
    InspectionCheck,
    InspectionContext,
    InspectionView,
)


class InspectionStage(str, Enum):
    """Identify whether an operation stopped during input or output checking."""

    INPUT = "input"
    OUTPUT = "output"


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


async def inspect_view(
    stage: InspectionStage,
    resolved: _ResolvedContentChecker,
    view: InspectionView,
    context: InspectionContext = InspectionContext(),
) -> OperationBlocked | OperationCheckFailed | OperationModificationUnsupported | OperationProjectionFailed | None:
    """Check each required subject in order, stopping before any rejected content is released."""
    stage_checks = INPUT_CHECKS if stage is InspectionStage.INPUT else OUTPUT_CHECKS
    required = resolved.policy.checks & stage_checks
    if required.difference(subject.kind for subject in view.subjects):
        return OperationProjectionFailed(stage, UnsupportedGuardedPayload("Missing required inspection subject."))
    for subject in view.subjects:
        if subject.kind not in required:
            continue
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
