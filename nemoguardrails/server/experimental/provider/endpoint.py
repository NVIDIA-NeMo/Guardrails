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

"""Declare provider endpoints handled by the guarded JSON pipeline."""

import re
from dataclasses import dataclass, field

from nemoguardrails.server.experimental._http_paths import GuardedOperationPath
from nemoguardrails.server.experimental.provider.inspection import INPUT_CHECKS, OUTPUT_CHECKS, CheckKind
from nemoguardrails.server.experimental.provider.payload import (
    GuardedPayloadModel,
    GuardedRequestModel,
    validate_payload_projection_contract,
)
from nemoguardrails.server.experimental.provider.stream import StreamBinding
from nemoguardrails.server.experimental.provider.transport import ProviderApiRevisionBinding


def _projection_capabilities(
    model: type[GuardedPayloadModel], kind: CheckKind, *, custom: bool
) -> frozenset[CheckKind]:
    """Only the built-in text projection has a known capability by construction."""
    if not custom and not model.has_guarded_text_binding():
        direction = "request" if kind == CheckKind.INPUT_TEXT else "response"
        raise ValueError(f"The guarded {direction} projection must declare its inspection binding.")
    if not custom and model.locate_guarded_message is GuardedPayloadModel.locate_guarded_message:
        return frozenset({kind})
    allowed = INPUT_CHECKS if kind == CheckKind.INPUT_TEXT else OUTPUT_CHECKS
    declared = model.inspection_capabilities
    if not isinstance(declared, frozenset) or any(
        not isinstance(item, CheckKind) or item not in allowed for item in declared
    ):
        raise ValueError(
            f"{model.__name__} must declare inspection_capabilities for its custom {kind.value} projection."
        )
    return declared


@dataclass(frozen=True, slots=True)
class GuardedJsonEndpoint:
    """Describe one provider route and the content fields it guards."""

    route_path: str
    operation_name: str
    operation: str
    unsupported_request_code: str
    unsupported_response_code: str
    guarded_request_model: type[GuardedRequestModel]
    guarded_response_model: type[GuardedPayloadModel]
    provider_operation_id: str
    contract_name: str | None = None
    method: str = "POST"
    api_revision: ProviderApiRevisionBinding | None = None
    stream: StreamBinding | None = None
    operation_paths: tuple[GuardedOperationPath, ...] = ()
    inspection_capabilities: frozenset[CheckKind] = field(init=False)

    def __post_init__(self) -> None:
        """Validate the route, projections, and executable inspection capabilities."""
        if not self.provider_operation_id.strip():
            raise ValueError("A provider operation ID must not be blank.")
        if self.contract_name is not None and re.fullmatch(r"[a-z][a-z0-9_]*", self.contract_name) is None:
            raise ValueError("A contract name must use lowercase snake case.")
        if not self.operation_name or not all(part.isidentifier() for part in self.operation_name.split(".")):
            raise ValueError("A guarded endpoint operation name must contain only dotted identifiers.")
        if not self.operation.strip():
            raise ValueError("A guarded endpoint operation label must not be empty.")
        if not self.unsupported_request_code.strip() or not self.unsupported_response_code.strip():
            raise ValueError("A guarded endpoint must declare non-empty unsupported-shape error codes.")
        if not self.method or self.method != self.method.upper():
            raise ValueError("A guarded endpoint method must be a non-empty uppercase name.")
        operation_paths = self.operation_paths or (GuardedOperationPath(self.route_path, frozenset({self.method})),)
        if not any(
            operation_path.matches(self.route_path) and self.method in operation_path.methods
            for operation_path in operation_paths
        ):
            raise ValueError("A guarded endpoint route and method must belong to one guarded operation path.")
        object.__setattr__(self, "operation_paths", operation_paths)
        request = self.guarded_request_model
        response = self.guarded_response_model
        inputs = _projection_capabilities(
            request, CheckKind.INPUT_TEXT, custom=request.project_request is not GuardedRequestModel.project_request
        )
        outputs = _projection_capabilities(
            response,
            CheckKind.OUTPUT_TEXT,
            custom=response.project_response is not GuardedPayloadModel.project_response,
        )
        object.__setattr__(self, "inspection_capabilities", inputs | outputs)
        if not request.has_response_mode_binding():
            raise ValueError("The guarded request projection must declare its provider response mode.")
        request_contract = validate_payload_projection_contract(self.guarded_request_model, "request")
        response_contract = validate_payload_projection_contract(self.guarded_response_model, "response")
        if request_contract.profile != response_contract.profile:
            raise ValueError("Guarded request and response capability profiles must match.")
        if self.stream is not None and not isinstance(self.stream, StreamBinding):
            raise TypeError("The endpoint stream must be a StreamBinding.")
