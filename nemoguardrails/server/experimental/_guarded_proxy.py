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

"""Compose provider declarations with the guarded HTTP pipeline."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from pydantic import ValidationError

from nemoguardrails.server.experimental._buffered_kernel import (
    InspectionStage,
    OperationProjectionFailed,
    PreparedOperationInput,
)
from nemoguardrails.server.experimental._guarded_operation import (
    BufferedGuardedOperation,
    InvalidGuardedPayload,
    UnsupportedGuardedPayload,
    UnsupportedGuardedRepresentation,
)
from nemoguardrails.server.experimental._guarded_stream import (
    StreamInspectionUnsupported,
    StreamOutcome,
    UnsupportedStreamInspection,
)
from nemoguardrails.server.experimental._http_kernel import (
    BufferedHttpRequest,
    BufferedHttpResponse,
    GuardedHttpOperation,
    GuardedOperationPath,
    _has_identity_encoding,
    _has_media_type,
)
from nemoguardrails.server.experimental._json_payload import InvalidJson, UnsupportedJsonShape, parse_json_object
from nemoguardrails.server.experimental._streaming_http import (
    StreamingHttpDispatch,
    StreamingHttpResponse,
    execute_streaming_http,
)
from nemoguardrails.server.experimental.provider.endpoint import GuardedJsonEndpoint
from nemoguardrails.server.experimental.provider.errors import ProviderErrorMapping
from nemoguardrails.server.experimental.provider.inspection import (
    ContentInspectionNotApplicable,
    InspectionView,
    RequestInspection,
)
from nemoguardrails.server.experimental.provider.payload import guarded_schema_error
from nemoguardrails.server.experimental.provider.projection_policy import PolicyModel, policy_json_schema
from nemoguardrails.server.experimental.provider.transport import ProviderBindingViolation

PolicyStreamingHttpDispatch = Callable[
    [BufferedHttpRequest, bool],
    Awaitable[StreamingHttpResponse | BufferedHttpResponse],
]


@dataclass(slots=True)
class GuardableProviderRequest:
    """Hold the original HTTP request and its validated inspection view."""

    request: BufferedHttpRequest
    inspection: InspectionView
    streaming: bool = False


def _require_json_representation(request: BufferedHttpRequest) -> None:
    """Require an unencoded JSON representation for guarded request parsing."""
    if not _has_media_type(request.headers, b"application/json"):
        raise UnsupportedGuardedRepresentation(
            "Content-Type must be application/json.",
            "unsupported_media_type",
        )
    if not _has_identity_encoding(request.headers):
        raise UnsupportedGuardedRepresentation(
            "Encoded request bodies are not supported by the guarded path.",
            "unsupported_content_encoding",
        )


def _prepare_guardable_request(
    request: BufferedHttpRequest,
    endpoint: GuardedJsonEndpoint,
) -> GuardableProviderRequest:
    """Validate the request and project its inspection subjects."""
    if endpoint.api_revision is not None:
        try:
            endpoint.api_revision.validate(request)
        except ProviderBindingViolation as error:
            raise UnsupportedGuardedPayload(str(error), error.code) from error
    _require_json_representation(request)
    try:
        payload = parse_json_object(request.body)
    except InvalidJson as error:
        raise InvalidGuardedPayload("The request body must be valid JSON.") from error
    except UnsupportedJsonShape as error:
        raise UnsupportedGuardedPayload(str(error), endpoint.unsupported_request_code) from error
    try:
        projection = endpoint.guarded_request_model.validate_payload(payload)
        inspection = projection.project_inspection(payload)
        if isinstance(inspection, ContentInspectionNotApplicable):
            raise UnsupportedGuardedPayload("Expected a request inspection view.", endpoint.unsupported_request_code)
    except ValidationError as error:
        raise UnsupportedGuardedPayload(
            guarded_schema_error(error, "request"), endpoint.unsupported_request_code
        ) from error
    streaming = projection.streams_response
    if streaming and endpoint.stream is None:
        raise UnsupportedGuardedPayload(
            "The guarded endpoint does not support streaming responses.", endpoint.unsupported_request_code
        )
    return GuardableProviderRequest(
        request=request,
        inspection=inspection,
        streaming=streaming,
    )


def create_guarded_http_operation(
    endpoint: GuardedJsonEndpoint,
    errors: ProviderErrorMapping,
    *,
    stream_dispatch: StreamingHttpDispatch | None = None,
    policy_stream_dispatch: PolicyStreamingHttpDispatch | None = None,
    max_stream_event_bytes: int,
    max_pending_stream_bytes: int,
) -> GuardedHttpOperation:
    """Create one buffered-and-streaming operation from an endpoint contract."""

    stream_binding = endpoint.stream
    if (stream_dispatch is not None or policy_stream_dispatch is not None) and stream_binding is None:
        raise ValueError("A streaming dispatcher requires an endpoint stream binding.")

    def prepare_request(request: BufferedHttpRequest) -> GuardableProviderRequest:
        """Prepare one buffered HTTP request for guarded execution."""
        return _prepare_guardable_request(request, endpoint)

    def project_request(payload: GuardableProviderRequest) -> RequestInspection:
        """Select the inspection view from a prepared provider request."""
        return RequestInspection(payload.inspection, payload.inspection)

    def forward_request(request: GuardableProviderRequest) -> BufferedHttpRequest:
        """Forward the original HTTP request without reserializing its body."""
        return request.request

    def project_response(
        payload: BufferedHttpResponse,
    ) -> InspectionView | ContentInspectionNotApplicable:
        """Project inspection subjects from a successful JSON response."""
        if not 200 <= payload.status_code < 300:
            return ContentInspectionNotApplicable()
        if not _has_media_type(payload.headers, b"application/json"):
            raise UnsupportedGuardedPayload(
                "The successful provider response must use application/json.", endpoint.unsupported_response_code
            )
        if not _has_identity_encoding(payload.headers):
            raise UnsupportedGuardedPayload(
                "Encoded successful provider responses are not supported.", endpoint.unsupported_response_code
            )
        try:
            document = parse_json_object(payload.body)
            projection = endpoint.guarded_response_model.validate_payload(document)
            return projection.project_inspection(document)
        except ValidationError as error:
            raise UnsupportedGuardedPayload(
                guarded_schema_error(error, "successful response"), endpoint.unsupported_response_code
            ) from error
        except (InvalidJson, UnsupportedJsonShape) as error:
            raise UnsupportedGuardedPayload(str(error), endpoint.unsupported_response_code) from error

    request_model = endpoint.guarded_request_model
    request_schema = (
        policy_json_schema(request_model)
        if issubclass(request_model, PolicyModel)
        else request_model.model_json_schema()
    )

    def render_stream_outcome(outcome: StreamOutcome) -> BufferedHttpResponse:
        """Bind generic stream shape failures to the endpoint's declared codes."""
        if (
            isinstance(outcome, OperationProjectionFailed)
            and type(outcome.failure) is UnsupportedGuardedPayload
            and outcome.failure.code is None
        ):
            code = (
                endpoint.unsupported_request_code
                if outcome.stage is InspectionStage.INPUT
                else endpoint.unsupported_response_code
            )
            outcome = replace(outcome, failure=UnsupportedGuardedPayload(str(outcome.failure), code))
        return errors.renderer(outcome)

    async def handle_prepared_request(
        prepared_input: PreparedOperationInput[GuardableProviderRequest],
    ):
        guardable = prepared_input.request
        if not guardable.streaming:
            return None
        if (stream_dispatch is None and policy_stream_dispatch is None) or stream_binding is None:
            return render_stream_outcome(
                OperationProjectionFailed(
                    InspectionStage.INPUT,
                    UnsupportedGuardedPayload("The guarded endpoint does not have streaming dispatch configured."),
                )
            )
        streaming_policy = prepared_input.resolved.policy.stream_buffering
        if prepared_input.resolved.policy.inspect_output and streaming_policy is None:
            return errors.renderer(
                StreamInspectionUnsupported(
                    UnsupportedStreamInspection("Guarded output streaming requires a buffering policy.")
                )
            )

        async def dispatch(request: BufferedHttpRequest):
            if policy_stream_dispatch is not None:
                return await policy_stream_dispatch(request, prepared_input.resolved.policy.inspect_output)
            if stream_dispatch is None:
                raise AssertionError("A configured streaming request requires streaming dispatch.")
            return await stream_dispatch(request)

        return await execute_streaming_http(
            guardable.request,
            dispatch=dispatch,
            checker=prepared_input.resolved,
            streaming_policy=streaming_policy,
            input_message=prepared_input.output_context,
            adapter=stream_binding.create_adapter(),
            render_outcome=render_stream_outcome,
            max_event_bytes=max_stream_event_bytes,
            max_pending_bytes=max_pending_stream_bytes,
        )

    success_content = {"application/json": {"schema": {}}}
    if endpoint.stream is not None and (stream_dispatch is not None or policy_stream_dispatch is not None):
        success_content["text/event-stream"] = {"schema": {"type": "string"}}
    documented_responses = errors.documented_responses
    documented_responses[200] = {
        "description": "Provider-native successful response.",
        "content": success_content,
    }
    openapi_extra = {
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": request_schema,
                }
            },
        }
    }
    if endpoint.api_revision is not None:
        openapi_extra["parameters"] = [endpoint.api_revision.openapi_parameter()]

    operation: BufferedGuardedOperation[GuardableProviderRequest, BufferedHttpResponse] = BufferedGuardedOperation(
        name=endpoint.operation_name,
        input_projection=project_request,
        output_projection=project_response,
        capabilities=endpoint.inspection_capabilities,
    )

    return GuardedHttpOperation(
        operation_path=GuardedOperationPath(endpoint.route_path, frozenset({endpoint.method})),
        operation=operation,
        prepare_request=prepare_request,
        forward_request=forward_request,
        prepared_request_handler=handle_prepared_request,
        documented_responses=documented_responses,
        guarded_operation_paths=endpoint.operation_paths,
        openapi_extra=openapi_extra,
    )
