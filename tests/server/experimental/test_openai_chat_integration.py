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

import json
from dataclasses import replace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.routing import APIRoute
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from nemoguardrails.server.experimental._buffered_kernel import InspectionStage, OperationProjectionFailed
from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentCheckFailed,
    InspectionPolicy,
)
from nemoguardrails.server.experimental._guarded_operation import UnsupportedGuardedPayload
from nemoguardrails.server.experimental._guarded_proxy import create_guarded_http_operation
from nemoguardrails.server.experimental._http_kernel import (
    BufferedHttpRequest,
    BufferedHttpResponse,
    HttpFailureKind,
    HttpOperationFailed,
    create_http_proxy_router,
)
from nemoguardrails.server.experimental.provider.errors import ProviderErrorMapping, ProviderErrorResponse
from nemoguardrails.server.experimental.provider.inspection import TEXT_CHECKS, CheckKind
from nemoguardrails.server.experimental.provider.projection_policy import EXTENSION
from nemoguardrails.server.experimental.provider.transport import (
    ExactApiRevision,
    ProviderApiRevisionBinding,
    TransportLocation,
)
from nemoguardrails.server.experimental.providers.openai.chat_completions.endpoint import CHAT_COMPLETIONS_ENDPOINT
from nemoguardrails.server.experimental.providers.openai.errors import (
    OPENAI_ERROR_MAPPING,
    OpenAIProxyErrorResponse,
    render_openai_error,
)
from nemoguardrails.server.experimental.providers.openai.integration import create_openai_chat_router


class StaticChecker:
    """Return configured inspection outcomes while recording calls."""

    def __init__(self, input_decision=ContentAllowed(), output_decision=ContentAllowed()):
        """Configure input and output outcomes for one test."""
        self.input_decision = input_decision
        self.output_decision = output_decision
        self.calls = []
        self.policy_reads = 0

    def inspection_policy(self):
        """Enable both input and output inspection."""
        self.policy_reads += 1
        return InspectionPolicy(TEXT_CHECKS)

    async def inspect(self, check):
        self.calls.append((check.kind.value, check))
        return self.input_decision if check.kind == CheckKind.INPUT_TEXT else self.output_decision


def _request_body():
    """Return a representative OpenAI Chat request body."""
    return b'{ "messages" : [ { "role" : "user", "content" : "question" } ], "model" : "gpt-example", "metadata" : { "keep" : "true" } }'


def _response_body():
    """Return a representative OpenAI Chat response body."""
    return b'{ "id" : "chatcmpl-example", "choices" : [ { "index" : 0, "message" : { "role" : "assistant", "content" : "answer" } } ], "usage" : { "total_tokens" : 2 } }'


def _guarded_operation(endpoint, errors):
    """Build the guarded operation with default stream limits."""
    return create_guarded_http_operation(endpoint, errors, max_stream_event_bytes=1024, max_pending_stream_bytes=1024)


def _json_headers(*headers):
    """Return JSON content headers with optional provider metadata."""
    return ((b"content-type", b"application/json"), *headers)


def test_openai_chat_router_constructs_its_buffered_operation():
    """The Chat router constructs its typed buffered operation at runtime."""

    async def dispatch(_request):
        raise AssertionError("construction must not dispatch a request")

    router = create_openai_chat_router(checker=StaticChecker(), dispatch=dispatch)

    assert any(isinstance(route, APIRoute) and route.path == "/v1/chat/completions" for route in router.routes)


def test_buffered_request_preparation_preserves_the_complete_provider_request():
    """Projection selects text without normalizing provider bytes or metadata."""
    request = BufferedHttpRequest(
        method="POST",
        path="/v1/chat/completions",
        raw_path=b"/v1/chat/completions",
        query=b"opaque=%2Fvalue&opaque=second",
        headers=_json_headers((b"x-provider-opaque", b"first"), (b"x-provider-opaque", b"second")),
        body=_request_body(),
    )
    operation = _guarded_operation(CHAT_COMPLETIONS_ENDPOINT, OPENAI_ERROR_MAPPING)

    prepared = operation.prepare_request(request)

    inspection = operation.operation.input_projection(prepared)
    assert inspection.input_view.messages[0].content == "question"
    assert inspection.output_context is inspection.input_view.messages
    assert operation.forward_request(prepared) is request


@pytest_asyncio.fixture
async def proxy_harness():
    """Provide a proxy client, checker, and dispatched-request log."""
    checker = StaticChecker()
    dispatched = []

    async def dispatch(request):
        """Return deterministic Chat or catch-all provider responses."""
        dispatched.append(request)
        if request.path == "/v1/chat/completions":
            return BufferedHttpResponse(
                200,
                ((b"content-type", b"application/json"), (b"x-request-id", b"provider-chat-id")),
                _response_body(),
            )
        return BufferedHttpResponse(
            200,
            ((b"content-type", b"application/json"), (b"x-request-id", b"provider-models-id")),
            b'{"object":"list","data":[]}',
        )

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test")
    try:
        yield client, checker, dispatched
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_chat_passes_checks_without_rewriting_provider_http(proxy_harness):
    """Guarded Chat passes both checks without rewriting provider HTTP data."""
    client, checker, dispatched = proxy_harness
    request_body = _request_body()

    response = await client.post(
        "/v1/chat/completions?provider_option=opaque",
        content=request_body,
        headers={"content-type": "application/json", "x-provider-option": "preserve"},
    )

    assert response.status_code == 200
    assert response.content == _response_body()
    assert response.headers["x-request-id"] == "provider-chat-id"
    assert len(dispatched) == 1
    assert dispatched[0].body == request_body
    assert dispatched[0].query == b"provider_option=opaque"
    assert (b"x-provider-option", b"preserve") in dispatched[0].headers
    assert [call[0] for call in checker.calls] == ["input", "output"]
    assert checker.calls[0][1].text == "question"
    assert checker.calls[1][1].context[0].content == "question"
    assert checker.calls[1][1].text == "answer"


@pytest.mark.asyncio
async def test_openai_catchall_forwards_without_checking_content(proxy_harness):
    """Unbound provider routes bypass content inspection and preserve HTTP data."""
    client, checker, dispatched = proxy_harness

    response = await client.get("/v1/models?limit=10", headers={"x-provider-option": "preserve"})

    assert response.status_code == 200
    assert response.content == b'{"object":"list","data":[]}'
    assert response.headers["x-request-id"] == "provider-models-id"
    assert checker.calls == []
    assert dispatched[0].path == "/v1/models"
    assert dispatched[0].query == b"limit=10"


@pytest.mark.asyncio
async def test_future_chat_api_version_cannot_bypass_guarded_projection(proxy_harness):
    """A future Chat API route cannot escape the guarded operation boundary."""
    client, checker, dispatched = proxy_harness

    response = await client.post(
        "/v2/chat/completions",
        content=_request_body(),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    assert checker.calls == []
    assert dispatched == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("decision", "expected_type", "expected_code"),
    [
        (ContentBlocked("Request blocked.", "policy_rule"), "guardrails_violation", "content_blocked"),
        (ContentCheckFailed("internal checker detail"), "proxy_error", "guardrails_input_check_failed"),
    ],
)
async def test_input_guard_outcome_is_openai_shaped_and_prevents_dispatch(decision, expected_type, expected_code):
    """Stopped input produces an OpenAI error without provider dispatch."""
    checker = StaticChecker(input_decision=decision)
    dispatched = []

    async def dispatch(request):
        """Fail if a stopped input reaches provider dispatch."""
        dispatched.append(request)
        raise AssertionError("a stopped input must not be dispatched")

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions",
            content=_request_body(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == (400 if isinstance(decision, ContentBlocked) else 502)
    assert response.json()["error"]["type"] == expected_type
    assert response.json()["error"]["code"] == expected_code
    assert response.json()["error"]["param"] == ("policy_rule" if isinstance(decision, ContentBlocked) else None)
    assert "internal checker detail" not in response.text
    assert dispatched == []


@pytest.mark.asyncio
async def test_output_block_hides_provider_response_in_openai_error():
    """Blocked output hides the provider body and headers behind an OpenAI error."""
    checker = StaticChecker(output_decision=ContentBlocked("Response blocked."))
    provider_body = _response_body()

    async def dispatch(_request):
        """Return a provider response containing data that must not escape."""
        return BufferedHttpResponse(200, _json_headers((b"x-provider-secret", b"hidden")), provider_body)

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions",
            content=_request_body(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "content_blocked"
    assert provider_body not in response.content
    assert "x-provider-secret" not in response.headers


@pytest.mark.asyncio
async def test_guarded_request_asks_the_provider_for_identity_encoding(proxy_harness):
    """A client that accepts gzip still gets a response the proxy can inspect."""
    client, checker, dispatched = proxy_harness

    response = await client.post(
        "/v1/chat/completions",
        content=_request_body(),
        headers={"content-type": "application/json", "accept-encoding": "gzip, deflate, br"},
    )

    assert response.status_code == 200
    assert [value for key, value in dispatched[0].headers if key.lower() == b"accept-encoding"] == [b"identity"]
    assert [stage for stage, _check in checker.calls] == ["input", "output"]


@pytest.mark.asyncio
async def test_encoded_successful_response_is_not_inspected_or_relayed():
    """A provider that encodes anyway is rejected rather than relayed unchecked."""
    checker = StaticChecker()

    async def dispatch(_request):
        """Return a gzip-labelled response despite the identity request."""
        return BufferedHttpResponse(200, _json_headers((b"content-encoding", b"gzip")), b"\x1f\x8b")

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions", content=_request_body(), headers={"content-type": "application/json"}
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "unsupported_chat_completions_response_shape"
    assert [stage for stage, _check in checker.calls] == ["input"]


async def _relay_through_proxy(message, finish_reason="stop"):
    """Send one provider response message through the proxy and record its checks."""
    checker = StaticChecker(output_decision=ContentBlocked("Response blocked."))
    choice = {"index": 0, "finish_reason": finish_reason}
    if message is not None:
        choice["message"] = message
    provider_body = json.dumps({"id": "chatcmpl-example", "choices": [choice]}, separators=(",", ":")).encode()

    async def dispatch(_request):
        """Return the provider response under test."""
        return BufferedHttpResponse(200, _json_headers(), provider_body)

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions", content=_request_body(), headers={"content-type": "application/json"}
        )
    return response, provider_body, [stage for stage, _check in checker.calls]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "finish_reason"),
    [("", "length"), (None, "content_filter"), (None, "stop")],
)
async def test_response_without_text_is_relayed_without_output_check(content, finish_reason):
    """A validated response with no text skips output rails and is relayed unchanged."""
    response, provider_body, stages = await _relay_through_proxy(
        {"role": "assistant", "content": content}, finish_reason
    )

    assert response.status_code == 200
    assert response.content == provider_body
    assert stages == ["input"]


@pytest.mark.asyncio
async def test_response_with_text_is_still_output_checked():
    """Ordinary assistant text still goes through output rails."""
    response, provider_body, stages = await _relay_through_proxy({"role": "assistant", "content": "answer"})

    assert response.status_code == 400
    assert provider_body not in response.content
    assert stages == ["input", "output"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        None,
        {"role": "assistant"},
        {"role": "assistant", "content": None, "refusal": "untrusted model text"},
        {"role": "assistant", "content": None, "reasoning_content": "untrusted model text"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call", "type": "function"}]},
        {"role": "assistant", "content": None, "annotations": [{"type": "url_citation"}]},
    ],
)
async def test_response_without_text_cannot_skip_shape_validation(message):
    """Missing text never excuses content in another field or a missing message."""
    response, provider_body, stages = await _relay_through_proxy(message)

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "unsupported_chat_completions_response_shape"
    assert provider_body not in response.content
    assert stages == ["input"]


@pytest.mark.asyncio
async def test_unsupported_request_is_openai_shaped_and_not_dispatched():
    """Unsupported Chat shapes produce an OpenAI error before dispatch."""
    dispatched = []

    async def dispatch(request):
        """Fail if an unsupported request reaches provider dispatch."""
        dispatched.append(request)
        raise AssertionError("an unsupported request must not be dispatched")

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=StaticChecker(), dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "question"}], "stream": True},
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "unsupported_request"
    assert response.json()["error"]["code"] == "unsupported_chat_completions_shape"
    assert dispatched == []


@pytest.mark.asyncio
async def test_unsupported_success_response_is_hidden_in_openai_error():
    """Unsupported successful responses are hidden behind an OpenAI error."""
    provider_body = b'{"choices":[{"message":{"role":"assistant","content":"answer","tool_calls":[{"id":"call"}]}}]}'

    async def dispatch(_request):
        """Return an unsupported provider response with private metadata."""
        return BufferedHttpResponse(200, _json_headers((b"x-provider-secret", b"hidden")), provider_body)

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=StaticChecker(), dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions",
            content=_request_body(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "unsupported_chat_completions_response_shape"
    assert provider_body not in response.content
    assert "x-provider-secret" not in response.headers


@pytest.mark.asyncio
async def test_provider_error_response_is_preserved_without_output_check():
    """Provider error responses pass through without output inspection."""
    checker = StaticChecker()
    provider_body = b'{ "error" : { "message" : "rate limited", "type" : "provider_error" } }'

    async def dispatch(_request):
        """Return a provider-native error response."""
        return BufferedHttpResponse(
            429,
            ((b"content-type", b"application/json"), (b"x-request-id", b"provider-error-id")),
            provider_body,
        )

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions",
            content=_request_body(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == 429
    assert response.content == provider_body
    assert response.headers["x-request-id"] == "provider-error-id"
    assert [call[0] for call in checker.calls] == ["input"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("checker", "status_code", "code", "dispatches"),
    [
        (StaticChecker(input_decision=ContentAllowed("replacement")), 422, "request_content_not_replaceable", 0),
        (StaticChecker(output_decision=ContentAllowed("replacement")), 502, "response_content_not_replaceable", 1),
    ],
)
async def test_replacement_remains_explicitly_unsupported(checker, status_code, code, dispatches):
    """Replacement outcomes stay unsupported until buffered replacement lands."""
    dispatched = []

    async def dispatch(request):
        """Record dispatch and return a successful provider response."""
        dispatched.append(request)
        return BufferedHttpResponse(200, _json_headers(), _response_body())

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions",
            content=_request_body(),
            headers={"content-type": "application/json"},
        )

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert len(dispatched) == dispatches


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "headers", "status_code", "code"),
    [
        (b"not json", {"content-type": "application/json"}, 400, "invalid_json"),
        (_request_body(), {}, 415, "unsupported_media_type"),
        (
            _request_body(),
            {"content-type": "application/json", "content-encoding": "gzip"},
            415,
            "unsupported_content_encoding",
        ),
        (
            _request_body(),
            [("content-type", "application/json"), ("content-encoding", "gzip"), ("content-encoding", "identity")],
            415,
            "unsupported_content_encoding",
        ),
    ],
)
async def test_request_representation_failures_are_native_and_stop_before_dispatch(
    content,
    headers,
    status_code,
    code,
):
    """Invalid request representations produce native errors before dispatch."""
    dispatched = []

    async def dispatch(request):
        """Fail if an invalid representation reaches provider dispatch."""
        dispatched.append(request)
        raise AssertionError("an invalid guarded representation must not be dispatched")

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=StaticChecker(), dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post("/v1/chat/completions", content=content, headers=headers)

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert dispatched == []


def test_openai_error_preserves_provider_binding_failure_code():
    """Provider binding failures retain their stable code in OpenAI errors."""
    outcome = OperationProjectionFailed(
        InspectionStage.INPUT,
        UnsupportedGuardedPayload("Unsupported provider API revision.", "unsupported_provider_api_revision"),
    )

    response = render_openai_error(outcome)

    assert response.status_code == 422
    assert b'"code":"unsupported_provider_api_revision"' in response.body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stage", "body", "headers", "status", "code"),
    [
        ("request", b'{"messages":[]}', _json_headers(), 422, "example_request_shape"),
        ("request", b'["private-payload"]', _json_headers(), 422, "example_request_shape"),
        ("request", b'{"messages":[],"stream":true}', _json_headers(), 422, "example_request_shape"),
        ("request", b'{"private-payload":', _json_headers(), 400, "invalid_json"),
        ("request", _request_body(), ((b"content-type", b"text/plain"),), 415, "unsupported_media_type"),
        (
            "request",
            _request_body(),
            _json_headers((b"Content-Type", b"application/json")),
            415,
            "unsupported_media_type",
        ),
        ("request", _request_body(), _json_headers((b"Content-Type", b"text/plain")), 415, "unsupported_media_type"),
        (
            "request",
            _request_body(),
            ((b"Content-Type", b"text/plain"), *_json_headers()),
            415,
            "unsupported_media_type",
        ),
        ("response", b'{"choices":[]}', _json_headers(), 502, "example_response_shape"),
        ("response", b'["private-payload"]', _json_headers(), 502, "example_response_shape"),
        ("response", b'{"private-payload":', _json_headers(), 502, "example_response_shape"),
        ("response", b"private-payload", ((b"content-type", b"text/plain"),), 502, "example_response_shape"),
        (
            "response",
            _response_body(),
            _json_headers((b"Content-Type", b"application/json")),
            502,
            "example_response_shape",
        ),
        ("response", _response_body(), _json_headers((b"Content-Type", b"text/plain")), 502, "example_response_shape"),
        (
            "response",
            _response_body(),
            ((b"Content-Type", b"text/plain"), *_json_headers()),
            502,
            "example_response_shape",
        ),
        (
            "response",
            b"private-payload",
            _json_headers((b"content-encoding", b"gzip")),
            502,
            "example_response_shape",
        ),
        (
            "response",
            _response_body(),
            _json_headers((b"content-encoding", b"gzip"), (b"content-encoding", b"identity")),
            502,
            "example_response_shape",
        ),
    ],
)
async def test_endpoint_error_codes_control_guarded_http_failures(stage, body, headers, status, code):
    """Endpoint-specific shape codes survive the shared pipeline and safe renderer."""
    endpoint = replace(
        CHAT_COMPLETIONS_ENDPOINT,
        unsupported_request_code="example_request_shape",
        unsupported_response_code="example_response_shape",
    )
    checker = StaticChecker()
    dispatched = []

    async def dispatch(request):
        dispatched.append(request)
        assert stage == "response"
        return BufferedHttpResponse(200, headers, body)

    app = FastAPI()
    app.include_router(
        create_http_proxy_router(
            operations=(_guarded_operation(endpoint, OPENAI_ERROR_MAPPING),),
            checker=checker,
            dispatch=dispatch,
            render_outcome=OPENAI_ERROR_MAPPING.renderer,
        )
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            endpoint.route_path,
            content=body if stage == "request" else _request_body(),
            headers=headers if stage == "request" else _json_headers(),
        )
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "private-payload" not in response.text
    assert len(dispatched) == (stage == "response")
    assert [call[0] for call in checker.calls] == (["input"] if stage == "response" else [])


@pytest.mark.parametrize(
    ("location", "member", "accepted"),
    [
        ("root", "model", True),
        ("root", "metadata", True),
        ("root", "future_field", False),
        ("root", "Model", False),
        ("message", "future_field", False),
        ("message", "Content", False),
    ],
)
def test_openai_request_openapi_matches_default_object_policy(location, member, accepted):
    """Published request schemas retain opaque members and close unreviewed ones."""
    app = FastAPI()

    async def dispatch(_request):
        raise AssertionError("OpenAPI generation must not dispatch")

    app.include_router(create_openai_chat_router(checker=StaticChecker(), dispatch=dispatch))
    document = app.openapi()
    schema = document["paths"]["/v1/chat/completions"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    message_schema = schema["properties"]["messages"]["items"]
    assert schema["additionalProperties"] is False
    assert schema[EXTENSION]["unknown_fields"] == "forbid"
    assert message_schema["additionalProperties"] is False
    assert message_schema[EXTENSION]["unknown_fields"] == "configurable"
    assert message_schema[EXTENSION]["reject_case_aliases"] is True
    assert schema["properties"]["model"][EXTENSION]["classification"] == "opaque"

    payload = json.loads(_request_body())
    target = payload if location == "root" else payload["messages"][0]
    target[member] = {"arbitrary": [1, "opaque"]} if member == "metadata" else "value"
    assert Draft202012Validator(document).evolve(schema=schema).is_valid(payload) is accepted
    if accepted:
        CHAT_COMPLETIONS_ENDPOINT.guarded_request_model.validate_payload(payload)
    else:
        with pytest.raises(ValidationError):
            CHAT_COMPLETIONS_ENDPOINT.guarded_request_model.validate_payload(payload)


def test_openai_error_mapping_is_the_openapi_response_authority():
    """The runtime error mapping also supplies the OpenAPI response models."""
    app = FastAPI()

    async def dispatch(_request):
        """Fail if OpenAPI generation attempts provider dispatch."""
        raise AssertionError

    app.include_router(create_openai_chat_router(checker=StaticChecker(), dispatch=dispatch))
    operation = app.openapi()["paths"]["/v1/chat/completions"]["post"]

    assert operation["requestBody"]["required"] is True
    assert operation["requestBody"]["content"]["application/json"]["schema"]["title"] == (
        "ChatCompletionsGuardedRequest"
    )
    assert set(operation["responses"]) == {
        "200",
        *(str(response.status_code) for response in OPENAI_ERROR_MAPPING.responses),
    }
    for response in OPENAI_ERROR_MAPPING.responses:
        documented = operation["responses"][str(response.status_code)]
        assert documented["description"] == response.description
        assert documented["content"]["application/json"]["schema"]["$ref"].endswith(
            f"/{OpenAIProxyErrorResponse.__name__}"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "/proxy"])
@pytest.mark.parametrize(
    ("method", "path", "status_code", "code", "allowed"),
    [
        ("PUT", "/v1/chat/completions", 405, "method_not_allowed", "GET, POST"),
        ("POST", "/v1//chat/completions", 422, "non_canonical_path", None),
        ("POST", "/v1/%2e/chat/completions", 422, "non_canonical_path", None),
        ("GET", "/v1%5Cmodels", 400, "invalid_request_path", None),
        ("POST", "/health", 405, "method_not_allowed", "GET"),
    ],
)
async def test_route_rejections_use_native_errors_before_checking_or_dispatch(
    prefix, method, path, status_code, code, allowed
):
    """Render native route errors while keeping method metadata and stopping dispatch."""

    checker = StaticChecker()

    async def dispatch(_request):
        pytest.fail("a rejected route must not reach provider dispatch")

    app = FastAPI()
    app.include_router(
        create_openai_chat_router(checker=checker, dispatch=dispatch, reserved_routes={"/health": {"GET"}}),
        prefix=prefix,
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.request(
            method, prefix + path, content=_request_body(), headers={"content-type": "application/json"}
        )

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert response.headers.get("allow") == allowed
    assert checker.calls == []
    assert status_code in {response.status_code for response in OPENAI_ERROR_MAPPING.responses}


@pytest.mark.asyncio
@pytest.mark.parametrize(("status_code", "body"), [(200, b"{}"), (204, b"")])
async def test_success_without_guarded_chat_content_fails_provider_projection(status_code, body):
    """Keep successful-response applicability fail-closed in the Chat binding."""

    checker = StaticChecker()

    async def dispatch(_request):
        return BufferedHttpResponse(status_code, _json_headers((b"x-provider-secret", b"hidden")), body)

    app = FastAPI()
    app.include_router(create_openai_chat_router(checker=checker, dispatch=dispatch))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
        response = await client.post(
            "/v1/chat/completions", content=_request_body(), headers={"content-type": "application/json"}
        )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == "unsupported_chat_completions_response_shape"
    assert "x-provider-secret" not in response.headers
    assert [stage for stage, _check in checker.calls] == ["input"]


def _revision_bound_operation():
    """Bind the Chat endpoint to a required provider API revision header."""
    revision = ProviderApiRevisionBinding(
        accepted=ExactApiRevision("2026-09-25"),
        location=TransportLocation.HEADER,
        transport_name="provider-version",
    )
    endpoint = replace(CHAT_COMPLETIONS_ENDPOINT, api_revision=revision)
    return _guarded_operation(endpoint, OPENAI_ERROR_MAPPING)


def _chat_request(*headers):
    return BufferedHttpRequest(
        "POST", "/v1/chat/completions", b"/v1/chat/completions", b"", _json_headers(*headers), _request_body()
    )


def test_guarded_operation_requires_and_documents_the_bound_api_revision():
    """A revision binding is checked before guarded parsing and appears in the OpenAPI parameters."""
    operation = _revision_bound_operation()

    assert [parameter["name"] for parameter in operation.openapi_extra["parameters"]] == ["provider-version"]
    assert operation.prepare_request(_chat_request((b"provider-version", b"2026-09-25"))).inspection.input_view.subjects
    with pytest.raises(UnsupportedGuardedPayload) as rejected:
        operation.prepare_request(_chat_request((b"provider-version", b"2025-01-01")))
    assert rejected.value.code == "unsupported_provider_api_revision"


def test_provider_error_mapping_requires_unique_status_codes():
    response = ProviderErrorResponse(400, OpenAIProxyErrorResponse, "Bad request")
    with pytest.raises(ValueError, match="unique"):
        ProviderErrorMapping(render_openai_error, (response, response))


@pytest.mark.parametrize(
    ("kind", "status_code", "error_type"),
    [
        (HttpFailureKind.INVALID_CONTENT_LENGTH, 400, "invalid_request_error"),
        (HttpFailureKind.REQUEST_BODY_TOO_LARGE, 413, "request_too_large"),
        (HttpFailureKind.UPSTREAM_REQUEST_FAILED, 502, "proxy_error"),
        (HttpFailureKind.RESPONSE_BODY_TOO_LARGE, 502, "proxy_error"),
    ],
)
def test_http_failures_render_as_openai_errors(kind, status_code, error_type):
    """Transport failures render as OpenAI errors without the underlying exception text."""
    response = render_openai_error(HttpOperationFailed(kind, RuntimeError("internal detail")))

    body = json.loads(response.body)
    assert response.status_code == status_code
    assert body["error"]["type"] == error_type
    assert body["error"]["code"] == kind.value
    assert "internal detail" not in response.body.decode()


@pytest.mark.parametrize("policy_aware", [False, True])
def test_stream_dispatch_requires_an_endpoint_stream_binding(policy_aware):
    async def stream_dispatch(_request, _inspect_output=None):
        raise AssertionError("must not dispatch")

    with pytest.raises(ValueError, match="requires an endpoint stream binding"):
        create_guarded_http_operation(
            replace(CHAT_COMPLETIONS_ENDPOINT, stream=None),
            OPENAI_ERROR_MAPPING,
            stream_dispatch=None if policy_aware else stream_dispatch,
            policy_stream_dispatch=stream_dispatch if policy_aware else None,
            max_stream_event_bytes=1024,
            max_pending_stream_bytes=1024,
        )


@pytest.mark.asyncio
async def test_json_request_projection_owns_output_context():
    from nemoguardrails.server.experimental.provider.inspection import InspectionMessage, RequestInspection

    context = (InspectionMessage("user", "separate context"),)

    class Request(CHAT_COMPLETIONS_ENDPOINT.guarded_request_model):
        inspection_capabilities = frozenset({CheckKind.INPUT_TEXT})

        def project_request(self, payload):
            return RequestInspection(super().project_request(payload).input_view, context)

    endpoint = replace(CHAT_COMPLETIONS_ENDPOINT, guarded_request_model=Request)
    checker = StaticChecker()
    dispatched = []

    async def dispatch(request):
        dispatched.append(request.body)
        return BufferedHttpResponse(200, _json_headers(), _response_body())

    app = FastAPI()
    app.include_router(
        create_http_proxy_router(
            operations=(_guarded_operation(endpoint, OPENAI_ERROR_MAPPING),),
            checker=checker,
            dispatch=dispatch,
            render_outcome=render_openai_error,
        )
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions", content=_request_body(), headers={"content-type": "application/json"}
        )
    assert response.content == _response_body()
    assert dispatched == [_request_body()]
    assert checker.calls[0][1].text == "question"
    assert checker.calls[1][1].context == context


@pytest.mark.asyncio
async def test_json_provider_without_output_capability_rejects_before_dispatch():
    from nemoguardrails.server.experimental.provider.inspection import ContentInspectionNotApplicable

    class MetadataOnly(CHAT_COMPLETIONS_ENDPOINT.guarded_response_model):
        inspection_capabilities = frozenset()

        def project_response(self, payload):
            return ContentInspectionNotApplicable()

    async def dispatch(_request):
        pytest.fail("The configured output check is unsupported")

    endpoint = replace(CHAT_COMPLETIONS_ENDPOINT, guarded_response_model=MetadataOnly)
    checker = StaticChecker()
    app = FastAPI()
    app.include_router(
        create_http_proxy_router(
            operations=(_guarded_operation(endpoint, OPENAI_ERROR_MAPPING),),
            checker=checker,
            dispatch=dispatch,
            render_outcome=render_openai_error,
        )
    )
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/completions", content=_request_body(), headers={"content-type": "application/json"}
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_rail_types"
    assert checker.calls == []
