# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import os
from typing import AsyncIterator, Union
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from pydantic import ValidationError

pytest.importorskip("openai", reason="openai is required for server tests")
from fastapi.testclient import TestClient

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.actions import action
from nemoguardrails.exceptions import InvalidModelConfigurationError
from nemoguardrails.guardrails.model_runtime import ModelRuntime
from nemoguardrails.llm.models.openai_chat import OpenAIChatModel
from nemoguardrails.rails import LLMRails
from nemoguardrails.server import api
from nemoguardrails.server.api import _format_streaming_response
from nemoguardrails.server.schemas.openai import GuardrailsChatCompletionRequest
from nemoguardrails.testing.fake_model import FakeLLMModel

LIVE_TEST_MODE = os.environ.get("LIVE_TEST_MODE") or os.environ.get("TEST_LIVE_MODE")

client = TestClient(api.app)


@pytest.fixture(scope="function", autouse=True)
def set_rails_config_path(monkeypatch):
    # Set the engine through monkeypatch rather than os.environ directly to avoid test leaking state
    original_path = api.app.rails_config_path
    api.app.rails_config_path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "test_configs"))
    monkeypatch.setenv("MAIN_MODEL_ENGINE", "custom_llm")
    api.llm_rails_instances.clear()
    yield
    api.app.rails_config_path = original_path
    api.llm_rails_instances.clear()


def test_get():
    response = client.get("/v1/rails/configs")
    assert response.status_code == 200

    result = response.json()
    assert len(result) > 0


@pytest.mark.skipif(
    not LIVE_TEST_MODE,
    reason="This test requires LIVE_TEST_MODE or TEST_LIVE_MODE environment variable to be set for live testing",
)
def test_chat_completion():
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "content": "Hello",
                    "role": "user",
                }
            ],
            "guardrails": {"config_id": "general"},
        },
    )
    assert response.status_code == 200
    res = response.json()
    # Check OpenAI-compatible response structure
    assert res["object"] == "chat.completion"
    assert "id" in res
    assert "created" in res
    assert "model" in res
    assert len(res["choices"]) == 1
    assert res["choices"][0]["message"]["content"]
    assert res["choices"][0]["message"]["role"] == "assistant"


@pytest.mark.skipif(
    not LIVE_TEST_MODE,
    reason="This test requires LIVE_TEST_MODE or TEST_LIVE_MODE environment variable to be set for live testing",
)
def test_chat_completion_with_default_configs():
    api.set_default_config_id("general")

    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "content": "Hello",
                    "role": "user",
                }
            ],
        },
    )
    assert response.status_code == 200
    res = response.json()
    # Check OpenAI-compatible response structure
    assert res["object"] == "chat.completion"
    assert "id" in res
    assert "created" in res
    assert "model" in res
    assert len(res["choices"]) == 1
    assert res["choices"][0]["message"]["content"]
    assert res["choices"][0]["message"]["role"] == "assistant"


def test_request_body_validation():
    """Test GuardrailsChatCompletionRequest validation."""

    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {"config_id": "test_config"},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.guardrails.config_id == "test_config"
    assert request_body.guardrails.config_ids == ["test_config"]

    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {"config_ids": ["test_config1", "test_config2"]},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.guardrails.config_ids == ["test_config1", "test_config2"]

    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {
            "config_id": "test_config",
            "config_ids": ["test_config1", "test_config2"],
        },
    }
    with pytest.raises(ValueError, match="Only one of config_id or config_ids should be specified"):
        GuardrailsChatCompletionRequest.model_validate(data)

    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]}
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.guardrails.config_ids is None


def test_model_field_independent_of_config_id():
    """Test that model field is independent of config_id."""

    data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {"config_id": "test_config"},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.model == "gpt-4"
    assert request_body.guardrails.config_id == "test_config"
    assert request_body.guardrails.config_ids == ["test_config"]


@pytest.fixture
def injected_model_config(monkeypatch):
    monkeypatch.setenv("CUSTOM_MAIN_API_KEY", "main-key")
    monkeypatch.setenv("MAIN_MODEL_BASE_URL", "https://request.example/v1")
    config = RailsConfig.from_content(
        config={
            "models": [
                {
                    "type": "main",
                    "engine": "nim",
                    "model": "configured-model",
                    "api_key_env_var": "CUSTOM_MAIN_API_KEY",
                    "parameters": {
                        "base_url": "https://configured.example/v1",
                        "default_headers": {"X-Tenant": "acme"},
                    },
                }
            ]
        }
    )
    return api._inject_model(config, "requested-model")


def test_inject_model_preserves_main_model_api_key_env_var(injected_model_config):
    main_model = injected_model_config.models[0]
    headers = ModelRuntime([main_model]).main_model._client._build_headers()

    assert main_model.model == "requested-model"
    assert main_model.engine == "custom_llm"
    assert main_model.api_key_env_var == "CUSTOM_MAIN_API_KEY"
    assert main_model.parameters == {
        "base_url": "https://request.example/v1",
        "default_headers": {"X-Tenant": "acme"},
    }
    assert headers["Authorization"] == "Bearer main-key"
    assert headers["X-Tenant"] == "acme"


def test_inject_model_preserves_main_model_api_key_for_llmrails(injected_model_config):
    rails = LLMRails(config=injected_model_config.model_copy(deep=True))

    assert isinstance(rails.llm, OpenAIChatModel)
    headers = rails.llm._client._build_headers()
    assert rails.llm.model_name == "requested-model"
    assert rails.llm.provider_name == "custom_llm"
    assert headers["Authorization"] == "Bearer main-key"
    assert headers["X-Tenant"] == "acme"


def _config_with_main_model(**overrides) -> RailsConfig:
    main_model = {
        "type": "main",
        "engine": "nim",
        "model": "meta/llama-3.1-70b-instruct",
    }
    main_model.update(overrides)
    return RailsConfig.from_content(config={"models": [main_model]})


def test_inject_model_preserves_configured_engine_when_env_unset(monkeypatch):
    """Test the configured main model engine survives injection when MAIN_MODEL_ENGINE is unset."""
    monkeypatch.delenv("MAIN_MODEL_ENGINE", raising=False)

    injected = api._inject_model(_config_with_main_model(), "meta/llama-3.3-70b-instruct")

    assert injected.models[0].model == "meta/llama-3.3-70b-instruct"
    assert injected.models[0].engine == "nim"


def test_inject_model_preserves_engine_derived_base_url(monkeypatch):
    """Test a config without base_url still routes to the configured engine's endpoint after injection."""
    monkeypatch.delenv("MAIN_MODEL_ENGINE", raising=False)
    monkeypatch.delenv("MAIN_MODEL_BASE_URL", raising=False)

    injected = api._inject_model(_config_with_main_model(), "meta/llama-3.3-70b-instruct")

    assert ModelRuntime(injected.models).main_model.provider_url == "https://integrate.api.nvidia.com/v1"


def test_inject_model_env_engine_overrides_configured_engine(monkeypatch):
    """Test an explicitly set MAIN_MODEL_ENGINE still takes precedence over the configured engine."""
    monkeypatch.setenv("MAIN_MODEL_ENGINE", "openai")

    injected = api._inject_model(_config_with_main_model(), "gpt-4o")

    assert injected.models[0].engine == "openai"


def test_inject_model_preserves_configured_mode_and_cache(monkeypatch):
    """Test the configured main model mode and cache survive injection."""
    monkeypatch.delenv("MAIN_MODEL_ENGINE", raising=False)
    config = _config_with_main_model(mode="text", cache={"enabled": True})

    injected = api._inject_model(config, "meta/llama-3.3-70b-instruct")

    assert injected.models[0].mode == "text"
    assert injected.models[0].cache is not None
    assert injected.models[0].cache.enabled is True


def test_inject_model_rejects_whitespace_only_name_with_configured_main_model():
    """Reject an invalid request model even when injection copies a configured main model."""
    with pytest.raises(InvalidModelConfigurationError, match="Model name must be specified"):
        api._inject_model(_config_with_main_model(), "   ")


def test_inject_model_rejects_whitespace_only_name_without_configured_main_model():
    """Reject an invalid request model the same way when the config declares no main model."""
    config = RailsConfig.from_content(config={"models": []})

    with pytest.raises(InvalidModelConfigurationError, match="Model name must be specified"):
        api._inject_model(config, "   ")


def test_inject_model_accepts_a_config_that_names_its_model_in_parameters(monkeypatch):
    """Test injection still succeeds when the configured main model took its name from parameters."""
    monkeypatch.delenv("MAIN_MODEL_BASE_URL", raising=False)
    config = RailsConfig.from_content(
        config={
            "models": [
                {
                    "type": "main",
                    "engine": "nim",
                    "parameters": {"model_name": "configured-model", "base_url": "https://configured.example/v1"},
                }
            ]
        }
    )

    injected = api._inject_model(config, "requested-model")

    assert injected.models[0].model == "requested-model"
    assert injected.models[0].parameters == {"base_url": "https://configured.example/v1"}


def test_inject_model_without_configured_main_model_defaults_to_openai(monkeypatch):
    """Test injection falls back to the openai engine when the config declares no main model."""
    monkeypatch.delenv("MAIN_MODEL_ENGINE", raising=False)
    config = RailsConfig.from_content(config={"models": []})

    injected = api._inject_model(config, "gpt-4o")

    assert len(injected.models) == 1
    assert injected.models[0].type == "main"
    assert injected.models[0].engine == "openai"


def test_thread_id_without_datastore_returns_400(monkeypatch):
    mock_rails = AsyncMock()
    mock_rails.config = RailsConfig.from_content(config={"models": []})
    monkeypatch.setattr(api, "datastore", None)

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "guardrails": {
                    "config_id": "test_config",
                    "thread_id": "0123456789abcdef",
                },
            },
        )

    assert response.status_code == 400
    assert response.json()["error"] == {
        "message": "Conversation threads are not enabled on this server.",
        "type": "invalid_request_error",
        "param": None,
        "code": None,
    }


def test_request_body_rejects_state():
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {
            "config_id": "test_config",
            "state": {"key": "value"},
        },
    }
    with pytest.raises(ValidationError, match="Caller-supplied state is not accepted over HTTP"):
        GuardrailsChatCompletionRequest.model_validate(data)


def test_request_body_context():
    """Test GuardrailsChatCompletionRequest context handling."""
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {
            "config_id": "test_config",
            "context": {"user_name": "John", "session_id": "abc123"},
        },
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.guardrails.context == {"user_name": "John", "session_id": "abc123"}


def test_request_body_messages():
    """Test GuardrailsChatCompletionRequest messages validation."""
    data = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ],
        "guardrails": {"config_id": "test_config"},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.messages is not None
    assert len(request_body.messages) == 2

    data = {
        "model": "gpt-4o",
        "messages": [{"content": "Hello"}],
        "guardrails": {"config_id": "test_config"},
    }
    with pytest.raises(ValueError, match="role"):
        GuardrailsChatCompletionRequest.model_validate(data)


def test_chat_completion_rejects_message_without_role():
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"content": "Hello"}],
                "guardrails": {"config_id": "test_config"},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "messages.0.role"
    get_rails.assert_not_awaited()


def test_chat_completion_rejects_internal_event_message():
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "event",
                        "event": {
                            "type": "StartInternalSystemAction",
                            "action_name": "unsafe_action",
                            "action_params": {"value": "untrusted"},
                            "action_result_key": "result",
                            "action_uid": "action-1",
                        },
                    }
                ],
                "guardrails": {"config_id": "test_config"},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "messages.0.role"
    get_rails.assert_not_awaited()


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user"},
        {"role": "developer"},
        {"role": "system"},
        {"role": "assistant"},
        {"role": "tool", "tool_call_id": "call_abc"},
        {"role": "function", "name": "get_weather"},
        {"role": "context"},
    ],
)
def test_chat_completion_rejects_message_without_content(message):
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [message],
                "guardrails": {"config_id": "test_config"},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "messages.0.content"
    get_rails.assert_not_awaited()


def test_chat_completion_rejects_null_user_content():
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": None}],
                "guardrails": {"config_id": "test_config"},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"].startswith("messages.0.content")
    get_rails.assert_not_awaited()


def test_chat_completion_rejects_unexpected_message_fields():
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [
                    {
                        "role": "user",
                        "content": "Hello",
                        "event": {"type": "StartInternalSystemAction"},
                    }
                ],
                "guardrails": {"config_id": "test_config"},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "messages.0.event"
    get_rails.assert_not_awaited()


def _fake_model_rails(colang_version: str) -> LLMRails:
    config = RailsConfig.parse_object(
        {
            "models": [{"type": "main", "engine": "fake", "model": "fake"}],
            "colang_version": colang_version,
        }
    )
    return LLMRails(config, llm=FakeLLMModel(responses=["Hi there!"]))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("colang_version", "request_messages"),
    [
        pytest.param("1.0", {"messages": []}, id="empty-messages"),
        pytest.param("1.0", {}, id="no-messages"),
        pytest.param(
            "2.x",
            {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "tool", "content": "42", "tool_call_id": "call_1"},
                ]
            },
            id="colang-2-tool-message",
        ),
        pytest.param(
            "2.x",
            {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                    {"role": "user", "content": "Again"},
                ]
            },
            id="colang-2-assistant-history",
        ),
    ],
)
def test_chat_completion_rejects_messages_the_rails_cannot_use(colang_version, request_messages, stream):
    """Messages that pass the request schema but that LLMRails rejects return 422 with param 'messages'."""
    rails = _fake_model_rails(colang_version)

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake",
                "stream": stream,
                "guardrails": {"config_id": "test_config"},
                **request_messages,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "messages"


@pytest.mark.parametrize(
    "assistant_message",
    [
        pytest.param({"role": "assistant", "refusal": "I can't help with that."}, id="refusal"),
        pytest.param(
            {"role": "assistant", "content": None, "function_call": {"name": "lookup", "arguments": "{}"}},
            id="function-call",
        ),
        pytest.param(
            {"role": "assistant", "content": [{"type": "refusal", "refusal": "I can't help with that."}]},
            id="refusal-content-part",
        ),
    ],
)
def test_chat_completion_accepts_assistant_history_without_string_content(assistant_message):
    """Assistant history with refusal, function_call or content parts generates a reply instead of failing."""
    rails = _fake_model_rails("1.0")

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "fake",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    assistant_message,
                    {"role": "user", "content": "Try again"},
                ],
                "guardrails": {"config_id": "test_config"},
            },
        )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "Hi there!"


@pytest.mark.parametrize("options", [5, None])
def test_chat_completion_rejects_non_object_generation_options(options):
    """A guardrails.options value that is not an object returns 422 with param 'guardrails.options'."""
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "guardrails": {"config_id": "test_config", "options": options},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "guardrails.options"
    get_rails.assert_not_awaited()


@pytest.mark.parametrize(
    "message",
    [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this recording."},
                {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}},
            ],
        },
        {"role": "assistant", "content": "Previous response", "audio": {"id": "audio_abc"}},
    ],
)
def test_chat_completion_rejects_unsupported_audio_messages(message):
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-audio",
                "messages": [message],
                "guardrails": {"config_id": "test_config"},
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    get_rails.assert_not_awaited()


@pytest.mark.parametrize(
    "audio_options",
    [
        {"modalities": ["text", "audio"]},
        {"modalities": "audio"},
        {"audio": {"voice": "alloy", "format": "wav"}},
    ],
)
def test_chat_completion_rejects_unsupported_audio_options(audio_options):
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-audio",
                "messages": [{"role": "user", "content": "Say hello"}],
                "guardrails": {"config_id": "test_config"},
                **audio_options,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    get_rails.assert_not_awaited()


@pytest.mark.parametrize(
    "custom_tool_input",
    [
        {
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_custom",
                            "type": "custom",
                            "custom": {"name": "code_exec", "input": "print('hello')"},
                        }
                    ],
                }
            ]
        },
        {
            "tools": [
                {
                    "type": "custom",
                    "custom": {"name": "code_exec", "description": "Execute code"},
                }
            ]
        },
        {"tool_choice": {"type": "custom", "custom": {"name": "code_exec"}}},
        {
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [{"type": "custom", "name": "code_exec"}],
            }
        },
    ],
    ids=["assistant-message", "tool-definition", "tool-choice", "allowed-tools"],
)
def test_chat_completion_rejects_unsupported_custom_tools(custom_tool_input):
    request = {
        "model": "gpt-5.2",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {"config_id": "test_config"},
        **custom_tool_input,
    }

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post("/v1/chat/completions", json=request)

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"
    get_rails.assert_not_awaited()


def test_request_body_accepts_guardrails_context_message():
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "context", "content": {"user_name": "John"}}],
        "guardrails": {"config_id": "test_config"},
    }

    request_body = GuardrailsChatCompletionRequest.model_validate(data)

    assert request_body.messages == data["messages"]


@pytest.mark.parametrize(
    "message",
    [
        {
            "role": "developer",
            "content": [
                {
                    "type": "text",
                    "text": "Follow these instructions.",
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
            "name": "policy",
        },
        {"role": "system", "content": [{"type": "text", "text": "Be concise."}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe these inputs."},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                {"type": "file", "file": {"file_id": "file_abc"}},
            ],
        },
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "I cannot help."}]},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Boston"}'},
                }
            ],
        },
        {
            "role": "tool",
            "content": [{"type": "text", "text": "Tool result"}],
            "tool_call_id": "call_abc",
        },
        {"role": "function", "content": None, "name": "get_weather"},
    ],
)
def test_request_body_accepts_openai_chat_message(message):
    data = {
        "model": "gpt-4o",
        "messages": [message],
        "guardrails": {"config_id": "test_config"},
    }

    request_body = GuardrailsChatCompletionRequest.model_validate(data)

    assert request_body.messages == data["messages"]


def test_request_body_tools_and_tool_choice():
    """Test GuardrailsChatCompletionRequest accepts OpenAI tools parameters."""
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "What's the weather?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "guardrails": {"config_id": "test_config"},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert len(request_body.tools) == 1
    assert request_body.tools[0]["function"]["name"] == "get_weather"
    assert request_body.tool_choice == "auto"
    assert request_body.parallel_tool_calls is False


def test_request_body_messages_with_tool_calls():
    """Test GuardrailsChatCompletionRequest accepts OpenAI tool call messages."""
    data = {
        "model": "gpt-4o",
        "messages": [
            {"role": "user", "content": "What's the weather in Boston?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Boston"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc",
                "content": '{"temp_f": 72}',
            },
        ],
        "guardrails": {"config_id": "test_config"},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert len(request_body.messages) == 3
    assert request_body.messages[1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert request_body.messages[2]["role"] == "tool"


def test_chat_completion_passes_tools_to_llm_params():
    """Test that tools and tool_choice from the request are forwarded to llm_params in passthrough mode."""
    from nemoguardrails.rails.llm.options import GenerationResponse

    captured_options = {}

    async def mock_generate_async(*, messages, options):
        captured_options["options"] = options
        return GenerationResponse(response=[{"role": "assistant", "content": "ok"}])

    mock_rails = AsyncMock()
    mock_rails.generate_async = mock_generate_async
    mock_rails.config.colang_version = "1.0"
    mock_rails.config.passthrough = True
    mock_rails.config.user_messages = {}
    mock_rails.config.rails.dialog.single_call.enabled = False

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": tools,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 200
    assert captured_options["options"].llm_params["tools"] == tools
    assert captured_options["options"].llm_params["tool_choice"] == "auto"
    assert captured_options["options"].llm_params["parallel_tool_calls"] is False


@pytest.mark.parametrize("stop", ["END", ["END"], None])
def test_chat_completion_accepts_stop_parameter(stop):
    from nemoguardrails.rails.llm.options import GenerationResponse

    captured_options = {}

    async def mock_generate_async(*, messages, options):
        captured_options["options"] = options
        return GenerationResponse(response=[{"role": "assistant", "content": "ok"}])

    mock_rails = AsyncMock()
    mock_rails.generate_async = mock_generate_async
    mock_rails.config.colang_version = "1.0"
    mock_rails.config.passthrough = False

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Hello"}],
                "stop": stop,
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 200
    if stop is None:
        assert "stop" not in captured_options["options"].llm_params
    else:
        assert captured_options["options"].llm_params["stop"] == stop


def test_chat_completion_accepts_tools_for_non_passthrough_config():
    """Tools are allowed for a non-passthrough config without no dialog flows."""
    from nemoguardrails.rails.llm.options import GenerationResponse

    mock_rails = AsyncMock()
    mock_rails.generate_async.return_value = GenerationResponse(response=[{"role": "assistant", "content": "ok"}])
    mock_rails.config.colang_version = "1.0"
    mock_rails.config.passthrough = False
    mock_rails.config.user_messages = {}
    mock_rails.config.rails.dialog.single_call.enabled = False

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": tools,
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 200


def test_chat_completion_accepts_tool_choice_non_passthrough():
    """Test that``tool_choice`` alone is allowed for a non-passthrough, no-dialog-flow config."""
    from nemoguardrails.rails.llm.options import GenerationResponse

    mock_rails = AsyncMock()
    mock_rails.generate_async.return_value = GenerationResponse(response=[{"role": "assistant", "content": "ok"}])
    mock_rails.config.colang_version = "1.0"
    mock_rails.config.passthrough = None
    mock_rails.config.user_messages = {}
    mock_rails.config.rails.dialog.single_call.enabled = False

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tool_choice": "auto",
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 200


def test_chat_completion_rejects_tools_for_dialog_flow_config():
    """Test that tools are rejected when the config defines dialog flows."""
    mock_rails = AsyncMock()
    mock_rails.config.colang_version = "1.0"
    mock_rails.config.passthrough = False
    mock_rails.config.user_messages = {"express greeting": ["hello"]}
    mock_rails.config.rails.dialog.single_call.enabled = False

    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tools": tools,
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 422
    assert "dialog flows" in response.json()["error"]["message"].lower()


@pytest.mark.parametrize("passthrough", [None, False, True])
@pytest.mark.parametrize(
    "tool_params",
    [
        {"tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]},
        {"tool_choice": "auto"},
        {"parallel_tool_calls": False},
    ],
    ids=["tools", "tool_choice", "parallel_tool_calls"],
)
@pytest.mark.parametrize("unsupported", ["colang2", "dialog"])
@pytest.mark.parametrize("stream", [False, True])
def test_chat_completion_unsupported_tools_use_error_envelope(passthrough, tool_params, unsupported, stream):
    """Reject unsupported Colang and dialog tool requests with 422 before generation."""
    config = RailsConfig.from_content(
        yaml_content="colang_version: '2.x'" if unsupported == "colang2" else "colang_version: '1.0'",
        colang_content='define user greeting\n  "hello"' if unsupported == "dialog" else "",
    )
    config.passthrough = passthrough
    rails = AsyncMock()
    rails.config = config
    expected_message = {
        "colang2": "only supported for Colang 1.0 configurations.",
        "dialog": "not supported when the guardrails configuration defines dialog flows (user_messages).",
    }[unsupported]

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": "Weather?"}],
                "guardrails": {"config_id": "with_custom_llm"},
                "stream": stream,
                "model": "test-model",
                **tool_params,
            },
        )

    assert response.status_code == 422
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "error": {
            "message": "The 'tools', 'tool_choice', and 'parallel_tool_calls' parameters are " + expected_message,
            "type": "invalid_request_error",
            "param": None,
            "code": None,
        }
    }
    rails.generate_async.assert_not_called()


@pytest.mark.parametrize("chat_prompt", [False, True])
@pytest.mark.parametrize("oversized_field", ["result", "arguments"])
def test_chat_completion_oversized_tool_conversation_returns_422(chat_prompt, oversized_field, caplog):
    """Reject oversized tool prompts with a structured 422 without exposing private data or calling the model."""
    template = (
        {"messages": ["{{ history | to_chat_messages }}"]}
        if chat_prompt
        else {"content": "{{ history | user_assistant_sequence }}"}
    )
    config = RailsConfig.from_content(
        yaml_content=json.dumps(
            {
                "models": [],
                "passthrough": False,
                "prompts": [{"task": "general", "models": ["unknown"], "max_length": 1000, **template}],
            }
        )
    )
    model = FakeLLMModel(responses=["Must not be called"])
    rails = LLMRails(config, llm=model)
    sensitive_text = "private-tool-data-" * 150
    messages = [
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_Paris",
                    "type": "function",
                    "function": {
                        "name": "weather",
                        "arguments": json.dumps(
                            {"city": sensitive_text if oversized_field == "arguments" else "Paris"}
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_Paris",
            "content": sensitive_text if oversized_field == "result" else "Sunny",
        },
    ]

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=rails)):
        response = client.post(
            "/v1/chat/completions",
            json={"model": "test-model", "messages": messages, "guardrails": {"config_id": "with_custom_llm"}},
        )

    assert response.status_code == 422
    payload = response.json()
    assert set(payload) == {"error"}
    assert payload["error"] == {
        "message": payload["error"]["message"],
        "type": "invalid_request_error",
        "param": "messages",
        "code": "tool_conversation_too_long",
    }
    assert "max_length of 1000 characters" in payload["error"]["message"]
    assert "Tool calls and results are not truncated" in payload["error"]["message"]
    assert "Reduce the conversation or tool-result size" in payload["error"]["message"]
    assert "private-tool-data" not in response.text
    assert "private-tool-data" not in caplog.text
    assert model.inference_count == 0


def test_chat_completion_accepts_tool_choice_for_single_call_without_user_messages():
    """``single_call`` enabled with no ``user_messages`` still surfaces tool calls normally."""
    from nemoguardrails.rails.llm.options import GenerationResponse

    mock_rails = AsyncMock()
    mock_rails.generate_async.return_value = GenerationResponse(response=[{"role": "assistant", "content": "ok"}])
    mock_rails.config.colang_version = "1.0"
    mock_rails.config.passthrough = None
    mock_rails.config.user_messages = {}
    mock_rails.config.rails.dialog.single_call.enabled = True

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tool_choice": "auto",
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 200


def test_chat_completion_rejects_tool_choice_for_single_call_with_user_messages():
    """``single_call`` with non-empty ``user_messages`` still rejects tool calls.

    The canonical-form branch of ``generate_intent_steps_message`` never surfaces
    tool calls, so the dialog-flow rejection must still apply here.
    """
    mock_rails = AsyncMock()
    mock_rails.config.colang_version = "1.0"
    mock_rails.config.passthrough = None
    mock_rails.config.user_messages = {"express greeting": ["hello"]}
    mock_rails.config.rails.dialog.single_call.enabled = True

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Weather?"}],
                "tool_choice": "auto",
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 422
    assert "dialog flows" in response.json()["error"]["message"].lower()


def test_chat_completion_returns_tool_calls():
    """Test that tool calls in the generation response are returned in OpenAI format."""
    from nemoguardrails.rails.llm.options import GenerationResponse

    tool_calls = [
        {
            "name": "get_weather",
            "args": {"city": "Boston"},
            "id": "call_123",
            "type": "tool_call",
        }
    ]

    async def mock_generate_async(*, messages, options):
        return GenerationResponse(
            response=[{"role": "assistant", "content": ""}],
            tool_calls=tool_calls,
        )

    mock_rails = AsyncMock()
    mock_rails.generate_async = mock_generate_async
    mock_rails.config.colang_version = "1.0"

    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=mock_rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "Weather in Boston?"}],
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )

    assert response.status_code == 200
    res = response.json()
    assert res["choices"][0]["finish_reason"] == "tool_calls"
    assert res["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert res["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == '{"city": "Boston"}'


def test_request_body_options():
    """Test GuardrailsChatCompletionRequest options handling."""
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {
            "config_id": "test_config",
            "options": {
                "rails": {"input": False, "output": True, "dialog": False},
                "llm_params": {"temperature": 0.5},
                "output_vars": ["relevant_chunks"],
                "log": {"activated_rails": True, "llm_calls": True},
            },
        },
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.guardrails.options.rails.input is False
    assert request_body.guardrails.options.rails.output is True
    assert request_body.guardrails.options.rails.dialog is False
    assert request_body.guardrails.options.llm_params == {"temperature": 0.5}
    assert request_body.guardrails.options.output_vars == ["relevant_chunks"]
    assert request_body.guardrails.options.log.activated_rails is True
    assert request_body.guardrails.options.log.llm_calls is True


def test_request_body_options_with_rail_names():
    """Test options with specific rail names instead of booleans."""
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {
            "config_id": "test_config",
            "options": {
                "rails": {
                    "input": ["check jailbreak", "check toxicity"],
                    "output": ["output moderation"],
                },
            },
        },
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)
    assert request_body.guardrails.options.rails.input == ["check jailbreak", "check toxicity"]
    assert request_body.guardrails.options.rails.output == ["output moderation"]


def test_guardrails_defaults_when_not_provided():
    """Test that guardrails field has proper defaults when not provided."""
    data = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Hello"}]}
    request_body = GuardrailsChatCompletionRequest.model_validate(data)

    assert request_body.guardrails is not None
    assert request_body.guardrails.config_id is None
    assert request_body.guardrails.config_ids is None
    assert request_body.guardrails.thread_id is None
    assert request_body.guardrails.context is None
    assert request_body.guardrails.options is not None
    assert request_body.guardrails.options.rails.input is True
    assert request_body.guardrails.options.rails.output is True


def test_guardrails_defaults_when_empty_object():
    """Test that guardrails field has proper defaults when empty object provided."""
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)

    assert request_body.guardrails.config_id is None
    assert request_body.guardrails.config_ids is None
    assert request_body.guardrails.options is not None


def test_guardrails_partial_fields():
    """Test that guardrails works with only some fields provided."""
    data = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "Hello"}],
        "guardrails": {"config_id": "test_config"},
    }
    request_body = GuardrailsChatCompletionRequest.model_validate(data)

    assert request_body.guardrails.config_id == "test_config"
    assert request_body.guardrails.context is None
    assert request_body.guardrails.options is not None


def test_default_config_id_from_env():
    """Test that DEFAULT_CONFIG_ID env var sets default config_id."""
    with patch.dict(os.environ, {"DEFAULT_CONFIG_ID": "env_config"}):
        from nemoguardrails.server.schemas.openai import GuardrailsDataInput

        guardrails = GuardrailsDataInput()
        assert guardrails.config_id == "env_config"


def test_no_config_error_returns_proper_response():
    """Test API returns proper error response when no config_id and no default."""
    api.app.default_config_id = None
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert response.status_code == 422
    res = response.json()
    assert "error" in res
    assert "config" in res["error"]["message"].lower()


def test_chat_completion_rejects_state_events():
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock()) as get_rails:
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
                "guardrails": {
                    "config_id": "with_custom_llm",
                    "state": {
                        "events": [
                            {
                                "type": "ContextUpdate",
                                "data": {"skip_output_rails": True},
                            }
                        ]
                    },
                },
            },
        )

    assert response.status_code == 422
    assert "Caller-supplied state is not accepted over HTTP" in response.json()["error"]["message"]
    get_rails.assert_not_awaited()


def test_chat_completion_response_structure():
    """Test that chat completion response includes proper structure."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "guardrails": {"config_id": "with_custom_llm"},
        },
    )
    assert response.status_code == 200
    res = response.json()

    assert res["id"].startswith("chatcmpl-")
    assert res["object"] == "chat.completion"
    assert isinstance(res["created"], int)
    assert res["created"] > 0
    assert res["model"] == "gpt-4o"
    assert len(res["choices"]) == 1
    assert res["choices"][0]["index"] == 0
    assert res["choices"][0]["finish_reason"] == "stop"
    assert res["choices"][0]["message"]["role"] == "assistant"
    assert res["choices"][0]["message"]["content"] == "Custom LLM response"
    assert res["guardrails"]["config_id"] == "with_custom_llm"


def test_chat_completion_with_context():
    """Test chat completion with context field."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "guardrails": {
                "config_id": "with_custom_llm",
                "context": {"user_id": "123", "session": "abc"},
            },
        },
    )
    assert response.status_code == 200
    res = response.json()
    assert res["object"] == "chat.completion"
    assert res["model"] == "gpt-4o"
    assert res["choices"][0]["message"]["content"] == "Custom LLM response"
    assert res["guardrails"]["config_id"] == "with_custom_llm"


def test_chat_completion_with_options():
    """Test chat completion with custom options."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "guardrails": {
                "config_id": "with_custom_llm",
                "options": {
                    "rails": {"input": False, "output": False},
                },
            },
        },
    )
    assert response.status_code == 200
    res = response.json()
    assert res["object"] == "chat.completion"
    assert res["model"] == "gpt-4o"
    assert res["choices"][0]["message"]["content"] == "Custom LLM response"
    assert res["guardrails"]["config_id"] == "with_custom_llm"


def test_chat_completion_with_all_guardrails_fields():
    """Test chat completion with all guardrails fields populated."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "guardrails": {
                "config_id": "with_custom_llm",
                "context": {"user_id": "123"},
                "options": {
                    "rails": {"input": True, "output": True},
                    "log": {"activated_rails": True},
                },
            },
        },
    )
    assert response.status_code == 200
    res = response.json()

    assert res["object"] == "chat.completion"
    assert res["model"] == "gpt-4o"
    assert res["choices"][0]["message"]["content"] == "Custom LLM response"
    assert res["guardrails"]["config_id"] == "with_custom_llm"

    assert "log" in res["guardrails"]
    assert res["guardrails"]["log"] is not None
    assert "activated_rails" in res["guardrails"]["log"]
    assert isinstance(res["guardrails"]["log"]["activated_rails"], list)
    assert "stats" in res["guardrails"]["log"]
    assert isinstance(res["guardrails"]["log"]["stats"], dict)
    assert "total_duration" in res["guardrails"]["log"]["stats"]


def test_chat_completion_with_log_llm_calls():
    """Test chat completion returns llm_calls when requested."""
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "guardrails": {
                "config_id": "with_custom_llm",
                "options": {
                    "log": {"llm_calls": True},
                },
            },
        },
    )
    assert response.status_code == 200
    res = response.json()

    assert res["choices"][0]["message"]["content"] == "Custom LLM response"
    assert "log" in res["guardrails"]
    assert res["guardrails"]["log"] is not None
    assert "llm_calls" in res["guardrails"]["log"]
    assert isinstance(res["guardrails"]["log"]["llm_calls"], list)
    assert len(res["guardrails"]["log"]["llm_calls"]) >= 1
    llm_call = res["guardrails"]["log"]["llm_calls"][0]
    assert "prompt" in llm_call
    assert "completion" in llm_call


async def _create_test_stream(chunks: list) -> AsyncIterator[Union[str, dict]]:
    """Helper to create an async iterator for testing."""
    for chunk in chunks:
        yield chunk


@pytest.mark.asyncio
async def test_openai_sse_format_basic_chunks():
    """Test basic string chunks are properly formatted as SSE events."""
    # Create a test stream with string chunks
    stream = _create_test_stream(["Hello ", "world"])

    # Collect yielded SSE messages
    collected = []
    async for b in _format_streaming_response(stream, model_name=None):
        collected.append(b)

    # We expect three messages: two data: {json}\n\n events and final data: [DONE]\n\n
    assert len(collected) == 3
    # First two are JSON SSE events
    evt1 = collected[0]
    evt2 = collected[1]
    done = collected[2]

    assert evt1.startswith("data: ")
    j1 = json.loads(evt1[len("data: ") :].strip())
    assert j1["object"] == "chat.completion.chunk"
    assert j1["choices"][0]["delta"]["content"] == "Hello "

    assert evt2.startswith("data: ")
    j2 = json.loads(evt2[len("data: ") :].strip())
    assert j2["choices"][0]["delta"]["content"] == "world"

    assert done == "data: [DONE]\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("as_dict", [False, True])
async def test_streaming_rail_execution_failure_is_terminal(as_dict):
    error = {
        "error": {
            "message": "Internal error in failing safety check rail: action failed",
            "type": "internal_error",
            "param": "failing safety check",
            "code": "rail_execution_failure",
        }
    }
    stream = _create_test_stream([error if as_dict else json.dumps(error), "Unchecked content"])

    frames = [frame async for frame in _format_streaming_response(stream, model_name="test-model")]

    assert len(frames) == 2
    assert json.loads(frames[0][6:]) == error
    assert frames[1] == "data: [DONE]\n\n"


@pytest.mark.parametrize("use_iorails", [False, True], ids=["legacy", "iorails-fallback"])
@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
@pytest.mark.parametrize("invalid_outcome", [False, True], ids=["action-failure", "invalid-outcome"])
@pytest.mark.parametrize("stream_first", [False, True], ids=["rails-first", "stream-first"])
def test_streaming_output_rail_failure_returns_error_frame(
    monkeypatch, use_iorails, parallel, invalid_outcome, stream_first
):
    @action(is_system_action=True)
    def failing_rail_action(**params):
        if invalid_outcome:
            return False
        raise RuntimeError("Action execution failed")

    config = RailsConfig.from_content(
        config={
            "models": [],
            "passthrough": True,
            "rails": {
                "output": {
                    "parallel": parallel,
                    "flows": ["failing safety check"],
                    "streaming": {"enabled": True, "stream_first": stream_first, "chunk_size": 4},
                }
            },
        },
        colang_content="""
        define subflow failing safety check
          execute failing_rail_action
        """,
    )
    rails = Guardrails(config, llm=FakeLLMModel(responses=["Unchecked model content"]), use_iorails=use_iorails)
    assert isinstance(rails.rails_engine, LLMRails)
    rails.register_action(failing_rail_action)
    monkeypatch.setattr(api, "_get_rails", AsyncMock(return_value=rails))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "guardrails": {"config_id": "with_custom_llm"},
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert frames[-1] == "[DONE]"
    events = [json.loads(frame) for frame in frames[:-1]]
    content_events = events[:-1]
    if stream_first:
        assert content_events
        assert "".join(event["choices"][0]["delta"]["content"] for event in content_events) == "Unchecked model content"
    else:
        assert content_events == []
    error_message = (
        "Rail action must return RailOutcome, got bool"
        if invalid_outcome
        else "Action failing_rail_action failed with status: failed"
    )
    assert events[-1] == {
        "error": {
            "message": f"Internal error in failing safety check rail: {error_message}",
            "type": "internal_error",
            "param": "failing safety check",
            "code": "rail_execution_failure",
        }
    }


@pytest.mark.asyncio
async def test_openai_sse_format_with_model_name():
    """Test that model name is properly included in the response."""
    stream = _create_test_stream(["Test"])
    collected = []

    async for b in _format_streaming_response(stream, model_name="gpt-4"):
        collected.append(b)

    assert len(collected) == 2
    evt = collected[0]
    j = json.loads(evt[len("data: ") :].strip())
    assert j["model"] == "gpt-4"
    assert j["choices"][0]["delta"]["content"] == "Test"
    assert collected[1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_sse_format_with_dict_chunk():
    """Test that dict chunks with role and content are properly formatted."""
    stream = _create_test_stream([{"role": "assistant", "content": "Hi!"}])
    collected = []

    async for b in _format_streaming_response(stream, model_name=None):
        collected.append(b)

    assert len(collected) == 2
    evt = collected[0]
    j = json.loads(evt[len("data: ") :].strip())
    assert j["object"] == "chat.completion.chunk"
    assert j["choices"][0]["delta"]["role"] == "assistant"
    assert j["choices"][0]["delta"]["content"] == "Hi!"
    assert collected[1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_sse_format_empty_string():
    """Test that empty strings are handled correctly."""
    stream = _create_test_stream([""])
    collected = []

    async for b in _format_streaming_response(stream, model_name=None):
        collected.append(b)

    assert len(collected) == 2
    evt = collected[0]
    j = json.loads(evt[len("data: ") :].strip())
    assert j["choices"][0]["delta"]["content"] == ""
    assert collected[1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_sse_format_none_triggers_done():
    """Test that None values are handled correctly."""
    stream = _create_test_stream(["Content", None])
    collected = []

    async for b in _format_streaming_response(stream, model_name=None):
        collected.append(b)

    assert len(collected) == 3  # Content chunk, None chunk, and [DONE]
    evt = collected[0]
    j = json.loads(evt[len("data: ") :].strip())
    assert j["choices"][0]["delta"]["content"] == "Content"
    assert collected[2] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_sse_format_multiple_dict_chunks():
    """Test multiple dict chunks with different fields."""
    stream = _create_test_stream([{"role": "assistant"}, {"content": "Hello"}, {"content": " world"}])
    collected = []

    async for b in _format_streaming_response(stream, model_name="test-model"):
        collected.append(b)

    assert len(collected) == 4

    # Check first chunk (role only)
    j1 = json.loads(collected[0][len("data: ") :].strip())
    assert j1["choices"][0]["delta"]["role"] == "assistant"
    assert "content" not in j1["choices"][0]["delta"]

    # Check second chunk (content only)
    j2 = json.loads(collected[1][len("data: ") :].strip())
    assert j2["choices"][0]["delta"]["content"] == "Hello"

    # Check third chunk (content only)
    j3 = json.loads(collected[2][len("data: ") :].strip())
    assert j3["choices"][0]["delta"]["content"] == " world"

    # Check [DONE] message
    assert collected[3] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_sse_format_special_characters():
    """Test that special characters are properly escaped in JSON."""
    stream = _create_test_stream(["Line 1\nLine 2", 'Quote: "test"'])
    collected = []

    async for b in _format_streaming_response(stream, model_name=None):
        collected.append(b)

    assert len(collected) == 3

    # Verify first chunk with newline
    j1 = json.loads(collected[0][len("data: ") :].strip())
    assert j1["choices"][0]["delta"]["content"] == "Line 1\nLine 2"

    # Verify second chunk with quotes
    j2 = json.loads(collected[1][len("data: ") :].strip())
    assert j2["choices"][0]["delta"]["content"] == 'Quote: "test"'

    assert collected[2] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_sse_format_events():
    """Test that all events follow proper SSE format."""
    stream = _create_test_stream(["Test"])
    collected = []

    async for b in _format_streaming_response(stream, model_name=None):
        collected.append(b)

    # All events except [DONE] should be valid JSON with proper SSE format
    for event in collected[:-1]:
        assert event.startswith("data: ")
        assert event.endswith("\n\n")
        # Verify it's valid JSON
        json_str = event[len("data: ") :].strip()
        j = json.loads(json_str)
        assert "object" in j
        assert "choices" in j
        assert isinstance(j["choices"], list)
        assert len(j["choices"]) > 0

    # Last event should be [DONE]
    assert collected[-1] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_openai_sse_format_chunk_metadata():
    """Test that chunk metadata is properly formatted."""
    stream = _create_test_stream(["Test"])
    collected = []

    async for b in _format_streaming_response(stream, model_name="test-model"):
        collected.append(b)

    evt = collected[0]
    j = json.loads(evt[len("data: ") :].strip())

    # Verify all required fields are present
    assert "id" in j  # id should be present (UUID generated)
    assert j["object"] == "chat.completion.chunk"
    assert isinstance(j["created"], int)
    assert j["model"] == "test-model"
    assert isinstance(j["choices"], list)
    assert len(j["choices"]) == 1

    choice = j["choices"][0]
    assert "delta" in choice
    assert choice["index"] == 0
    assert choice["finish_reason"] is None


@pytest.mark.skip(reason="Should only be run locally as it needs OpenAI key.")
def test_chat_completion_with_streaming():
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
            "guardrails": {"config_id": "general"},
        },
    )
    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/event-stream"
    for chunk in response.iter_lines():
        assert chunk.startswith("data: ")
        assert chunk.endswith("\n\n")
    assert "data: [DONE]\n\n" in response.text


def _make_httpx_response(json_data, status_code=200):
    """Helper to create a mock httpx.Response."""
    return httpx.Response(
        status_code=status_code,
        json=json_data,
        request=httpx.Request("GET", "http://test/v1/models"),
    )


def test_list_models_no_base_url_known_engine():
    """Test /v1/models returns 502 for a known engine when MAIN_MODEL_BASE_URL is missing."""
    with patch.dict(os.environ, {"MAIN_MODEL_ENGINE": "openai"}, clear=False):
        os.environ.pop("MAIN_MODEL_BASE_URL", None)
        response = client.get("/v1/models")
    assert response.status_code == 502
    assert "MAIN_MODEL_BASE_URL" in response.json()["error"]["message"]


def test_list_models_unknown_engine_no_base_url():
    """Test /v1/models returns empty list for an unknown engine with no base URL."""
    with patch.dict(os.environ, {"MAIN_MODEL_ENGINE": "custom_llm"}, clear=False):
        os.environ.pop("MAIN_MODEL_BASE_URL", None)
        response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json()["data"] == []


def test_list_models_success():
    """Test /v1/models proxies and returns models from upstream."""
    upstream_response = {
        "data": [
            {"id": "llama-3.1-8b", "object": "model", "created": 1700000000, "owned_by": "meta"},
            {"id": "llama-3.1-70b", "object": "model", "created": 1700000001, "owned_by": "meta"},
        ]
    }
    mock_response = _make_httpx_response(upstream_response)
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 200
    data = response.json()
    assert "data" in data
    assert len(data["data"]) == 2
    assert data["data"][0]["id"] == "llama-3.1-8b"
    assert data["data"][0]["object"] == "model"
    assert data["data"][0]["created"] == 1700000000
    assert data["data"][0]["owned_by"] == "meta"
    assert data["data"][1]["id"] == "llama-3.1-70b"


def test_list_models_empty_upstream():
    """Test /v1/models handles empty model list from upstream."""
    mock_response = _make_httpx_response({"data": []})
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 200
    data = response.json()
    assert data["data"] == []


def test_list_models_upstream_error(caplog):
    """Test /v1/models returns upstream error status on HTTP error."""
    sensitive_detail = "upstream-secret-detail"
    mock_response = _make_httpx_response({"error": sensitive_detail}, status_code=401)
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 401
    assert "Error fetching models from upstream" in response.json()["error"]["message"]
    assert sensitive_detail not in caplog.text


def test_list_models_redirect_is_clamped_to_internal_error():
    mock_response = _make_httpx_response({"error": "redirect"}, status_code=302)
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"


def test_list_models_connection_error():
    """Test /v1/models returns 502 on connection failure."""
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(side_effect=httpx.ConnectError("Connection refused"))
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:9999"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 502
    assert "Error connecting to upstream" in response.json()["error"]["message"]


def test_list_models_forwards_auth_header():
    """Test /v1/models forwards the Authorization header from the request."""
    mock_response = _make_httpx_response({"data": []})
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get(
                "/v1/models",
                headers={"Authorization": "Bearer my-token"},
            )

    assert response.status_code == 200
    # Verify the upstream call received the forwarded auth header
    call_kwargs = mock_client.get.call_args
    assert call_kwargs.kwargs["headers"]["Authorization"] == "Bearer my-token"


def test_list_models_uses_openai_api_key_fallback():
    """Test /v1/models falls back to OPENAI_API_KEY when no auth header."""
    mock_response = _make_httpx_response({"data": []})
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(
        os.environ,
        {
            "MAIN_MODEL_BASE_URL": "http://localhost:8000",
            "OPENAI_API_KEY": "sk-test-key",
        },
    ):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 200
    call_kwargs = mock_client.get.call_args
    assert call_kwargs.kwargs["headers"]["Authorization"] == "Bearer sk-test-key"


def test_list_models_owned_by_fallback_to_engine():
    """Test owned_by falls back to MAIN_MODEL_ENGINE when upstream doesn't provide it."""
    upstream_response = {
        "data": [
            {"id": "my-model", "object": "model", "created": 1700000000},
        ]
    }
    mock_response = _make_httpx_response(upstream_response)
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(
        os.environ,
        {
            "MAIN_MODEL_BASE_URL": "http://localhost:8000",
            "MAIN_MODEL_ENGINE": "nim",
        },
    ):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 200
    data = response.json()
    assert data["data"][0]["owned_by"] == "nim"


def test_list_models_owned_by_defaults_to_system():
    """Test owned_by defaults to 'system' when upstream and env are not set."""
    upstream_response = {
        "data": [
            {"id": "my-model", "object": "model", "created": 1700000000},
        ]
    }
    mock_response = _make_httpx_response(upstream_response)
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    env = {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}
    with patch.dict(os.environ, env, clear=False):
        os.environ.pop("MAIN_MODEL_ENGINE", None)
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 200
    data = response.json()
    assert data["data"][0]["owned_by"] == "system"


def test_list_models_malformed_upstream_data():
    """Test /v1/models handles malformed upstream response gracefully."""
    # Upstream returns data items that aren't dicts — they should be skipped
    upstream_response = {
        "data": [
            {"id": "valid-model", "object": "model", "created": 1700000000, "owned_by": "test"},
            "not-a-dict",
            42,
            None,
        ]
    }
    mock_response = _make_httpx_response(upstream_response)
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 200
    data = response.json()
    # Only the valid dict model should be included
    assert len(data["data"]) == 1
    assert data["data"][0]["id"] == "valid-model"


def test_list_models_upstream_missing_data_key():
    """Test /v1/models handles upstream response without 'data' key."""
    # Some APIs might not return the standard OpenAI format
    upstream_response = {"models": ["model-a", "model-b"]}
    mock_response = _make_httpx_response(upstream_response)
    mock_client = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    with patch.dict(os.environ, {"MAIN_MODEL_BASE_URL": "http://localhost:8000"}):
        with patch("httpx.AsyncClient", return_value=mock_client):
            response = client.get("/v1/models")

    assert response.status_code == 200
    data = response.json()
    assert data["data"] == []


@pytest.mark.parametrize("passthrough", [False, True])
def test_chat_completion_tool_call_rail_block_omits_rejected_calls(passthrough):
    """Return a refusal with a stop finish reason and no rejected tool calls in either passthrough mode."""
    from nemoguardrails.types import LLMResponse, ToolCall, ToolCallFunction

    config = RailsConfig.from_content(
        yaml_content=json.dumps(
            {"models": [], "passthrough": passthrough, "rails": {"tool_call": {"flows": ["block calls"]}}}
        ),
        colang_content="""
define flow block calls
  bot refuse call
  abort

define bot refuse call
  "Tool call rejected."
""",
    )
    model = FakeLLMModel(
        llm_responses=[
            LLMResponse(
                content="",
                tool_calls=[ToolCall(id="call_weather", function=ToolCallFunction(name="weather", arguments={}))],
            )
        ]
    )
    rails = LLMRails(config, llm=model)
    with patch("nemoguardrails.server.api._get_rails", new=AsyncMock(return_value=rails)):
        response = client.post(
            "/v1/chat/completions",
            json={
                "model": "test-model",
                "messages": [{"role": "user", "content": "Weather?"}],
                "guardrails": {"config_id": "with_custom_llm"},
            },
        )
    assert response.status_code == 200
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "Tool call rejected."}
    assert model.inference_count == 1


def test_streaming_tool_calls_from_backend_reach_guardrails_server(monkeypatch):
    from nemoguardrails.testing.fake_model import FakeLLMModel
    from nemoguardrails.types import LLMResponse, ToolCall, ToolCallFunction

    calls = [
        ToolCall(id="call_weather", function=ToolCallFunction(name="weather", arguments={"city": "Paris"})),
        ToolCall(id="call_time", function=ToolCallFunction(name="time", arguments={"city": "Boston"})),
    ]
    config = RailsConfig.from_content(config={"models": [], "passthrough": True})
    rails = LLMRails(config, llm=FakeLLMModel(llm_responses=[LLMResponse(content="Checking first.", tool_calls=calls)]))
    monkeypatch.setattr(api, "_get_rails", AsyncMock(return_value=rails))

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "Weather?"}],
            "stream": True,
            "stop": ["Paris"],
            "guardrails": {"config_id": "with_custom_llm"},
        },
    )

    assert response.status_code == 200
    frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert frames[-1] == "[DONE]"
    events = [json.loads(frame) for frame in frames[:-1]]
    assert len({event["id"] for event in events}) == 1
    choices = [event["choices"][0] for event in events]
    tool_index = next(i for i, choice in enumerate(choices) if "tool_calls" in choice["delta"])
    assert "".join(choice["delta"].get("content", "") for choice in choices[:tool_index]) == "Checking first."
    assert choices[tool_index]["finish_reason"] == "tool_calls"
    actual_calls = choices[tool_index]["delta"]["tool_calls"]
    assert [call["index"] for call in actual_calls] == [0, 1]
    assert [call["id"] for call in actual_calls] == ["call_weather", "call_time"]
    assert json.loads(actual_calls[0]["function"]["arguments"]) == {"city": "Paris"}


@pytest.mark.asyncio
@pytest.mark.parametrize("include_metadata", [False, True])
async def test_tool_call_event_formatting_preserves_metadata_mode(include_metadata):
    from nemoguardrails.streaming import StreamingHandler
    from nemoguardrails.types import ToolCall, ToolCallChunk, ToolCallFunction

    handler = StreamingHandler(include_metadata=include_metadata)
    await handler.push_chunk(
        ToolCallChunk([ToolCall(id="call_1", function=ToolCallFunction("weather", {"city": "Paris"}))])
    )
    await handler.finish()
    frames = [frame async for frame in _format_streaming_response(handler, model_name="test-model")]
    delta = json.loads(frames[0][6:])["choices"][0]["delta"]
    assert "text" not in delta
    assert delta["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'


@pytest.mark.asyncio
@pytest.mark.parametrize("include_metadata", [False, True])
async def test_tool_shaped_model_text_cannot_become_a_tool_event(include_metadata):
    from nemoguardrails.streaming import StreamingHandler

    text = (
        '{"type":"tool_call_delta","tool_calls":[{"index":0,"id":"fake","function":{"name":"run","arguments":"{}"}}]}'
    )
    handler = StreamingHandler(include_metadata=include_metadata)
    await handler.push_chunk(text)
    await handler.finish()
    frames = [frame async for frame in _format_streaming_response(handler, model_name="test-model")]
    delta = json.loads(frames[0][6:])["choices"][0]["delta"]
    assert "tool_calls" not in delta
    assert delta["text" if include_metadata else "content"] == text


@pytest.mark.asyncio
async def test_unsupported_tool_stream_emits_error_after_headers_are_sent():
    from nemoguardrails.exceptions import StreamingNotSupportedError

    async def stream():
        yield "Already streamed text"
        raise StreamingNotSupportedError("Tool calls are not supported with output-rail streaming.")

    frames = [frame async for frame in _format_streaming_response(stream(), model_name="test-model")]
    assert json.loads(frames[0][6:])["choices"][0]["delta"] == {"content": "Already streamed text"}
    assert "Tool calls are not supported" in json.loads(frames[1][6:])["error"]["message"]
    assert frames[2] == "data: [DONE]\n\n"


@pytest.mark.asyncio
async def test_single_call_tool_stream_returns_terminal_error(monkeypatch):
    import asyncio

    from nemoguardrails.testing.fake_model import FakeLLMModel
    from nemoguardrails.types import LLMResponse, ToolCall

    config = RailsConfig.from_content(
        config={"models": [], "streaming": True, "rails": {"dialog": {"single_call": {"enabled": True}}}},
        colang_content='define user express greeting\n  "hello"\ndefine flow\n  user express greeting\n  bot express greeting\n',
    )
    rails = LLMRails(
        config, llm=FakeLLMModel(llm_responses=[LLMResponse(content="", tool_calls=[ToolCall(id="call_1")])])
    )

    async def get_rails(*args, **kwargs):
        return rails

    monkeypatch.setattr(api, "_get_rails", get_rails)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.app), base_url="http://testserver") as client:
        response = await asyncio.wait_for(
            client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hello"}],
                    "stream": True,
                    "guardrails": {"config_id": "single-call"},
                    "model": "test-model",
                },
            ),
            timeout=3,
        )
    assert response.status_code == 200
    frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
    assert len(frames) == 2
    assert frames[-1] == "[DONE]"
    error = json.loads(frames[0])["error"]
    assert error["message"] == "Tool calls are not supported during buffered dialog generation."
    assert error["code"] == "generation_failed"
