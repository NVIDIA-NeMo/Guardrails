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
from unittest.mock import ANY, AsyncMock, MagicMock

import pytest

from nemoguardrails.exceptions import (
    LLMAuthenticationError,
    LLMClientError,
    LLMRateLimitError,
    LLMResponseValidationError,
)
from nemoguardrails.llm.clients.base import HTTPResponse
from nemoguardrails.llm.clients.openai_compatible import OpenAICompatibleClient
from nemoguardrails.llm.models.openai_chat import OpenAIChatModel
from nemoguardrails.llm.openai_reasoning import is_openai_reasoning_model
from nemoguardrails.types import ChatMessage, LLMResponse, Role, ToolCall, ToolCallFunction
from tests.llm.clients._helpers import make_client, mock_httpx_post, stream_client


def _mock_client():
    client = MagicMock(spec=OpenAICompatibleClient)
    client.provider_name = "openai"
    client.provider_url = "https://api.openai.com/v1"
    return client


def _model(mock_client=None, model="gpt-4o", **kwargs):
    if mock_client is None:
        mock_client = _mock_client()
    return OpenAIChatModel(client=mock_client, model=model, **kwargs)


def _response(
    content="Hello",
    model="gpt-4o",
    finish_reason="stop",
    tool_calls=None,
    reasoning_content=None,
    usage=None,
    extra_fields=None,
    headers=None,
):
    message = {"content": content, "role": "assistant"}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if reasoning_content:
        message["reasoning_content"] = reasoning_content
    resp = {
        "id": "chatcmpl-123",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage:
        resp["usage"] = usage
    if extra_fields:
        resp.update(extra_fields)
    return HTTPResponse(body=resp, headers=headers or {}, status_code=200)


def _stream_chunks(deltas, model="gpt-4o", usage=None, headers=None):
    chunks = []
    hdrs = headers or {}
    for i, delta in enumerate(deltas):
        finish_reason = None
        if i == len(deltas) - 1:
            finish_reason = "stop"
        body = {
            "id": "chatcmpl-123",
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        chunks.append(HTTPResponse(body=body, headers=hdrs, status_code=200))
    if usage:
        chunks.append(
            HTTPResponse(
                body={"id": "chatcmpl-123", "model": model, "choices": [], "usage": usage},
                headers=hdrs,
                status_code=200,
            )
        )
    return chunks


class TestGenerate:
    @pytest.mark.asyncio
    async def test_text(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(
            return_value=_response(usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        )
        m = _model(mc)

        result = await m.generate_async("Hi")

        assert isinstance(result, LLMResponse)
        assert result.content == "Hello"
        assert result.model == "gpt-4o"
        assert result.finish_reason == "stop"
        assert result.usage.input_tokens == 10
        mc.chat_completion.assert_called_once_with("gpt-4o", ANY)

    @pytest.mark.asyncio
    async def test_model_stream_parameter_is_not_sent_on_generate(self):
        """Config parameters.stream stays off the non-streaming rail path."""
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, stream=True, stream_options={"include_usage": True}, temperature=0.2)

        await m.generate_async("Hi")

        _, kwargs = mc.chat_completion.call_args
        assert kwargs["temperature"] == 0.2
        assert "stream" not in kwargs
        assert "stream_options" not in kwargs

    @pytest.mark.asyncio
    async def test_tool_calls(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(
            return_value=_response(
                content="",
                tool_calls=[
                    {
                        "id": "call_abc",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    },
                ],
                finish_reason="tool_calls",
            )
        )
        m = _model(mc)

        result = await m.generate_async("Weather?")

        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].id == "call_abc"
        assert result.tool_calls[0].function.name == "get_weather"
        assert result.tool_calls[0].function.arguments == {"city": "Paris"}
        assert result.finish_reason == "tool_calls"

    @pytest.mark.asyncio
    async def test_reasoning(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response(content="42", reasoning_content="Let me think..."))
        m = _model(mc)

        result = await m.generate_async("What?")

        assert result.content == "42"
        assert result.reasoning == "Let me think..."

    @pytest.mark.asyncio
    async def test_cached_tokens(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(
            return_value=_response(
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_tokens_details": {"cached_tokens": 50},
                    "completion_tokens_details": {"reasoning_tokens": 5},
                }
            )
        )
        m = _model(mc)

        result = await m.generate_async("Hi")

        assert result.usage.cached_tokens == 50
        assert result.usage.reasoning_tokens == 5

    @pytest.mark.asyncio
    async def test_null_token_details(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(
            return_value=_response(
                usage={
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "total_tokens": 120,
                    "prompt_tokens_details": None,
                    "completion_tokens_details": None,
                }
            )
        )
        m = _model(mc)

        result = await m.generate_async("Hi")

        assert result.usage.cached_tokens is None
        assert result.usage.reasoning_tokens is None

    @pytest.mark.asyncio
    async def test_provider_metadata(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(
            return_value=_response(extra_fields={"system_fingerprint": "fp_abc", "service_tier": "default"})
        )
        m = _model(mc)

        result = await m.generate_async("Hi")

        assert result.provider_metadata is not None
        assert result.provider_metadata["system_fingerprint"] == "fp_abc"

    @pytest.mark.asyncio
    async def test_response_headers_in_metadata(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response(headers={"x-request-id": "req-abc"}))
        m = _model(mc)

        result = await m.generate_async("Hi")

        assert result.provider_metadata["response_headers"]["x-request-id"] == "req-abc"

    @pytest.mark.asyncio
    async def test_content_alongside_tool_calls(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(
            return_value=_response(
                content="Let me check.",
                tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "fn", "arguments": "{}"}}],
                finish_reason="tool_calls",
            )
        )
        m = _model(mc)

        result = await m.generate_async("Hi")

        assert result.content == "Let me check."
        assert result.tool_calls is not None


class TestStream:
    @pytest.mark.asyncio
    async def test_text(self):
        mc = _mock_client()

        async def mock_stream(*args, **kwargs):
            for c in _stream_chunks(
                [{"content": "Hello"}, {"content": " world"}],
                usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            ):
                yield c

        mc.stream_chat_completion = mock_stream
        m = _model(mc)

        results = []
        async for chunk in m.stream_async("Hi"):
            results.append(chunk)

        assert len(results) == 3
        assert results[0].delta_content == "Hello"
        assert results[1].delta_content == " world"
        assert results[2].usage.total_tokens == 7

    @pytest.mark.asyncio
    async def test_model_stream_parameter_does_not_disable_streaming(self):
        mc = _mock_client()
        captured = {}

        async def mock_stream(*args, **kwargs):
            captured.update(kwargs)
            yield HTTPResponse(
                body={
                    "id": "chatcmpl-123",
                    "model": "gpt-4o",
                    "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}],
                },
                headers={},
                status_code=200,
            )

        mc.stream_chat_completion = mock_stream
        m = _model(mc, stream=False, temperature=0.2)

        chunks = [chunk async for chunk in m.stream_async("Hi")]

        assert chunks[0].delta_content == "hi"
        assert captured["temperature"] == 0.2
        assert "stream" not in captured

    @pytest.mark.asyncio
    async def test_usage_on_final_content_chunk(self):
        mc = _mock_client()

        async def mock_stream(*args, **kwargs):
            yield HTTPResponse(
                body={
                    "id": "chatcmpl-123",
                    "model": "gpt-4o",
                    "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
                }
            )

        mc.stream_chat_completion = mock_stream
        m = _model(mc)

        results = [chunk async for chunk in m.stream_async("Hi")]

        assert len(results) == 1
        assert results[0].delta_content == "Hello"
        assert results[0].finish_reason == "stop"
        assert results[0].usage.input_tokens == 5
        assert results[0].usage.output_tokens == 1
        assert results[0].usage.total_tokens == 6

    @pytest.mark.asyncio
    @pytest.mark.parametrize("finish_reason", ["tool_calls", "stop", "length", "content_filter"])
    async def test_tool_call_accumulation(self, finish_reason):
        mc = _mock_client()

        async def mock_stream(*args, **kwargs):
            for c in [
                {
                    "id": "c",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": ""},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "c",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"city":"Paris"}'}}]},
                            "finish_reason": None,
                        }
                    ],
                },
                {"id": "c", "model": "gpt-4o", "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]},
            ]:
                yield HTTPResponse(body=c)

        mc.stream_chat_completion = mock_stream
        m = _model(mc)

        results = []
        async for chunk in m.stream_async("Weather?"):
            results.append(chunk)

        final = results[-1]
        assert final.finish_reason == finish_reason
        assert sum(bool(chunk.delta_tool_calls) for chunk in results) == 1
        assert len(final.delta_tool_calls) == 1
        assert final.delta_tool_calls[0].function.name == "get_weather"
        assert final.delta_tool_calls[0].function.arguments == {"city": "Paris"}

    @pytest.mark.asyncio
    async def test_parallel_tool_calls(self):
        mc = _mock_client()

        async def mock_stream(*args, **kwargs):
            for c in [
                {
                    "id": "c",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "c1",
                                        "type": "function",
                                        "function": {"name": "get_weather", "arguments": ""},
                                    },
                                    {
                                        "index": 1,
                                        "id": "c2",
                                        "type": "function",
                                        "function": {"name": "get_time", "arguments": ""},
                                    },
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "c",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": '{"city":"Paris"}'}},
                                    {"index": 1, "function": {"arguments": '{"city":"Paris"}'}},
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {"id": "c", "model": "gpt-4o", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            ]:
                yield HTTPResponse(body=c)

        mc.stream_chat_completion = mock_stream
        m = _model(mc)

        results = []
        async for chunk in m.stream_async("test"):
            results.append(chunk)

        tcs = results[-1].delta_tool_calls
        assert len(tcs) == 2
        assert tcs[0].function.name == "get_weather"
        assert tcs[1].function.name == "get_time"


class TestToolArgumentValidation:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize("finish_reason", ["tool_calls", "stop", "length", "content_filter"])
    @pytest.mark.parametrize(
        "arguments,expected",
        [
            ("{bad json", None),
            ('{"city":', None),
            ("[]", None),
            ("null", None),
            ('"text"', None),
            ("42", None),
            ("false", None),
            ("   ", None),
            (None, {}),
            ("", {}),
            ("{}", {}),
            ('{"city":"Paris"}', {"city": "Paris"}),
        ],
    )
    async def test_tool_argument_validation(self, stream, finish_reason, arguments, expected):
        mc = _mock_client()
        function = {"name": "fn"}
        if arguments is not None:
            function["arguments"] = arguments
        mc.chat_completion = AsyncMock(
            return_value=_response(
                tool_calls=[{"id": "c1", "type": "function", "function": function}],
                finish_reason=finish_reason,
            )
        )
        chunks = _stream_chunks(
            [
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "fn"},
                        }
                    ]
                },
                {"tool_calls": [{"index": 0, "function": {"arguments": arguments}}]} if arguments is not None else {},
                {},
            ]
        )
        chunks[-1].body["choices"][0]["finish_reason"] = finish_reason
        closed = False

        async def mock_stream(*args, **kwargs):
            nonlocal closed
            try:
                for chunk in chunks:
                    yield chunk
            finally:
                closed = True

        mc.stream_chat_completion = mock_stream
        m = _model(mc)
        results = []
        if expected is None:
            with pytest.raises(LLMResponseValidationError, match="valid JSON object") as exc_info:
                if stream:
                    async for chunk in m.stream_async("test"):
                        results.append(chunk)
                else:
                    await m.generate_async("test")
            assert exc_info.value.model_name == m.model_name
            assert exc_info.value.provider_name == m.provider_name
            assert exc_info.value.base_url == mc.provider_url
            assert all(chunk.delta_tool_calls is None and chunk.finish_reason is None for chunk in results)
        else:
            if stream:
                results = [chunk async for chunk in m.stream_async("test")]
                tool_calls = results[-1].delta_tool_calls
                actual_finish_reason = results[-1].finish_reason
            else:
                response = await m.generate_async("test")
                tool_calls = response.tool_calls
                actual_finish_reason = response.finish_reason
            assert tool_calls == [ToolCall(id="c1", function=ToolCallFunction(name="fn", arguments=expected))]
            assert actual_finish_reason == finish_reason
        if stream:
            assert closed

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "arguments,expected", [('{"city":"Paris"}', {"city": "Paris"}), ('{"city":', None), ("", {})]
    )
    async def test_tool_calls_at_eof_are_finalized_or_rejected(self, arguments, expected):
        client = _mock_client()
        closed = False

        async def stream(*args, **kwargs):
            nonlocal closed
            try:
                yield HTTPResponse(
                    body={
                        "id": "request-tools",
                        "model": "test-model",
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call-weather",
                                            "type": "function",
                                            "function": {"name": "get_weather", "arguments": arguments},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ],
                        "nvext": {"test": True},
                    },
                    headers={"x-request-id": "request-tools"},
                )
            finally:
                closed = True

        client.stream_chat_completion = stream
        model = _model(client)
        if expected is None:
            with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
                _ = [chunk async for chunk in model.stream_async("Weather?")]
        else:
            chunks = [chunk async for chunk in model.stream_async("Weather?")]
            assert sum(bool(chunk.delta_tool_calls) for chunk in chunks) == 1
            terminal = chunks[-1]
            assert terminal.finish_reason == "tool_calls"
            assert terminal.model == "test-model"
            assert terminal.request_id == "request-tools"
            assert terminal.delta_tool_calls == [
                ToolCall(id="call-weather", function=ToolCallFunction(name="get_weather", arguments=expected))
            ]
            assert terminal.provider_metadata["nvext"] == {"test": True}
            assert terminal.provider_metadata["response_headers"] == {"x-request-id": "request-tools"}
        assert closed


class TestParams:
    def test_default_parameters_are_available_without_allowing_reassignment(self):
        model = OpenAIChatModel(_mock_client(), "test-model", temperature=0.3, tools=[])
        assert dict(model.default_parameters) == {"temperature": 0.3, "tools": []}
        with pytest.raises(TypeError):
            model.default_parameters["temperature"] = 0.9
        assert model._prepare_params(None, {})["temperature"] == 0.3

    @pytest.mark.asyncio
    async def test_reasoning_model_strips_temperature(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="o3-mini")

        await m.generate_async("Hi", temperature=0.5, max_tokens=100)

        call = mc.chat_completion.call_args
        assert "temperature" not in call.kwargs
        # max_tokens is renamed to max_completion_tokens on reasoning models.
        assert "max_tokens" not in call.kwargs
        assert call.kwargs["max_completion_tokens"] == 100

    @pytest.mark.asyncio
    async def test_non_reasoning_keeps_temperature(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="gpt-4o")

        await m.generate_async("Hi", temperature=0.5)

        assert mc.chat_completion.call_args.kwargs["temperature"] == 0.5

    @pytest.mark.asyncio
    async def test_stop_passed_through(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc)

        await m.generate_async("Hi", stop=["END"])

        assert mc.chat_completion.call_args.kwargs["stop"] == ["END"]

    @pytest.mark.asyncio
    async def test_reasoning_model_strips_stop(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="o3-mini")

        await m.generate_async("Hi", stop=["END"], temperature=0.5)

        call = mc.chat_completion.call_args
        assert "stop" not in call.kwargs
        assert "temperature" not in call.kwargs

    @pytest.mark.asyncio
    async def test_reasoning_model_strips_default_stop(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="o3-mini", stop=["END"])

        await m.generate_async("Hi")

        assert "stop" not in mc.chat_completion.call_args.kwargs

    @pytest.mark.asyncio
    async def test_default_kwargs_merged(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, temperature=0.7)

        await m.generate_async("Hi")

        assert mc.chat_completion.call_args.kwargs["temperature"] == 0.7

    @pytest.mark.asyncio
    async def test_per_call_overrides_default(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, temperature=0.7)

        await m.generate_async("Hi", temperature=0.9)

        assert mc.chat_completion.call_args.kwargs["temperature"] == 0.9

    @pytest.mark.asyncio
    async def test_reasoning_model_renames_max_tokens(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="gpt-5-mini")

        await m.generate_async("Hi", max_tokens=1024)

        call = mc.chat_completion.call_args
        assert "max_tokens" not in call.kwargs
        assert call.kwargs["max_completion_tokens"] == 1024

    @pytest.mark.asyncio
    async def test_non_reasoning_keeps_max_tokens(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="gpt-4o")

        await m.generate_async("Hi", max_tokens=1024)

        call = mc.chat_completion.call_args
        assert call.kwargs["max_tokens"] == 1024
        assert "max_completion_tokens" not in call.kwargs

    @pytest.mark.asyncio
    async def test_reasoning_model_keeps_explicit_max_completion_tokens(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="o3-mini")

        await m.generate_async("Hi", max_tokens=1024, max_completion_tokens=512)

        call = mc.chat_completion.call_args
        # Explicit max_completion_tokens wins; max_tokens dropped.
        assert call.kwargs["max_completion_tokens"] == 512
        assert "max_tokens" not in call.kwargs

    @pytest.mark.asyncio
    async def test_reasoning_model_renames_default_max_tokens(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc, model="o3-mini", max_tokens=256)

        await m.generate_async("Hi")

        call = mc.chat_completion.call_args
        assert "max_tokens" not in call.kwargs
        assert call.kwargs["max_completion_tokens"] == 256


class TestIsReasoningModel:
    @pytest.mark.parametrize(
        "model_name",
        [
            "o1",
            "o1-mini",
            "o1-preview",
            "o1-2024-12-17",
            "o3",
            "o3-mini",
            "o3-mini-2025-01-31",
            "o4",
            "o4-mini",
            "gpt-5",
            "gpt-5-mini",
            "gpt-5-nano",
            "gpt-5.1",
            "gpt-5.4",
            "gpt-5.5",
            "gpt-6",
            "gpt-6-mini",
            "gpt-6.1",
            "O3-MINI",
            "GPT-5",
        ],
    )
    def test_reasoning_models(self, model_name):
        assert is_openai_reasoning_model(model_name) is True

    @pytest.mark.parametrize(
        "model_name",
        [
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4",
            "gpt-4-turbo",
            "gpt-3.5-turbo",
            "llama-3",
            "claude-3-opus",
            "o10-turbo",
            "o11",
            "o100",
            "o2",
            "oxford",
            "gpt-50",
            "gpt-5x",
            "gpt-500",
            "gpt-5-chat",
            "gpt-5-chat-latest",
        ],
    )
    def test_non_reasoning_models(self, model_name):
        assert is_openai_reasoning_model(model_name) is False


class TestMessageSerialization:
    @pytest.mark.asyncio
    async def test_string_prompt(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc)

        await m.generate_async("Hello")

        messages = mc.chat_completion.call_args[0][1]
        assert messages == [{"role": "user", "content": "Hello"}]

    @pytest.mark.asyncio
    async def test_chat_messages(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc)

        await m.generate_async(
            [
                ChatMessage(role=Role.SYSTEM, content="Be helpful."),
                ChatMessage(role=Role.USER, content="Hello"),
            ]
        )

        messages = mc.chat_completion.call_args[0][1]
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    @pytest.mark.asyncio
    async def test_tool_call_arguments_serialized_as_json_string(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc)

        await m.generate_async(
            [
                ChatMessage(role=Role.USER, content="Weather?"),
                ChatMessage(
                    role=Role.ASSISTANT,
                    content="",
                    tool_calls=[ToolCall(id="c1", function=ToolCallFunction(name="fn", arguments={"city": "Paris"}))],
                ),
                ChatMessage(role=Role.TOOL, content='{"temp": 22}', tool_call_id="c1"),
            ]
        )

        messages = mc.chat_completion.call_args[0][1]
        assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'
        assert messages[2]["role"] == "tool"
        assert messages[2]["tool_call_id"] == "c1"

    @pytest.mark.asyncio
    async def test_provider_metadata_not_sent(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=_response())
        m = _model(mc)

        msg = ChatMessage.from_dict({"role": "user", "content": "Hi", "extra_field": "x"})
        assert msg.provider_metadata == {"extra_field": "x"}

        await m.generate_async([msg])

        messages = mc.chat_completion.call_args[0][1]
        assert "provider_metadata" not in messages[0]
        assert "extra_field" not in messages[0]


class TestValidation:
    @pytest.mark.asyncio
    async def test_no_choices(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=HTTPResponse(body={"id": "c", "model": "gpt-4o"}))
        m = _model(mc)

        with pytest.raises(LLMResponseValidationError, match="choices"):
            await m.generate_async("Hi")

    @pytest.mark.asyncio
    async def test_empty_choices(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=HTTPResponse(body={"id": "c", "model": "gpt-4o", "choices": []}))
        m = _model(mc)

        with pytest.raises(LLMResponseValidationError, match="choices"):
            await m.generate_async("Hi")

    @pytest.mark.asyncio
    async def test_no_message(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(
            return_value=HTTPResponse(body={"id": "c", "model": "gpt-4o", "choices": [{"index": 0}]})
        )
        m = _model(mc)

        with pytest.raises(LLMResponseValidationError, match="message"):
            await m.generate_async("Hi")


class TestErrorEnrichment:
    @pytest.mark.asyncio
    async def test_model_enriches_client_errors_with_provider_and_model(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(side_effect=LLMClientError(401, "Unauthorized"))
        m = _model(mc, model="gpt-4o")

        with pytest.raises(LLMClientError) as exc_info:
            await m.generate_async("Hi")

        assert exc_info.value.model_name == "gpt-4o"
        assert exc_info.value.provider_name == "openai"
        assert exc_info.value.base_url == "https://api.openai.com/v1"

    @pytest.mark.asyncio
    async def test_model_enriches_stream_errors(self):
        mc = _mock_client()

        async def _failing_stream(*args, **kwargs):
            raise LLMClientError(503, "overloaded")
            yield  # pragma: no cover

        mc.stream_chat_completion = _failing_stream
        m = _model(mc, model="gpt-4o")

        with pytest.raises(LLMClientError) as exc_info:
            async for _ in m.stream_async("Hi"):
                pass

        assert exc_info.value.model_name == "gpt-4o"
        assert exc_info.value.provider_name == "openai"

    @pytest.mark.asyncio
    async def test_validation_error_enriched_with_context(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=HTTPResponse(body={"id": "x", "model": "gpt-4o"}))
        m = _model(mc, model="gpt-4o")

        with pytest.raises(LLMResponseValidationError) as exc_info:
            await m.generate_async("Hi")

        assert exc_info.value.model_name == "gpt-4o"
        assert exc_info.value.provider_name == "openai"
        assert exc_info.value.base_url == "https://api.openai.com/v1"

    @pytest.mark.asyncio
    async def test_http_error_enriched_through_real_client_path(self):
        client = make_client()
        mock_httpx_post(client, [(401, {"error": {"message": "Invalid key"}}, {})])
        m = OpenAIChatModel(client=client, model="gpt-4o")
        with pytest.raises(LLMAuthenticationError) as exc_info:
            await m.generate_async("hi")
        assert exc_info.value.provider_name == "openai"
        assert exc_info.value.base_url == "https://api.openai.com/v1"
        assert exc_info.value.model_name == "gpt-4o"

    @pytest.mark.asyncio
    async def test_http_error_enriched_with_nim_url_lookup(self):
        client = OpenAICompatibleClient(base_url="https://integrate.api.nvidia.com/v1", api_key="nvapi-x")
        mock_httpx_post(client, [(401, {"error": {"message": "Invalid key"}}, {})])
        m = OpenAIChatModel(client=client, model="llama")
        with pytest.raises(LLMAuthenticationError) as exc_info:
            await m.generate_async("hi")
        assert exc_info.value.provider_name == "nim"
        assert exc_info.value.base_url == "https://integrate.api.nvidia.com/v1"

    @pytest.mark.asyncio
    async def test_http_error_explicit_provider_override_wins(self):
        client = OpenAICompatibleClient(base_url="http://my-internal-nim.corp/v1", api_key="x")
        mock_httpx_post(client, [(401, {"error": {"message": "Invalid key"}}, {})])
        m = OpenAIChatModel(client=client, model="llama", provider_name="nim")
        with pytest.raises(LLMAuthenticationError) as exc_info:
            await m.generate_async("hi")
        assert exc_info.value.provider_name == "nim"
        assert exc_info.value.base_url == "http://my-internal-nim.corp/v1"

    @pytest.mark.asyncio
    async def test_mid_stream_error_enriched_through_real_client(self):
        client = stream_client(
            [
                'data: {"error": {"message": "err", "type": "rate_limit_error"}}',
                "",
            ]
        )
        m = OpenAIChatModel(client=client, model="gpt-4o")
        with pytest.raises(LLMRateLimitError) as exc_info:
            async for _ in m.stream_async("hi"):
                pass
        assert exc_info.value.provider_name == "openai"
        assert exc_info.value.base_url == "https://api.openai.com/v1"
        assert exc_info.value.model_name == "gpt-4o"

    @pytest.mark.asyncio
    async def test_validation_error_status_code_is_zero(self):
        mc = _mock_client()
        mc.chat_completion = AsyncMock(return_value=HTTPResponse(body={"id": "x", "model": "gpt-4o"}))
        m = _model(mc, model="gpt-4o")

        with pytest.raises(LLMResponseValidationError) as exc_info:
            await m.generate_async("Hi")

        assert exc_info.value.status_code == 0


class TestProperties:
    def test_model_name(self):
        m = _model(model="gpt-4o-mini")
        assert m.model_name == "gpt-4o-mini"

    def test_provider_name_url_lookup_openai(self):
        mc = _mock_client()
        mc.provider_url = "https://api.openai.com/v1"
        m = _model(mc)
        assert m.provider_name == "openai"

    def test_provider_name_url_lookup_nim(self):
        mc = _mock_client()
        mc.provider_url = "https://integrate.api.nvidia.com/v1"
        m = _model(mc)
        assert m.provider_name == "nim"

    def test_provider_name_explicit_override_wins(self):
        mc = _mock_client()
        mc.provider_url = "http://my-internal-nim.corp/v1"
        m = OpenAIChatModel(client=mc, model="gpt-4o", provider_name="nim")
        assert m.provider_name == "nim"

    def test_provider_name_unknown_url_defaults_to_openai(self):
        mc = _mock_client()
        mc.provider_url = "https://corp-gateway.example/v1"
        m = _model(mc)
        assert m.provider_name == "openai"

    def test_provider_url_delegated(self):
        mc = _mock_client()
        mc.provider_url = "https://example.com/v1"
        m = _model(mc)
        assert m.provider_url == "https://example.com/v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [None, "tool_calls", "stop", "length", "content_filter"])
@pytest.mark.parametrize("name", [None, "", "   ", "clock"])
async def test_streamed_calls_require_function_names(finish_reason, name):
    client = _mock_client()
    closed = False
    call = {"index": 0, "id": "call-clock"}
    if name is not None:
        call["function"] = {"name": name, "arguments": ""}

    async def stream(*args, **kwargs):
        nonlocal closed
        try:
            yield HTTPResponse(body={"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": None}]})
            if finish_reason is not None:
                yield HTTPResponse(body={"choices": [{"delta": {}, "finish_reason": finish_reason}]})
        finally:
            closed = True

    client.stream_chat_completion = stream
    model = _model(client)
    chunks = []
    if name and name.strip():
        chunks = [chunk async for chunk in model.stream_async("Clock?")]
        calls = [call for chunk in chunks for call in chunk.delta_tool_calls or []]
        assert calls == [ToolCall(id="call-clock", function=ToolCallFunction(name=name, arguments={}))]
        assert chunks[-1].finish_reason == (finish_reason or "tool_calls")
    else:
        with pytest.raises(LLMResponseValidationError, match="function name"):
            async for chunk in model.stream_async("Clock?"):
                chunks.append(chunk)
        assert all(not chunk.delta_tool_calls for chunk in chunks)
    assert closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "function",
    [None, {}, {"name": None}, {"name": ""}, {"name": "   "}, {"name": 7}],
    ids=["missing-function", "missing-name", "null-name", "empty-name", "blank-name", "non-string-name"],
)
async def test_buffered_function_calls_require_names(function):
    client = _mock_client()
    tool_call = {"id": "call-clock", "type": "function"}
    if function is not None:
        tool_call["function"] = {**function, "arguments": ""}
    client.chat_completion = AsyncMock(
        return_value=_response(content="", tool_calls=[tool_call], finish_reason="tool_calls")
    )
    model = _model(client)

    with pytest.raises(LLMResponseValidationError, match="function name") as caught:
        await model.generate_async("Clock?")

    assert caught.value.model_name == model.model_name
    assert caught.value.provider_name == model.provider_name
    assert caught.value.base_url == model.provider_url


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "arguments", [' {"query": "Paris"} ', '{"query":"東京"}', '{"amount":1e-1000}', "", "{broken", "[1]", "null"]
)
async def test_llm_call_preserves_request_tool_argument_strings(arguments, streaming):
    from nemoguardrails.llm.call import llm_call
    from nemoguardrails.streaming import StreamingHandler

    client = _mock_client()
    client.chat_completion = AsyncMock(return_value=_response())

    async def stream(*args, **kwargs):
        for chunk in _stream_chunks([{"content": "Hello"}]):
            yield chunk

    client.stream_chat_completion = MagicMock(side_effect=stream)
    history = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "old", "type": "function", "function": {"name": "search", "arguments": arguments}}],
        }
    ]
    await llm_call(_model(client), history, streaming_handler=StreamingHandler() if streaming else None)
    invocation = client.stream_chat_completion if streaming else client.chat_completion
    assert invocation.call_args.args[1] == history


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ["{broken", "[1]", "null"])
async def test_generated_arguments_still_require_json_object(arguments):
    client = _mock_client()
    client.chat_completion = AsyncMock(
        return_value=_response(
            tool_calls=[{"id": "new", "type": "function", "function": {"name": "search", "arguments": arguments}}]
        )
    )
    with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
        await _model(client).generate_async("next")


@pytest.mark.parametrize(
    "original,updated",
    [
        (' {"city": "Paris"} ', {"city": "Berlin"}),
        (' {"options": {"enabled": true}} ', {"options": {"enabled": 1}}),
        (' {"cities": ["Paris", "Berlin"]} ', {"cities": ["Paris", "London"]}),
    ],
)
def test_native_history_serialization_uses_edited_arguments(original, updated):
    message = ChatMessage.from_dict(
        {"role": "assistant", "tool_calls": [{"id": "old", "function": {"name": "weather", "arguments": original}}]},
        preserve_tool_arguments=True,
    )
    arguments = message.tool_calls[0].function.arguments
    arguments.clear()
    arguments.update(updated)

    sent = _model()._to_messages([message])

    assert sent[0]["tool_calls"][0]["function"]["arguments"] == json.dumps(updated)
    assert message.to_dict()["tool_calls"][0]["function"]["arguments"] == updated


@pytest.mark.parametrize("raw", ["{broken", '{"city":"Berlin"}', "null"])
def test_native_history_serialization_does_not_trust_stale_raw_metadata(raw):
    message = ChatMessage.from_assistant(
        "",
        tool_calls=[
            ToolCall(
                id="old", function=ToolCallFunction(name="weather", arguments={"city": "Paris"}, raw_arguments=raw)
            )
        ],
    )

    sent = _model()._to_messages([message])

    assert sent[0]["tool_calls"][0]["function"]["arguments"] == '{"city": "Paris"}'
