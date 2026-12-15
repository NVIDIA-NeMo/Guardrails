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
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

from nemoguardrails.exceptions import LLMCallException, LLMResponseValidationError
from nemoguardrails.integrations.langchain.llm_adapter import (
    LangChainFramework,
    LangChainLLMAdapter,
    _infer_provider_from_module,
    _langchain_chunk_to_llm_response_chunk,
    _langchain_response_to_llm_response,
)
from nemoguardrails.integrations.langchain.message_utils import (
    chatmessage_to_langchain_message,
    chatmessages_to_langchain_messages,
)
from nemoguardrails.llm.call import llm_call
from nemoguardrails.types import ChatMessage, LLMModel, LLMResponse, LLMResponseChunk, Role, ToolCall, ToolCallFunction


class MockOpenAILLM:
    __module__ = "langchain_openai.chat_models"


class MockAnthropicLLM:
    __module__ = "langchain_anthropic.chat_models"


class MockNVIDIALLM:
    __module__ = "langchain_nvidia_ai_endpoints.chat_models"


class MockCommunityOllama:
    __module__ = "langchain_community.chat_models.ollama"


class MockUnknownLLM:
    __module__ = "some_custom_package.models"


def test_infer_provider_openai():
    llm = MockOpenAILLM()
    provider = _infer_provider_from_module(llm)
    assert provider == "openai"


def test_infer_provider_anthropic():
    llm = MockAnthropicLLM()
    provider = _infer_provider_from_module(llm)
    assert provider == "anthropic"


def test_infer_provider_nvidia_ai_endpoints():
    llm = MockNVIDIALLM()
    provider = _infer_provider_from_module(llm)
    assert provider == "nvidia_ai_endpoints"


def test_infer_provider_community_ollama():
    llm = MockCommunityOllama()
    provider = _infer_provider_from_module(llm)
    assert provider == "ollama"


def test_infer_provider_unknown():
    llm = MockUnknownLLM()
    provider = _infer_provider_from_module(llm)
    assert provider is None


def test_infer_provider_checks_base_classes():
    class BaseOpenAI:
        __module__ = "langchain_openai.chat_models"

    class CustomWrapper(BaseOpenAI):
        __module__ = "my_custom_wrapper.llms"

    llm = CustomWrapper()
    provider = _infer_provider_from_module(llm)
    assert provider == "openai"


def test_infer_provider_multiple_inheritance():
    class BaseNVIDIA:
        __module__ = "langchain_nvidia_ai_endpoints.chat_models"

    class Mixin:
        __module__ = "some_mixin.utils"

    class MultipleInheritance(Mixin, BaseNVIDIA):
        __module__ = "custom_package.models"

    llm = MultipleInheritance()
    provider = _infer_provider_from_module(llm)
    assert provider == "nvidia_ai_endpoints"


def test_infer_provider_deeply_nested_inheritance():
    class Original:
        __module__ = "langchain_anthropic.chat_models"

    class Wrapper1(Original):
        __module__ = "wrapper1.models"

    class Wrapper2(Wrapper1):
        __module__ = "wrapper2.models"

    class Wrapper3(Wrapper2):
        __module__ = "wrapper3.models"

    llm = Wrapper3()
    provider = _infer_provider_from_module(llm)
    assert provider == "anthropic"


@pytest.mark.asyncio
@pytest.mark.parametrize("llm_params", [None, {}])
async def test_llm_call_stop_tokens_passed_without_llm_params(llm_params):
    mock_llm = MagicMock()
    mock_llm.model_name = "gpt-4"
    bound_llm = AsyncMock()
    bound_llm.ainvoke.return_value = AIMessage(content="response")
    mock_llm.bind.return_value = bound_llm

    wrapped = LangChainLLMAdapter(mock_llm)
    await llm_call(wrapped, "prompt", stop=["User:"], llm_params=llm_params)

    mock_llm.bind.assert_called_once_with(stop=["User:"])


@pytest.mark.asyncio
async def test_llm_call_exception_enrichment_with_model_and_provider():
    mock_llm = MockOpenAILLM()
    mock_llm.model_name = "gpt-4"
    mock_llm.ainvoke = AsyncMock(side_effect=ConnectionError("Connection refused"))

    wrapped = LangChainLLMAdapter(mock_llm)
    with pytest.raises(LLMCallException) as exc_info:
        await llm_call(wrapped, "test prompt")

    exc_str = str(exc_info.value)
    assert "gpt-4" in exc_str
    assert "provider=openai" in exc_str
    assert "Connection refused" in exc_str
    assert isinstance(exc_info.value.inner_exception, ConnectionError)


@pytest.mark.asyncio
async def test_llm_call_exception_without_provider():
    mock_llm = MockUnknownLLM()
    mock_llm.model_name = "custom-model"
    mock_llm.ainvoke = AsyncMock(side_effect=ValueError("Invalid request"))

    wrapped = LangChainLLMAdapter(mock_llm)
    with pytest.raises(LLMCallException) as exc_info:
        await llm_call(wrapped, "test prompt")

    exc_str = str(exc_info.value)
    assert "custom-model" in exc_str
    assert "Invalid request" in exc_str


@pytest.mark.asyncio
async def test_llm_call_kwargs_flow_through_to_generate():
    mock_llm = MagicMock()
    mock_llm.model_name = "gpt-4"
    bound_llm = AsyncMock()
    bound_llm.ainvoke.return_value = AIMessage(content="response")
    mock_llm.bind.return_value = bound_llm

    wrapped = LangChainLLMAdapter(mock_llm)
    await llm_call(wrapped, "prompt", llm_params={"temperature": 0.5, "max_tokens": 100})

    mock_llm.bind.assert_called_once_with(temperature=0.5, max_tokens=100)


class TestLangChainLLMAdapter:
    def test_raw_llm_property(self):
        mock_llm = MagicMock()
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.raw_llm is mock_llm

    def test_model_name_property(self):
        mock_llm = MagicMock()
        mock_llm.model_name = "gpt-4"
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.model_name == "gpt-4"

    def test_provider_name_property(self):
        mock_llm = MagicMock()
        mock_llm.__module__ = "langchain_openai.chat_models"
        type(mock_llm).__module__ = "langchain_openai.chat_models"
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.provider_name == "openai"

    def test_provider_url_from_base_url(self):
        mock_llm = MagicMock(spec=[])
        mock_llm.base_url = "https://api.openai.com/v1"
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.provider_url == "https://api.openai.com/v1"

    def test_provider_url_from_azure_endpoint(self):
        mock_llm = MagicMock(spec=[])
        mock_llm.azure_endpoint = "https://example.openai.azure.com"
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.provider_url == "https://example.openai.azure.com"

    def test_provider_url_from_server_url(self):
        mock_llm = MagicMock(spec=[])
        mock_llm.server_url = "https://triton.example.com:8000"
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.provider_url == "https://triton.example.com:8000"

    def test_provider_url_from_nested_client(self):
        mock_llm = MagicMock(spec=[])
        mock_llm.client = MagicMock()
        mock_llm.client.base_url = "https://custom.endpoint.com/v1"
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.provider_url == "https://custom.endpoint.com/v1"

    def test_provider_url_returns_none_when_not_available(self):
        mock_llm = MagicMock(spec=[])
        adapter = LangChainLLMAdapter(mock_llm)
        assert adapter.provider_url is None

    @pytest.mark.asyncio
    async def test_generate_with_string_prompt(self):
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="hello world")
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async("say hello")

        assert isinstance(result, LLMResponse)
        assert result.content == "hello world"
        mock_llm.ainvoke.assert_called_once_with("say hello")

    @pytest.mark.asyncio
    async def test_generate_with_chat_message_list(self):
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="hi there")
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async([ChatMessage.from_user("hello")])

        assert isinstance(result, LLMResponse)
        assert result.content == "hi there"
        mock_llm.ainvoke.assert_called_once()
        call_args = mock_llm.ainvoke.call_args
        assert len(call_args[0][0]) == 1

    @pytest.mark.asyncio
    async def test_generate_returns_llm_response_with_reasoning(self):
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content="response",
            additional_kwargs={"reasoning_content": "thinking"},
            response_metadata={"model": "gpt-4"},
        )
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async("prompt")

        assert isinstance(result, LLMResponse)
        assert result.content == "response"
        assert result.reasoning == "thinking"
        assert result.model == "gpt-4"

    @pytest.mark.asyncio
    async def test_generate_maps_tool_calls(self):
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(
            content="",
            tool_calls=[
                {"name": "search", "args": {"q": "weather"}, "id": "tc_1", "type": "tool_call"},
            ],
        )
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async("prompt")

        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        assert isinstance(result.tool_calls[0], ToolCall)
        assert result.tool_calls[0].function.name == "search"
        assert result.tool_calls[0].function.arguments == {"q": "weather"}
        assert result.tool_calls[0].id == "tc_1"
        assert result.tool_calls[0].type == "function"

    @pytest.mark.asyncio
    async def test_generate_maps_usage_metadata(self):
        mock_llm = AsyncMock()
        response = AIMessage(content="ok")
        response.usage_metadata = {"total_tokens": 100, "input_tokens": 60, "output_tokens": 40}
        mock_llm.ainvoke.return_value = response
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async("prompt")

        assert result.usage is not None
        assert result.usage.total_tokens == 100
        assert result.usage.input_tokens == 60
        assert result.usage.output_tokens == 40

    @pytest.mark.asyncio
    async def test_stream_yields_llm_response_chunks(self):
        mock_llm = MagicMock()
        chunks = [
            MagicMock(content="hel", response_metadata=None, usage_metadata=None, generation_info=None),
            MagicMock(content="lo", response_metadata=None, usage_metadata=None, generation_info=None),
        ]

        async def mock_astream(*args, **kwargs):
            for c in chunks:
                yield c

        mock_llm.astream = mock_astream
        adapter = LangChainLLMAdapter(mock_llm)

        results = []
        async for chunk in adapter.stream_async("say hello"):
            results.append(chunk)

        assert len(results) == 2
        assert all(isinstance(r, LLMResponseChunk) for r in results)
        assert results[0].delta_content == "hel"
        assert results[1].delta_content == "lo"

    @pytest.mark.asyncio
    async def test_stream_finalizes_tool_calls_on_responses_api_completed(self):
        # Responses-API streaming closes a tool-call turn with status "completed"
        # (-> finish_reason "stop"), not "tool_calls". The terminal chunk must
        # still finalize the accumulated fragments and report "tool_calls".
        chunks = [
            AIMessageChunk(
                content="",
                tool_call_chunks=[{"name": "search", "args": '{"q": "wea', "id": "tc_1", "index": 0}],
            ),
            AIMessageChunk(
                content="",
                tool_call_chunks=[{"name": None, "args": 'ther"}', "id": None, "index": 0}],
            ),
            AIMessageChunk(content="", response_metadata={"status": "completed", "id": "resp_x"}),
        ]

        async def mock_astream(*args, **kwargs):
            for c in chunks:
                yield c

        mock_llm = MagicMock()
        mock_llm.astream = mock_astream
        adapter = LangChainLLMAdapter(mock_llm)

        results = [chunk async for chunk in adapter.stream_async("find weather")]

        terminal = results[-1]
        assert terminal.finish_reason == "tool_calls"
        assert terminal.delta_tool_calls is not None
        assert len(terminal.delta_tool_calls) == 1
        assert terminal.delta_tool_calls[0].function.name == "search"
        assert terminal.delta_tool_calls[0].function.arguments == {"q": "weather"}

    @pytest.mark.asyncio
    async def test_stream_truncated_tool_call_fails_validation(self):
        # Incomplete generated arguments must not silently disappear at a token limit.
        chunks = [
            AIMessageChunk(
                content="",
                tool_call_chunks=[{"name": "search", "args": '{"q": "wea', "id": "tc_1", "index": 0}],
            ),
            AIMessageChunk(content="", response_metadata={"finish_reason": "length"}),
        ]

        async def mock_astream(*args, **kwargs):
            for c in chunks:
                yield c

        mock_llm = MagicMock()
        mock_llm.astream = mock_astream
        adapter = LangChainLLMAdapter(mock_llm)

        with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
            _ = [chunk async for chunk in adapter.stream_async("find weather")]

    @pytest.mark.asyncio
    async def test_generate_passes_kwargs_via_bind(self):
        mock_llm = MagicMock()
        bound_llm = AsyncMock()
        bound_llm.ainvoke.return_value = AIMessage(content="bound response")
        mock_llm.bind.return_value = bound_llm
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async("prompt", temperature=0.5, max_tokens=100)

        mock_llm.bind.assert_called_once_with(temperature=0.5, max_tokens=100)
        bound_llm.ainvoke.assert_called_once_with("prompt")
        assert result.content == "bound response"

    @pytest.mark.asyncio
    async def test_generate_no_kwargs_skips_bind(self):
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = AIMessage(content="direct response")
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async("prompt")

        mock_llm.bind.assert_not_called()
        assert result.content == "direct response"

    @pytest.mark.asyncio
    async def test_generate_filters_reasoning_model_params(self):
        mock_llm = MagicMock()
        mock_llm.model_name = "o1-preview"
        bound_llm = AsyncMock()
        bound_llm.ainvoke.return_value = AIMessage(content="reasoning response")
        mock_llm.bind.return_value = bound_llm
        adapter = LangChainLLMAdapter(mock_llm)

        result = await adapter.generate_async("prompt", temperature=0.5, max_tokens=100)

        mock_llm.bind.assert_called_once_with(max_tokens=100)
        assert result.content == "reasoning response"

    @pytest.mark.asyncio
    async def test_generate_drops_stop_for_reasoning_model(self):
        mock_llm = AsyncMock()
        mock_llm.model_name = "gpt-5-mini"
        mock_llm.ainvoke.return_value = AIMessage(content="ok")
        adapter = LangChainLLMAdapter(mock_llm)

        await adapter.generate_async("prompt", stop=["User:"])

        mock_llm.bind.assert_not_called()
        _, kwargs = mock_llm.ainvoke.call_args
        assert "stop" not in kwargs

    @pytest.mark.asyncio
    async def test_stream_drops_stop_for_reasoning_model(self):
        mock_llm = MagicMock()
        mock_llm.model_name = "gpt-5-mini"
        astream_kwargs = {}

        async def mock_astream(*args, **kwargs):
            astream_kwargs.update(kwargs)
            for c in [MagicMock(content="ok", response_metadata=None, usage_metadata=None, generation_info=None)]:
                yield c

        mock_llm.astream = mock_astream
        adapter = LangChainLLMAdapter(mock_llm)

        async for _ in adapter.stream_async("prompt", stop=["User:"]):
            pass

        mock_llm.bind.assert_not_called()
        assert "stop" not in astream_kwargs

    def test_satisfies_llm_model_protocol(self):
        mock_llm = MagicMock()
        mock_llm.model_name = "test"
        adapter = LangChainLLMAdapter(mock_llm)
        assert isinstance(adapter, LLMModel)


class TestLangChainFramework:
    def test_framework_creates_model(self):
        framework = LangChainFramework()

        mock_raw_llm = MagicMock()
        with patch(
            "nemoguardrails.integrations.langchain.langchain_initializer.init_langchain_model",
            return_value=mock_raw_llm,
        ) as mock_init:
            model = framework.create_model(
                model_name="gpt-4",
                provider_name="openai",
                model_kwargs={"mode": "chat", "temperature": 0.5},
            )

        assert isinstance(model, LangChainLLMAdapter)
        assert model.raw_llm is mock_raw_llm
        mock_init.assert_called_once_with(
            model_name="gpt-4",
            provider_name="openai",
            mode="chat",
            kwargs={"temperature": 0.5},
        )


class TestPrepareCallParams:
    def _make_adapter(self, model_name):
        mock_llm = MagicMock()
        mock_llm.model_name = model_name
        return LangChainLLMAdapter(mock_llm)

    @pytest.mark.parametrize(
        "model,stop,kwargs,expected",
        [
            # non-reasoning models: stop and temperature both pass through
            ("gpt-4", None, {"temperature": 0.5, "max_tokens": 100}, {"temperature": 0.5, "max_tokens": 100}),
            ("gpt-4o", ["User:"], {"temperature": 0.7}, {"temperature": 0.7, "stop": ["User:"]}),
            ("gpt-4o-mini", ["User:"], {}, {"stop": ["User:"]}),
            ("gpt-5-chat", ["User:"], {"temperature": 0.5}, {"temperature": 0.5, "stop": ["User:"]}),
            # reasoning models: both temperature and stop stripped
            ("o1-preview", ["User:"], {"temperature": 0.001, "max_tokens": 100}, {"max_tokens": 100}),
            ("o1-mini", ["User:"], {"temperature": 0.5}, {}),
            ("o3", None, {"temperature": 0.001, "max_tokens": 200}, {"max_tokens": 200}),
            ("o3-mini", ["User:"], {"temperature": 0.1}, {}),
            ("gpt-5", ["User:"], {"temperature": 0.001}, {}),
            ("gpt-5-mini", ["User:"], {"temperature": 0.5, "max_tokens": 100}, {"max_tokens": 100}),
            ("gpt-5-nano", ["User:"], {}, {}),
            ("o4-mini", ["User:"], {"temperature": 0.5, "max_tokens": 100}, {"max_tokens": 100}),
            ("o4-mini-2025-04-16", ["User:"], {"temperature": 0.5}, {}),
            ("o4", ["User:"], {"temperature": 0.5}, {}),
            # gpt-5.1+ and gpt-6: fully reasoning, no chat escape
            ("gpt-5.1", ["User:"], {"temperature": 0.5}, {}),
            ("gpt-5.1-chat-latest", ["User:"], {"temperature": 0.5}, {}),
            ("gpt-5.2-2025-12-11", ["User:"], {}, {}),
            ("gpt-5.4-mini", ["User:"], {"temperature": 0.5, "max_tokens": 100}, {"max_tokens": 100}),
            ("gpt-6", ["User:"], {"temperature": 0.5}, {}),
            ("gpt-6-mini", ["User:"], {}, {}),
            # no stop, no temperature, unchanged
            ("o1-preview", None, {"max_tokens": 100}, {"max_tokens": 100}),
            ("o1-preview", None, {}, {}),
        ],
    )
    def test_prepare_call_params(self, model, stop, kwargs, expected):
        adapter = self._make_adapter(model)
        result = adapter._prepare_call_params(stop, kwargs)
        assert result == expected

    def test_does_not_modify_original_kwargs(self):
        adapter = self._make_adapter("o1-preview")
        kwargs = {"temperature": 0.5, "max_tokens": 100}
        adapter._prepare_call_params(["User:"], kwargs)
        assert kwargs == {"temperature": 0.5, "max_tokens": 100}


class TestConversionHelpers:
    def test_langchain_response_to_llm_response_basic(self):
        response = AIMessage(content="hello")
        result = _langchain_response_to_llm_response(response)

        assert isinstance(result, LLMResponse)
        assert result.content == "hello"

    def test_langchain_response_to_llm_response_with_tool_calls(self):
        response = AIMessage(
            content="",
            tool_calls=[
                {"name": "fn", "args": {"x": 1}, "id": "tc1", "type": "tool_call"},
            ],
        )
        result = _langchain_response_to_llm_response(response)

        assert result.tool_calls is not None
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "fn"
        assert result.tool_calls[0].function.arguments == {"x": 1}

    def test_langchain_response_fallback_to_str(self):
        result = _langchain_response_to_llm_response("plain text")

        assert isinstance(result, LLMResponse)
        assert result.content == "plain text"

    def test_response_list_content_anthropic_thinking(self):
        response = AIMessage(
            content=[
                {"type": "thinking", "thinking": "Let me reason about this..."},
                {"type": "text", "text": "The answer is 42."},
            ],
        )
        result = _langchain_response_to_llm_response(response)

        assert isinstance(result.content, str)
        assert result.content == "The answer is 42."

    def test_response_list_content_mixed_blocks(self):
        response = AIMessage(
            content=[
                {"type": "text", "text": "Hello "},
                {"type": "text", "text": "world"},
            ],
        )
        result = _langchain_response_to_llm_response(response)

        assert result.content == "Hello world"

    def test_chunk_list_content_flattened(self):
        chunk = AIMessageChunk(
            content=[{"type": "text", "text": "streamed"}],
        )
        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert isinstance(result.delta_content, str)
        assert result.delta_content == "streamed"

    def test_chunk_midstream_content_only(self):
        chunk = AIMessageChunk(content="Hello", response_metadata={"model_provider": "openai"})

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert isinstance(result, LLMResponseChunk)
        assert result.delta_content == "Hello"
        assert result.finish_reason is None
        assert result.model is None
        assert result.delta_reasoning is None
        assert result.usage is None

    def test_chunk_openai_finish_reason(self):
        chunk = AIMessageChunk(
            content="",
            response_metadata={
                "finish_reason": "stop",
                "model_name": "gpt-4o-mini-2024-07-18",
                "system_fingerprint": "fp_abc123",
                "service_tier": "default",
            },
        )

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.finish_reason == "stop"
        assert result.model == "gpt-4o-mini-2024-07-18"
        assert result.provider_metadata["system_fingerprint"] == "fp_abc123"
        assert "finish_reason" not in result.provider_metadata
        assert "model_name" not in result.provider_metadata

    def test_chunk_openai_usage(self):
        chunk = AIMessageChunk(
            content="",
            usage_metadata={
                "input_tokens": 50,
                "output_tokens": 20,
                "total_tokens": 70,
            },
        )

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.usage is not None
        assert result.usage.input_tokens == 50
        assert result.usage.output_tokens == 20
        assert result.usage.total_tokens == 70

    def test_chunk_nvidia_finish_reason(self):
        chunk = AIMessageChunk(
            content="",
            response_metadata={
                "finish_reason": "stop",
                "model_name": "meta/llama-3.3-70b-instruct",
            },
        )

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.finish_reason == "stop"
        assert result.model == "meta/llama-3.3-70b-instruct"

    def test_chunk_anthropic_reasoning(self):
        chunk = AIMessageChunk(
            content="",
            additional_kwargs={"reasoning_content": "Let me think..."},
            response_metadata={
                "stop_reason": "end_turn",
                "model": "claude-sonnet-4-20250514",
            },
        )

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.delta_reasoning == "Let me think..."
        assert result.finish_reason == "stop"
        assert result.model == "claude-sonnet-4-20250514"

    def test_chunk_tool_calls_finish_reason(self):
        chunk = AIMessageChunk(
            content="",
            response_metadata={
                "finish_reason": "tool_calls",
                "model_name": "gpt-4o-mini-2024-07-18",
            },
        )

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.finish_reason == "tool_calls"

    def test_chunk_trailing_empty(self):
        chunk = AIMessageChunk(content="", response_metadata={})

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.delta_content == ""
        assert result.finish_reason is None
        assert result.model is None
        assert result.usage is None
        assert result.provider_metadata is None

    def test_chunk_with_text_fallback(self):
        chunk = MagicMock(spec=[])
        chunk.text = "world"

        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.delta_content == "world"

    def test_chunk_fallback_str(self):
        result = _langchain_chunk_to_llm_response_chunk("raw string")

        assert isinstance(result, LLMResponseChunk)
        assert result.delta_content == "raw string"


class TestResponsesApiFinishReason:
    """The OpenAI Responses API reports terminal state via ``status`` /
    ``incomplete_details`` rather than a per-choice ``finish_reason``."""

    def test_response_completed_status_maps_to_stop(self):
        response = AIMessage(
            content=[{"type": "text", "text": "pong"}],
            response_metadata={
                "id": "resp_abc",
                "object": "response",
                "status": "completed",
                "model": "gpt-4o-mini-2024-07-18",
            },
        )
        result = _langchain_response_to_llm_response(response)

        assert result.finish_reason == "stop"
        assert result.request_id == "resp_abc"
        assert result.model == "gpt-4o-mini-2024-07-18"

    def test_response_incomplete_max_tokens_maps_to_length(self):
        response = AIMessage(
            content=[{"type": "text", "text": "The ocean"}],
            response_metadata={
                "id": "resp_def",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "model": "gpt-4o-mini-2024-07-18",
            },
        )
        result = _langchain_response_to_llm_response(response)

        assert result.finish_reason == "length"

    def test_response_incomplete_content_filter(self):
        response = AIMessage(
            content="",
            response_metadata={
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
        )
        result = _langchain_response_to_llm_response(response)

        assert result.finish_reason == "content_filter"

    def test_response_failed_status_maps_to_error(self):
        response = AIMessage(content="", response_metadata={"status": "failed"})
        result = _langchain_response_to_llm_response(response)

        assert result.finish_reason == "error"

    def test_response_incomplete_unknown_reason_maps_to_other(self):
        response = AIMessage(
            content="",
            response_metadata={"status": "incomplete", "incomplete_details": {"reason": "mystery"}},
        )
        result = _langchain_response_to_llm_response(response)

        assert result.finish_reason == "other"

    def test_explicit_finish_reason_takes_precedence_over_status(self):
        # Chat completions still wins: a real finish_reason is never overridden
        # by status-derived inference.
        response = AIMessage(
            content="",
            response_metadata={"finish_reason": "stop", "status": "completed"},
        )
        result = _langchain_response_to_llm_response(response)

        assert result.finish_reason == "stop"

    def test_response_tool_call_with_completed_status_maps_to_tool_calls(self):
        # A Responses-API tool-call turn reports status "completed"; finish_reason
        # must still surface as "tool_calls" so consumers can branch on it.
        response = AIMessage(
            content="",
            tool_calls=[{"name": "fn", "args": {"x": 1}, "id": "tc1", "type": "tool_call"}],
            response_metadata={"status": "completed", "model": "gpt-4o-mini"},
        )
        result = _langchain_response_to_llm_response(response)

        assert result.finish_reason == "tool_calls"
        assert result.tool_calls is not None and len(result.tool_calls) == 1

    def test_chunk_completed_status_maps_to_stop(self):
        chunk = AIMessageChunk(
            content="",
            response_metadata={
                "id": "resp_stream",
                "object": "response",
                "status": "completed",
                "model": "gpt-4o-mini-2024-07-18",
            },
        )
        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.finish_reason == "stop"
        assert result.request_id == "resp_stream"

    def test_chunk_non_terminal_status_yields_no_finish_reason(self):
        chunk = AIMessageChunk(content="pon", response_metadata={"status": "in_progress"})
        result = _langchain_chunk_to_llm_response_chunk(chunk)

        assert result.finish_reason is None


class TestChatMessageToLangChain:
    def test_user_message(self):
        msg = ChatMessage(role=Role.USER, content="hello")
        result = chatmessage_to_langchain_message(msg)

        assert isinstance(result, HumanMessage)
        assert result.content == "hello"

    def test_system_message(self):
        msg = ChatMessage(role=Role.SYSTEM, content="you are helpful")
        result = chatmessage_to_langchain_message(msg)

        assert isinstance(result, SystemMessage)
        assert result.content == "you are helpful"

    def test_assistant_message(self):
        msg = ChatMessage(role=Role.ASSISTANT, content="hi there")
        result = chatmessage_to_langchain_message(msg)

        assert isinstance(result, AIMessage)
        assert result.content == "hi there"
        assert result.tool_calls == []

    def test_assistant_message_with_tool_calls(self):
        msg = ChatMessage(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[
                ToolCall(
                    id="call_123",
                    function=ToolCallFunction(name="get_weather", arguments={"city": "Paris"}),
                )
            ],
        )
        result = chatmessage_to_langchain_message(msg)

        assert isinstance(result, AIMessage)
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "get_weather"
        assert result.tool_calls[0]["args"] == {"city": "Paris"}
        assert result.tool_calls[0]["id"] == "call_123"

    def test_tool_message(self):
        msg = ChatMessage(role=Role.TOOL, content='{"temp": 22}', tool_call_id="call_123")
        result = chatmessage_to_langchain_message(msg)

        assert isinstance(result, ToolMessage)
        assert result.content == '{"temp": 22}'
        assert result.tool_call_id == "call_123"

    def test_tool_message_missing_tool_call_id(self):
        msg = ChatMessage(role=Role.TOOL, content="result")
        result = chatmessage_to_langchain_message(msg)

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == ""

    def test_none_content_becomes_empty_string(self):
        msg = ChatMessage(role=Role.USER, content=None)
        result = chatmessage_to_langchain_message(msg)

        assert isinstance(result, HumanMessage)
        assert result.content == ""

    def test_unsupported_role_raises(self):
        msg = ChatMessage(role=Role.USER, content="test")
        msg.role = "unknown"
        with pytest.raises(ValueError, match="Unsupported role"):
            chatmessage_to_langchain_message(msg)

    def test_batch_conversion(self):
        msgs = [
            ChatMessage(role=Role.SYSTEM, content="be helpful"),
            ChatMessage(role=Role.USER, content="hi"),
            ChatMessage(role=Role.ASSISTANT, content="hello"),
        ]
        results = chatmessages_to_langchain_messages(msgs)

        assert len(results) == 3
        assert isinstance(results[0], SystemMessage)
        assert isinstance(results[1], HumanMessage)
        assert isinstance(results[2], AIMessage)


def _make_lc_chunk(content="", tool_call_chunks=None, response_metadata=None, usage_metadata=None):
    return MagicMock(
        content=content,
        tool_call_chunks=tool_call_chunks or [],
        response_metadata=response_metadata,
        usage_metadata=usage_metadata,
        generation_info=None,
    )


def _make_adapter_with_chunks(chunks):
    mock_llm = MagicMock()

    async def mock_astream(*args, **kwargs):
        for c in chunks:
            yield c

    mock_llm.astream = mock_astream
    return LangChainLLMAdapter(mock_llm)


async def _collect_stream(adapter, prompt="test"):
    results = []
    async for chunk in adapter.stream_async(prompt):
        results.append(chunk)
    return results


class TestStreamingToolCalls:
    @pytest.mark.asyncio
    async def test_single_tool_call(self):
        adapter = _make_adapter_with_chunks(
            [
                _make_lc_chunk(tool_call_chunks=[{"index": 0, "id": "call_abc", "name": "get_weather", "args": ""}]),
                _make_lc_chunk(tool_call_chunks=[{"index": 0, "args": '{"city"'}]),
                _make_lc_chunk(tool_call_chunks=[{"index": 0, "args": ':"Paris"}'}]),
                _make_lc_chunk(response_metadata={"finish_reason": "tool_calls"}),
            ]
        )

        results = await _collect_stream(adapter)

        assert results[0].delta_tool_calls is None
        assert results[1].delta_tool_calls is None
        assert results[2].delta_tool_calls is None
        final = results[3]
        assert final.finish_reason == "tool_calls"
        assert len(final.delta_tool_calls) == 1
        assert final.delta_tool_calls[0].id == "call_abc"
        assert final.delta_tool_calls[0].function.name == "get_weather"
        assert final.delta_tool_calls[0].function.arguments == {"city": "Paris"}

    @pytest.mark.asyncio
    async def test_parallel_tool_calls(self):
        adapter = _make_adapter_with_chunks(
            [
                _make_lc_chunk(
                    tool_call_chunks=[
                        {"index": 0, "id": "call_1", "name": "get_weather", "args": ""},
                        {"index": 1, "id": "call_2", "name": "get_time", "args": ""},
                    ]
                ),
                _make_lc_chunk(
                    tool_call_chunks=[
                        {"index": 0, "args": '{"city":"Paris"}'},
                        {"index": 1, "args": '{"city":"Paris"}'},
                    ]
                ),
                _make_lc_chunk(response_metadata={"finish_reason": "tool_calls"}),
            ]
        )

        results = await _collect_stream(adapter)

        final = results[-1]
        assert len(final.delta_tool_calls) == 2
        assert final.delta_tool_calls[0].function.name == "get_weather"
        assert final.delta_tool_calls[1].function.name == "get_time"
        assert final.delta_tool_calls[0].function.arguments == {"city": "Paris"}
        assert final.delta_tool_calls[1].function.arguments == {"city": "Paris"}

    @pytest.mark.asyncio
    async def test_invalid_json_fails_validation(self):
        adapter = _make_adapter_with_chunks(
            [
                _make_lc_chunk(tool_call_chunks=[{"index": 0, "id": "call_x", "name": "broken", "args": ""}]),
                _make_lc_chunk(tool_call_chunks=[{"index": 0, "args": "{not valid json"}]),
                _make_lc_chunk(response_metadata={"finish_reason": "tool_calls"}),
            ]
        )

        with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
            await _collect_stream(adapter)

    @pytest.mark.asyncio
    async def test_text_only_stream_unaffected(self):
        adapter = _make_adapter_with_chunks(
            [
                _make_lc_chunk(content="Hello"),
                _make_lc_chunk(content=" world", response_metadata={"finish_reason": "stop"}),
            ]
        )

        results = await _collect_stream(adapter)

        assert len(results) == 2
        assert results[0].delta_content == "Hello"
        assert results[0].delta_tool_calls is None
        assert results[1].delta_content == " world"
        assert results[1].finish_reason == "stop"
        assert results[1].delta_tool_calls is None


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("binding", ["plain", "tools", "nested"])
async def test_openai_adapter_preserves_exact_request_history(monkeypatch, streaming, binding):
    from langchain_core.runnables import RunnableBinding
    from langchain_openai import ChatOpenAI
    from langchain_openai.chat_models.base import _construct_responses_api_input, _convert_message_to_dict

    arguments = ["{broken", ' {"city": "Paris"} ', "[1]", '{"city":"東京"}', "", "null"]
    wire_calls = [
        {"id": str(index), "type": "function", "function": {"name": "weather", "arguments": argument}}
        for index, argument in enumerate(arguments)
    ]
    results = [{"role": "tool", "tool_call_id": call["id"], "content": "unavailable"} for call in wire_calls]
    history = [{"role": "assistant", "tool_calls": wire_calls}, *results]
    seen = []
    captured_kwargs = []

    async def invoke(self, messages, config=None, **kwargs):
        captured_kwargs.append(kwargs)
        seen.extend(messages)
        return AIMessage(content="ok")

    async def stream(self, messages, config=None, **kwargs):
        captured_kwargs.append(kwargs)
        seen.extend(messages)
        yield AIMessageChunk(content="ok", response_metadata={"finish_reason": "stop"})

    monkeypatch.setattr(ChatOpenAI, "ainvoke", invoke)
    monkeypatch.setattr(ChatOpenAI, "astream", stream)
    model = ChatOpenAI(model="test-model", api_key="unused")
    tool = {"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {}}}}
    if binding != "plain":
        model = model.bind_tools([tool], tool_choice="auto")
    if binding == "nested":
        model = RunnableBinding(bound=model, kwargs={"temperature": 0.2})
    adapter = LangChainLLMAdapter(model)
    assert adapter.raw_llm is model
    if streaming:
        from nemoguardrails.streaming import StreamingHandler

        await llm_call(adapter, history, streaming_handler=StreamingHandler())
    else:
        await llm_call(adapter, history)

    assert seen[0].additional_kwargs["tool_calls"] == wire_calls
    # OpenAI export must use the original ordered calls rather than parsed groups.
    assert seen[0].tool_calls == []
    assert seen[0].invalid_tool_calls == []
    assert _convert_message_to_dict(seen[0])["tool_calls"] == wire_calls
    assert [_convert_message_to_dict(message) for message in seen[1:]] == results
    response_calls = _construct_responses_api_input(seen)
    assert [call["arguments"] for call in response_calls if call["type"] == "function_call"] == arguments

    assert adapter.provider_name == "openai"
    if binding != "plain":
        assert captured_kwargs[0]["tools"] == [tool]
        assert captured_kwargs[0]["tool_choice"] == "auto"
    if binding == "nested":
        assert captured_kwargs[0]["temperature"] == 0.2


def test_generic_langchain_message_keeps_parsed_history_in_order():
    history = ChatMessage.from_dict(
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "first", "function": {"name": "weather", "arguments": ' {"city": "東京"} '}},
                {"id": "second", "function": {"name": "weather", "arguments": '{"city":"Paris"}'}},
            ],
        },
        preserve_tool_arguments=True,
    )
    converted = chatmessage_to_langchain_message(history)
    assert [call["id"] for call in converted.tool_calls] == ["first", "second"]
    assert [call["args"] for call in converted.tool_calls] == [{"city": "東京"}, {"city": "Paris"}]
    assert converted.invalid_tool_calls == []


def test_preserving_langchain_conversion_serializes_unicode_dict_arguments():
    from langchain_openai.chat_models.base import _convert_message_to_dict

    message = ChatMessage.from_assistant(
        "",
        tool_calls=[ToolCall(id="unicode", function=ToolCallFunction(name="weather", arguments={"city": "東京"}))],
    )
    from langchain_openai import ChatOpenAI

    adapter = LangChainLLMAdapter(ChatOpenAI(model="test-model", api_key="unused"))
    converted = adapter._to_langchain_input([message])[0]

    assert _convert_message_to_dict(converted)["tool_calls"][0]["function"]["arguments"] == r'{"city": "\u6771\u4eac"}'


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("arguments", ["{broken", "[1]", "null"])
async def test_other_langchain_providers_reject_invalid_history_before_sdk_invocation(streaming, arguments):
    from nemoguardrails.streaming import StreamingHandler

    model = MockAnthropicLLM()
    model.ainvoke = AsyncMock(return_value=AIMessage(content="unused"))
    model.astream = MagicMock()
    history = [
        {"role": "assistant", "tool_calls": [{"id": "bad", "function": {"name": "weather", "arguments": arguments}}]}
    ]

    with pytest.raises(LLMCallException, match="Opaque tool call history") as caught:
        await llm_call(LangChainLLMAdapter(model), history, streaming_handler=StreamingHandler() if streaming else None)

    assert isinstance(caught.value.__cause__, ValueError)
    model.ainvoke.assert_not_awaited()
    model.astream.assert_not_called()


@pytest.mark.parametrize("updated", [{"city": "Berlin"}, {"city": ["Paris", "London"]}])
def test_openai_langchain_history_serialization_uses_edited_arguments(updated):
    from langchain_openai import ChatOpenAI
    from langchain_openai.chat_models.base import _convert_message_to_dict

    history = ChatMessage.from_dict(
        {
            "role": "assistant",
            "tool_calls": [{"id": "old", "function": {"name": "weather", "arguments": ' {"city": "Paris"} '}}],
        },
        preserve_tool_arguments=True,
    )
    history.tool_calls[0].function.arguments.clear()
    history.tool_calls[0].function.arguments.update(updated)
    adapter = LangChainLLMAdapter(ChatOpenAI(model="test-model", api_key="unused"))

    converted = adapter._to_langchain_input([history])[0]

    assert _convert_message_to_dict(converted)["tool_calls"][0]["function"]["arguments"] == json.dumps(updated)
    assert history.to_dict()["tool_calls"][0]["function"]["arguments"] == updated


@pytest.mark.parametrize("arguments", ["{broken", "[1]", "null"])
def test_langchain_generated_invalid_calls_fail_validation(arguments):
    message = AIMessage(content="", invalid_tool_calls=[{"id": "bad", "name": "weather", "args": arguments}])
    with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
        _langchain_response_to_llm_response(message)


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", ["[1]", "null"])
async def test_langchain_generated_nonobject_stream_fails_validation(arguments):
    adapter = _make_adapter_with_chunks(
        [
            _make_lc_chunk(tool_call_chunks=[{"index": 0, "id": "bad", "name": "weather", "args": arguments}]),
            _make_lc_chunk(response_metadata={"finish_reason": "tool_calls"}),
        ]
    )
    with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
        await _collect_stream(adapter)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [None, "tool_calls", "stop", "length", "content_filter"])
@pytest.mark.parametrize("arguments", ["{broken", "[1]", "null"])
async def test_langchain_rejects_malformed_calls_at_every_stream_end(finish_reason, arguments):
    chunks = [_make_lc_chunk(tool_call_chunks=[{"index": 0, "id": "bad", "name": "weather", "args": arguments}])]
    if finish_reason is not None:
        chunks.append(_make_lc_chunk(response_metadata={"finish_reason": finish_reason}))
    with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
        await _collect_stream(_make_adapter_with_chunks(chunks))


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [None, "tool_calls", "stop", "length"])
async def test_langchain_finalizes_valid_calls_once(finish_reason):
    chunks = [
        _make_lc_chunk(tool_call_chunks=[{"index": 0, "id": "good", "name": "weather", "args": '{"city": "Paris"}'}])
    ]
    if finish_reason is not None:
        chunks.append(_make_lc_chunk(response_metadata={"finish_reason": finish_reason}))
        chunks.append(_make_lc_chunk(usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}))
    results = await _collect_stream(_make_adapter_with_chunks(chunks))
    calls = [call for chunk in results for call in chunk.delta_tool_calls or []]
    assert len(calls) == 1
    assert calls[0].function.arguments == {"city": "Paris"}
    if finish_reason == "length":
        assert results[1].finish_reason == "length"


@pytest.mark.asyncio
async def test_langchain_closes_provider_stream_on_invalid_generated_call():
    closed = False

    async def stream(*args, **kwargs):
        nonlocal closed
        try:
            yield AIMessageChunk(
                content="", tool_call_chunks=[{"index": 0, "id": "bad", "name": "weather", "args": "{broken"}]
            )
            yield AIMessageChunk(content="", response_metadata={"finish_reason": "tool_calls"})
        finally:
            closed = True

    llm = MagicMock()
    llm.astream = stream
    with pytest.raises(LLMResponseValidationError, match="valid JSON object"):
        await _collect_stream(LangChainLLMAdapter(llm))
    assert closed


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", [None, "tool_calls", "stop", "length", "content_filter"])
@pytest.mark.parametrize("name", [None, "", "   ", "clock"])
async def test_langchain_completed_calls_require_function_names(finish_reason, name):
    chunks = [_make_lc_chunk(tool_call_chunks=[{"index": 0, "id": "call-clock", "name": name, "args": ""}])]
    if finish_reason is not None:
        chunks.append(_make_lc_chunk(response_metadata={"finish_reason": finish_reason}))
    adapter = _make_adapter_with_chunks(chunks)
    if name and name.strip():
        results = await _collect_stream(adapter)
        calls = [call for chunk in results for call in chunk.delta_tool_calls or []]
        assert calls == [ToolCall(id="call-clock", function=ToolCallFunction(name=name, arguments={}))]
    else:
        with pytest.raises(LLMResponseValidationError, match="function name"):
            await _collect_stream(adapter)
