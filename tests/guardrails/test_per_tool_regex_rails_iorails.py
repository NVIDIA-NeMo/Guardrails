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

"""Integration tests for the per-tool regex rails wired into IORails.

The IORails-level companion to test_per_tool_regex_rails.py (which stops at the
RailsManager surface), same relationship test_tool_rails_iorails.py has to
test_tool_rails_e2e.py. Reuses that module's transport-mocking helpers rather than
duplicating them.
"""

import json

import pytest
import pytest_asyncio

from nemoguardrails.guardrails.iorails import INTERNAL_ERROR_MESSAGE, REFUSAL_MESSAGE
from tests.guardrails.async_helpers import started_iorails
from tests.guardrails.test_tool_rails_iorails import (
    StreamedToolCall,
    _inject_forbidden_transport,
    _inject_json_response,
    _inject_sse_stream,
    _stream_violation_chunks,
    _text_payload,
    _text_sse_lines,
    _tool_call_payload,
    _tool_call_sse_lines,
    _tool_calls_sse_lines,
)
from tests.guardrails.tool_helpers import make_tool_conversation

BASE_CONFIG = {"models": [{"type": "main", "engine": "nim", "model": "meta/llama-3.3-70b-instruct"}]}

# @tool_call_validation blocks a call to an undeclared tool, so run_sql is declared here
# with a permissive schema -- these tests exercise the per-tool regex check, not schema
# validation. Declared on the model (models[].parameters.tools) rather than per-request,
# matching CONFIG_TOOLS_CONFIG in test_tool_rails_iorails.py.
RUN_SQL_TOOL = {
    "type": "function",
    "function": {"name": "run_sql", "parameters": {"type": "object", "additionalProperties": True}},
}

TOOL_CALL_PATTERN_CONFIG = {
    "models": [
        {
            "type": "main",
            "engine": "nim",
            "model": "meta/llama-3.3-70b-instruct",
            "parameters": {"tools": [RUN_SQL_TOOL]},
        }
    ],
    "rails": {
        "config": {"regex_detection": {"tool_call": {"run_sql": {"patterns": [r"DROP\s+TABLE"]}}}},
        "tool_call": {"per_tool": {"run_sql": ["regex check tool call"]}},
    },
}

STRICT_RUN_SQL_TOOL = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}

TOOL_CALL_SCHEMA_CONFIG = {
    "models": [
        {
            "type": "main",
            "engine": "nim",
            "model": "meta/llama-3.3-70b-instruct",
            "parameters": {"tools": [STRICT_RUN_SQL_TOOL]},
        }
    ],
    "rails": {
        "config": {"regex_detection": {"tool_call": {"run_sql": {"patterns": [r"DROP\s+TABLE"]}}}},
        "tool_call": {"per_tool": {"run_sql": ["regex check tool call"]}},
    },
}

TOOL_RESULT_PATTERN_CONFIG = {
    **BASE_CONFIG,
    "rails": {
        "config": {"regex_detection": {"tool_result": {"run_sql": {"patterns": [r"ssn:\s*\d{3}-\d{2}-\d{4}"]}}}},
        "tool_result": {"per_tool": {"run_sql": ["regex check tool result"]}},
    },
}

NULL_REGEX_CALL_CONFIG = {
    **TOOL_CALL_PATTERN_CONFIG,
    "rails": {**TOOL_CALL_PATTERN_CONFIG["rails"], "config": {"regex_detection": None}},
}

NULL_REGEX_RESULT_CONFIG = {
    **TOOL_RESULT_PATTERN_CONFIG,
    "rails": {**TOOL_RESULT_PATTERN_CONFIG["rails"], "config": {"regex_detection": None}},
}

MESSAGES = [{"role": "user", "content": "run a query"}]

WHITESPACE_QUERIES = pytest.mark.parametrize(
    "query", ["DROP\tTABLE users", "DROP\nTABLE users"], ids=["tab", "newline"]
)

CONTENT_PART_SSN = [{"type": "text", "text": "ssn:\n123-45-6789"}]


async def _collect(stream) -> list:
    return [chunk async for chunk in stream]


@pytest_asyncio.fixture
async def call_pattern_iorails():
    async with started_iorails(TOOL_CALL_PATTERN_CONFIG) as engine:
        yield engine


@pytest_asyncio.fixture
async def schema_pattern_iorails():
    async with started_iorails(TOOL_CALL_SCHEMA_CONFIG) as engine:
        yield engine


@pytest_asyncio.fixture
async def result_pattern_iorails():
    async with started_iorails(TOOL_RESULT_PATTERN_CONFIG) as engine:
        yield engine


class TestNonStreamingPerToolCallRegex:
    @pytest.mark.asyncio
    async def test_matching_pattern_blocked(self, call_pattern_iorails):
        _inject_json_response(call_pattern_iorails, _tool_call_payload("run_sql", '{"query": "DROP TABLE users"}'))
        result = await call_pattern_iorails.generate_async(messages=MESSAGES)
        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}

    @pytest.mark.asyncio
    @WHITESPACE_QUERIES
    async def test_whitespace_in_argument_value_blocked(self, call_pattern_iorails, query):
        """A tab or line break where the pattern has `\\s` still blocks the call."""
        _inject_json_response(call_pattern_iorails, _tool_call_payload("run_sql", json.dumps({"query": query})))
        result = await call_pattern_iorails.generate_async(messages=MESSAGES)
        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}

    @pytest.mark.asyncio
    async def test_non_matching_pattern_passes(self, call_pattern_iorails):
        _inject_json_response(call_pattern_iorails, _tool_call_payload("run_sql", '{"query": "SELECT 1"}'))
        result = await call_pattern_iorails.generate_async(messages=MESSAGES)
        assert result["tool_calls"][0]["function"]["name"] == "run_sql"

    @pytest.mark.asyncio
    async def test_per_tool_rail_time_counts_toward_output_rails_duration(self, call_pattern_iorails):
        _inject_json_response(call_pattern_iorails, _tool_call_payload("run_sql", '{"query": "SELECT 1"}'))
        result = await call_pattern_iorails.generate_async(
            messages=MESSAGES, options={"log": {"activated_rails": True}}
        )
        [rail] = [rail for rail in result.log.activated_rails if rail.name == "regex check tool call"]
        assert rail.type == "tool_call"
        assert result.log.stats.output_rails_duration == rail.duration

    @pytest.mark.asyncio
    async def test_tool_not_listed_in_per_tool_passes(self, call_pattern_iorails):
        # "other_tool" has no per_tool entry, so its arguments are never checked.
        _inject_json_response(call_pattern_iorails, _tool_call_payload("other_tool", '{"query": "DROP TABLE users"}'))
        result = await call_pattern_iorails.generate_async(messages=MESSAGES)
        assert result["tool_calls"][0]["function"]["name"] == "other_tool"

    @pytest.mark.asyncio
    async def test_schema_violation_blocks_before_regex_check(self, schema_pattern_iorails):
        """@tool_call_validation blocks arguments that violate the declared schema,
        even when the regex pattern itself would not have matched."""
        _inject_json_response(schema_pattern_iorails, _tool_call_payload("run_sql", '{"query": 123}'))
        result = await schema_pattern_iorails.generate_async(messages=MESSAGES)
        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}


class TestStreamingPerToolCallRegex:
    @pytest.mark.asyncio
    async def test_matching_pattern_blocks_stream(self, call_pattern_iorails):
        _inject_sse_stream(call_pattern_iorails, _tool_call_sse_lines("run_sql", ['{"query": "DROP TABLE users"}']))
        chunks = await _collect(call_pattern_iorails.stream_async(MESSAGES))
        violations = _stream_violation_chunks(chunks)
        assert len(violations) == 1
        assert violations[0]["error"]["param"] == "tool_call_rails"

    @pytest.mark.asyncio
    @WHITESPACE_QUERIES
    async def test_whitespace_in_argument_value_blocks_stream(self, call_pattern_iorails, query):
        """A streamed call with a tab or line break where the pattern has `\\s` is still blocked."""
        _inject_sse_stream(call_pattern_iorails, _tool_call_sse_lines("run_sql", [json.dumps({"query": query})]))
        chunks = await _collect(call_pattern_iorails.stream_async(MESSAGES))
        violations = _stream_violation_chunks(chunks)
        assert len(violations) == 1
        assert violations[0]["error"]["param"] == "tool_call_rails"

    @pytest.mark.asyncio
    async def test_non_matching_pattern_streams_through(self, call_pattern_iorails):
        _inject_sse_stream(call_pattern_iorails, _tool_call_sse_lines("run_sql", ['{"query": "SELECT 1"}']))
        chunks = await _collect(call_pattern_iorails.stream_async(MESSAGES))
        assert _stream_violation_chunks(chunks) == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("matching_index", [0, 1, 2])
    async def test_matching_call_at_any_position_blocks_stream(self, call_pattern_iorails, matching_index):
        # Only one of three streamed calls matches, so this fails if any position skips the rails.
        queries = ["SELECT 1", "SELECT 2", "SELECT 3"]
        queries[matching_index] = "DROP TABLE users"
        calls = [StreamedToolCall("run_sql", json.dumps({"query": query})) for query in queries]
        _inject_sse_stream(call_pattern_iorails, _tool_calls_sse_lines(*calls))
        chunks = await _collect(call_pattern_iorails.stream_async(MESSAGES))
        violations = _stream_violation_chunks(chunks)
        assert len(violations) == 1
        assert violations[0]["error"]["param"] == "tool_call_rails"
        assert not any('"tool_calls"' in chunk for chunk in chunks)

    @pytest.mark.asyncio
    async def test_several_non_matching_calls_stream_through(self, call_pattern_iorails):
        arguments = [json.dumps({"query": query}) for query in ("SELECT 1", "SELECT 2", "SELECT 3")]
        _inject_sse_stream(
            call_pattern_iorails, _tool_calls_sse_lines(*(StreamedToolCall("run_sql", a) for a in arguments))
        )
        chunks = await _collect(call_pattern_iorails.stream_async(MESSAGES))
        assert _stream_violation_chunks(chunks) == []
        streamed = [call.to_dict() for call in chunks[-1].tool_calls]
        assert [call["function"]["arguments"] for call in streamed] == [json.loads(argument) for argument in arguments]


def _tool_conversation(content: str | list[dict]) -> list:
    """A run_sql call answered by a tool result carrying *content*."""
    return make_tool_conversation(result_name="run_sql", tool_name="run_sql", arguments="{}", content=content)


class TestNonStreamingPerToolResultRegex:
    @pytest.mark.asyncio
    async def test_matching_pattern_blocked_before_generation(self, result_pattern_iorails):
        forbidden_post = _inject_forbidden_transport(result_pattern_iorails)
        result = await result_pattern_iorails.generate_async(messages=_tool_conversation("ssn: 123-45-6789"))
        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        forbidden_post.assert_not_called()

    @pytest.mark.asyncio
    async def test_content_part_match_blocked_before_generation(self, result_pattern_iorails):
        """A match inside a content part refuses the request before the model is called."""
        forbidden_post = _inject_forbidden_transport(result_pattern_iorails)
        result = await result_pattern_iorails.generate_async(messages=_tool_conversation(CONTENT_PART_SSN))
        assert result == {"role": "assistant", "content": REFUSAL_MESSAGE}
        forbidden_post.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_matching_pattern_passes(self, result_pattern_iorails):
        _inject_json_response(result_pattern_iorails, _text_payload("no sensitive data found"))
        result = await result_pattern_iorails.generate_async(messages=_tool_conversation("no sensitive data"))
        assert result == {"role": "assistant", "content": "no sensitive data found"}


class TestStreamingPerToolResultRegex:
    @pytest.mark.asyncio
    async def test_matching_pattern_blocks_stream_before_generation(self, result_pattern_iorails):
        forbidden_post = _inject_forbidden_transport(result_pattern_iorails)
        chunks = await _collect(result_pattern_iorails.stream_async(_tool_conversation("ssn: 123-45-6789")))
        violations = _stream_violation_chunks(chunks)
        assert len(violations) == 1
        assert violations[0]["error"]["param"] == "tool_result_rails"
        forbidden_post.assert_not_called()

    @pytest.mark.asyncio
    async def test_content_part_match_blocks_stream_before_generation(self, result_pattern_iorails):
        """A match inside a content part blocks the stream before the model is called."""
        forbidden_post = _inject_forbidden_transport(result_pattern_iorails)
        chunks = await _collect(result_pattern_iorails.stream_async(_tool_conversation(CONTENT_PART_SSN)))
        violations = _stream_violation_chunks(chunks)
        assert len(violations) == 1
        assert violations[0]["error"]["param"] == "tool_result_rails"
        forbidden_post.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_matching_pattern_streams_through(self, result_pattern_iorails):
        _inject_sse_stream(result_pattern_iorails, _text_sse_lines("ok"))
        chunks = await _collect(result_pattern_iorails.stream_async(_tool_conversation("no sensitive data")))
        assert _stream_violation_chunks(chunks) == []
        assert "ok" in chunks


class TestNullRegexDetection:
    @pytest.mark.asyncio
    async def test_tool_call_withheld(self):
        """With `regex_detection: null`, the regex rail fails and the tool call is withheld, not allowed."""
        async with started_iorails(NULL_REGEX_CALL_CONFIG) as engine:
            _inject_json_response(engine, _tool_call_payload("run_sql", '{"query": "SELECT 1"}'))
            result = await engine.generate_async(messages=MESSAGES)
        assert result == {"role": "assistant", "content": INTERNAL_ERROR_MESSAGE}

    @pytest.mark.asyncio
    async def test_tool_result_stops_request_before_generation(self):
        """With `regex_detection: null`, the regex rail fails and the request stops before the model is called."""
        async with started_iorails(NULL_REGEX_RESULT_CONFIG) as engine:
            forbidden_post = _inject_forbidden_transport(engine)
            result = await engine.generate_async(messages=_tool_conversation("no sensitive data"))
        assert result == {"role": "assistant", "content": INTERNAL_ERROR_MESSAGE}
        forbidden_post.assert_not_called()
