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

import logging

import pytest

from nemoguardrails import Guardrails, RailsConfig
from nemoguardrails.actions.rail_outcome import TransformTarget
from nemoguardrails.guardrails.tool_schema import Tool, ToolResult
from nemoguardrails.library.secret_detection.actions import (
    detect_secrets,
    detect_tool_call_secrets,
    detect_tool_result_secrets,
    mask_secrets,
)
from nemoguardrails.rails.llm.options import RailStatus as CheckRailStatus
from nemoguardrails.rails.llm.options import RailType
from nemoguardrails.types import ToolCall, ToolCallFunction

FAKE_OPENAI_KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"
FAKE_ANTHROPIC_KEY = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz123456"
FAKE_GITHUB_TOKEN = "ghp_1234567890abcdefghijklmnopqrstuvwxyz1234"
FAKE_AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
FAKE_PRIVATE_KEY = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEAtestkeydata\n-----END RSA PRIVATE KEY-----"
FAKE_DB_URL = "postgresql://admin:supersecretpass@db.internal.local:5432/prod"


def _make_tool_call(name: str, arguments: dict) -> ToolCall:
    return ToolCall(id="call_1", type="function", function=ToolCallFunction(name=name, arguments=arguments))


def _make_tool(name: str, param_name: str = "query") -> Tool:
    return Tool(
        name=name,
        type="function",
        arguments_schema={
            "type": "object",
            "properties": {param_name: {"type": "string"}},
            "required": [param_name],
        },
    )


def test_secret_detection_config_validation():
    with pytest.raises(ValueError, match="Unknown secret detector"):
        RailsConfig.from_content(
            yaml_content="""
            rails:
              config:
                secret_detection:
                  input:
                    detectors:
                      - nonexistent_detector
            """
        )

    with pytest.raises(ValueError, match="Invalid secret regex pattern"):
        RailsConfig.from_content(
            yaml_content="""
            rails:
              config:
                secret_detection:
                  input:
                    custom_patterns:
                      - name: bad
                        pattern: "[unclosed"
            """
        )

    with pytest.raises(ValueError, match="Invalid allowlist regex pattern"):
        RailsConfig.from_content(
            yaml_content="""
            rails:
              config:
                secret_detection:
                  input:
                    allowlist_patterns:
                      - "[unclosed"
            """
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("secret_text", "expected_type"),
    [
        (FAKE_OPENAI_KEY, "openai_api_key"),
        (FAKE_ANTHROPIC_KEY, "anthropic_api_key"),
        (FAKE_GITHUB_TOKEN, "github_token"),
        (FAKE_AWS_KEY, "aws_access_key"),
        (FAKE_PRIVATE_KEY, "private_key"),
        (FAKE_DB_URL, "basic_auth_url"),
    ],
)
async def test_detect_secrets_blocks_builtin_types(secret_text: str, expected_type: str, caplog):
    config = RailsConfig.from_content(yaml_content="models: []")
    with caplog.at_level(logging.INFO):
        outcome = await detect_secrets(source="input", text=f"Here is my key: {secret_text}", config=config)

    assert outcome.is_blocked
    assert outcome.metadata["source"] == "input"
    assert expected_type in outcome.metadata["detections"]
    assert outcome.metadata["count"] == 1
    assert secret_text not in str(outcome.metadata)
    assert secret_text not in caplog.text


@pytest.mark.asyncio
async def test_detect_secrets_allows_clean_and_allowlisted_text():
    config = RailsConfig.from_content(
        yaml_content=f"""
        models: []
        rails:
          config:
            secret_detection:
              input:
                allowlist_patterns:
                  - "^{FAKE_AWS_KEY}$"
        """
    )

    clean = await detect_secrets(source="input", text="Hello, how do I rotate an API key?", config=config)
    assert not clean.is_blocked
    assert not clean.is_transform
    assert clean.metadata["count"] == 0

    allowlisted = await detect_secrets(source="input", text=f"Example key: {FAKE_AWS_KEY}", config=config)
    assert not allowlisted.is_blocked
    assert not allowlisted.is_transform
    assert allowlisted.metadata["count"] == 0


@pytest.mark.asyncio
async def test_detect_secrets_rejects_invalid_source():
    config = RailsConfig.from_content(yaml_content="models: []")
    with pytest.raises(ValueError, match="source must be one of"):
        await detect_secrets(source="tool_call", text="hi", config=config)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "target"),
    [
        ("input", TransformTarget.USER_MESSAGE),
        ("output", TransformTarget.BOT_MESSAGE),
        ("retrieval", TransformTarget.RELEVANT_CHUNKS),
    ],
)
async def test_mask_secrets_transforms_across_sources(source: str, target: TransformTarget, caplog):
    config = RailsConfig.from_content(yaml_content="models: []")
    text = f"Use token {FAKE_GITHUB_TOKEN} and key {FAKE_OPENAI_KEY} here."

    with caplog.at_level(logging.INFO):
        outcome = await mask_secrets(source=source, text=text, config=config)

    assert outcome.is_transform
    assert outcome.transform_text is not None
    assert target.value in outcome.transform_text
    masked = outcome.transform_text[target.value]
    assert FAKE_GITHUB_TOKEN not in masked
    assert FAKE_OPENAI_KEY not in masked
    assert "[REDACTED:github_token]" in masked
    assert "[REDACTED:openai_api_key]" in masked
    assert outcome.metadata["count"] == 2
    assert FAKE_GITHUB_TOKEN not in caplog.text
    assert FAKE_OPENAI_KEY not in caplog.text


@pytest.mark.asyncio
async def test_mask_secrets_returns_allow_when_no_secret_found():
    config = RailsConfig.from_content(yaml_content="models: []")
    outcome = await mask_secrets(source="output", text="No credentials in this message.", config=config)
    assert not outcome.is_blocked
    assert not outcome.is_transform


@pytest.mark.asyncio
async def test_detect_tool_call_secrets():
    config = RailsConfig.from_content(yaml_content="models: []")
    tool = _make_tool("http_request", "headers")

    blocked = await detect_tool_call_secrets(
        source="tool_call",
        tool_call=_make_tool_call("http_request", {"headers": f"Authorization: Bearer {FAKE_OPENAI_KEY}"}),
        tool_definition=tool,
        config=config,
    )
    assert blocked.is_blocked
    assert blocked.metadata["count"] >= 1

    allowed = await detect_tool_call_secrets(
        source="tool_call",
        tool_call=_make_tool_call("http_request", {"headers": "Accept: application/json"}),
        tool_definition=tool,
        config=config,
    )
    assert not allowed.is_blocked


@pytest.mark.asyncio
async def test_detect_tool_result_secrets():
    config = RailsConfig.from_content(yaml_content="models: []")
    tool_call = _make_tool_call("read_env", {"path": ".env"})

    blocked = await detect_tool_result_secrets(
        source="tool_result",
        tool_call=tool_call,
        tool_result=ToolResult(call_id="call_1", name="read_env", content=f"OPENAI_API_KEY={FAKE_OPENAI_KEY}"),
        config=config,
    )
    assert blocked.is_blocked

    allowed = await detect_tool_result_secrets(
        source="tool_result",
        tool_call=tool_call,
        tool_result=ToolResult(call_id="call_1", name="read_env", content=[{"type": "text", "text": "DEBUG=true"}]),
        config=config,
    )
    assert not allowed.is_blocked


@pytest.mark.asyncio
async def test_iorails_check_async_secret_detection_and_masking():
    config = RailsConfig.from_content(
        yaml_content="""
        models:
          - type: main
            engine: openai
            model: gpt-4o-mini
        rails:
          input:
            flows:
              - mask secrets on input
          output:
            flows:
              - detect secrets on output
          tool_call:
            per_tool:
              http_request:
                - secret check tool call
        """
    )
    guardrails = Guardrails(config, require_iorails=True)

    masked_res = await guardrails.check_async(
        messages=[{"role": "user", "content": f"My key is {FAKE_OPENAI_KEY}"}],
        rail_types=[RailType.INPUT],
    )
    assert masked_res.status == CheckRailStatus.MODIFIED
    assert FAKE_OPENAI_KEY not in masked_res.content
    assert "[REDACTED:openai_api_key]" in masked_res.content

    blocked_out = await guardrails.check_async(
        messages=[
            {"role": "user", "content": "Show config"},
            {"role": "assistant", "content": f"Here is the token: {FAKE_GITHUB_TOKEN}"},
        ],
        rail_types=[RailType.OUTPUT],
    )
    assert blocked_out.status == CheckRailStatus.BLOCKED
