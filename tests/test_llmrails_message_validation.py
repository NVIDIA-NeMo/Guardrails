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

import pytest

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import GenerationResponse
from tests.utils import FakeLLMModel

USER = {"role": "user", "content": "Hello!"}


def _rails(colang_version: str) -> LLMRails:
    config = RailsConfig.parse_object(
        {
            "models": [{"type": "main", "engine": "fake", "model": "fake"}],
            "colang_version": colang_version,
        }
    )
    return LLMRails(config=config, llm=FakeLLMModel(responses=["Hi there!"]))


INVALID_MESSAGES = [
    pytest.param([], "Neither prompt nor messages provided", id="empty-list"),
    pytest.param("Hello!", r"messages must be a list", id="not-a-list"),
    pytest.param(["Hello!"], r"messages\[0\] must be a dict", id="message-not-a-dict"),
    pytest.param([{"content": "Hello!"}], r"messages\[0\] needs a 'role'", id="missing-role"),
    pytest.param([{"role": "bogus", "content": "Hello!"}], r"messages\[0\] needs a 'role'", id="unknown-role"),
    pytest.param([{"role": "user"}], r"messages\[0\] \(role 'user'\) needs 'content'", id="user-without-content"),
    pytest.param(
        [{"role": "user", "content": None}], r"messages\[0\] \(role 'user'\) needs 'content'", id="user-null-content"
    ),
    pytest.param(
        [{"role": "user", "content": ["Hello!"]}, USER],
        r"messages\[0\] \(role 'user'\) needs 'content'",
        id="user-content-part-not-a-dict",
    ),
    pytest.param([{"role": "system"}, USER], r"messages\[0\] \(role 'system'\) needs 'content'", id="system"),
    pytest.param([{"role": "developer"}, USER], r"messages\[0\] \(role 'developer'\) needs 'content'", id="developer"),
    pytest.param([{"role": "event"}], r"messages\[0\] \(role 'event'\) needs 'event'", id="event-without-event"),
    pytest.param(
        [{"role": "event", "event": {"text": "hi"}}],
        r"messages\[0\] \(role 'event'\) needs 'event'",
        id="event-without-type",
    ),
    pytest.param(
        [{"role": "context", "content": "user_name=John"}, USER],
        r"messages\[0\] \(role 'context'\) needs 'content' as a dict",
        id="context-not-a-dict",
    ),
    pytest.param(
        [USER, {"role": "tool", "tool_call_id": "call_1"}],
        r"messages\[1\] \(role 'tool'\) needs 'content'",
        id="tool-without-content",
    ),
    pytest.param(
        [USER, {"role": "assistant"}, USER],
        r"messages\[1\] \(role 'assistant'\) needs 'content', 'refusal', 'function_call' or 'tool_calls'",
        id="assistant-without-content",
    ),
    pytest.param(
        [USER, {"role": "assistant", "content": 42}, USER],
        r"messages\[1\] \(role 'assistant'\) needs 'content' as a string or a list of content-part dicts",
        id="assistant-non-text-content",
    ),
    pytest.param(
        [USER, {"role": "assistant", "content": ["Sure."]}, USER],
        r"messages\[1\] \(role 'assistant'\) needs 'content' as a string or a list of content-part dicts",
        id="assistant-content-part-not-a-dict",
    ),
    pytest.param(
        [USER, {"role": "assistant", "refusal": 42}, USER],
        r"messages\[1\] \(role 'assistant'\) needs 'refusal' as a string",
        id="assistant-non-string-refusal",
    ),
    pytest.param(
        [USER, {"role": "assistant", "tool_calls": "lookup"}, USER],
        r"messages\[1\] \(role 'assistant'\) needs 'tool_calls' as a list of dicts",
        id="assistant-tool-calls-not-a-list",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("colang_version", ["1.0", "2.x"])
@pytest.mark.parametrize(("messages", "error"), INVALID_MESSAGES)
async def test_generate_async_rejects_malformed_messages(colang_version, messages, error):
    """generate_async raises a ValueError naming the malformed message instead of failing during event conversion."""
    rails = _rails(colang_version)

    with pytest.raises(ValueError, match=error):
        await rails.generate_async(messages=messages)


@pytest.mark.parametrize("colang_version", ["1.0", "2.x"])
@pytest.mark.parametrize(("messages", "error"), INVALID_MESSAGES)
def test_stream_async_rejects_malformed_messages_before_streaming(colang_version, messages, error):
    """stream_async raises the same ValueError when called, before any streaming task starts."""
    rails = _rails(colang_version)

    with pytest.raises(ValueError, match=error):
        rails.stream_async(messages=messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [pytest.param(None, id="no-state"), pytest.param({}, id="empty-dict-state")],
)
@pytest.mark.parametrize(
    "tool_message",
    [
        pytest.param({"role": "tool", "content": "42", "tool_call_id": "call_1"}, id="unknown-call-id"),
        pytest.param({"role": "tool", "content": "42"}, id="no-call-id"),
    ],
)
async def test_generate_async_rejects_colang_2_tool_message_without_running_action(tool_message, state):
    """A Colang 2.x tool message raises a ValueError unless the supplied state holds the action it answers."""
    rails = _rails("2.x")
    messages = [USER, tool_message]

    with pytest.raises(ValueError, match=r"messages\[1\] \(role 'tool'\) must answer an action"):
        await rails.generate_async(messages=messages, state=state)


@pytest.mark.parametrize(
    ("assistant_message", "expected_script"),
    [
        pytest.param(
            {"role": "assistant", "refusal": "I can't help with that."}, "I can't help with that.", id="refusal"
        ),
        pytest.param(
            {"role": "assistant", "content": None, "function_call": {"name": "lookup", "arguments": "{}"}},
            "",
            id="function-call",
        ),
        pytest.param(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Sure."},
                    {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
                    {"type": "refusal", "refusal": "But not that."},
                ],
            },
            "Sure. But not that.",
            id="content-parts",
        ),
    ],
)
def test_assistant_message_without_string_content_becomes_bot_utterance(assistant_message, expected_script):
    """An assistant message with refusal, function_call or content parts becomes a bot utterance with its text."""
    rails = _rails("1.0")

    events = rails._get_events_for_messages([USER, assistant_message, USER], None)

    bot_scripts = [event["script"] for event in events if event["type"] == "StartUtteranceBotAction"]
    assert bot_scripts == [expected_script]


@pytest.mark.asyncio
async def test_refusal_only_assistant_message_is_the_bot_message_when_dialog_rails_are_off():
    """With dialog rails off, a trailing refusal-only assistant message is returned as the bot message."""
    rails = _rails("1.0")
    messages = [USER, {"role": "assistant", "refusal": "I can't help with that."}]

    response = await rails.generate_async(messages=messages, options={"rails": ["output"]})

    assert isinstance(response, GenerationResponse)
    assert response.response == [{"role": "assistant", "content": "I can't help with that."}]


FUNCTION_CALL_ONLY = {"role": "assistant", "content": None, "function_call": {"name": "lookup", "arguments": "{}"}}


def _rails_with_output_rail() -> LLMRails:
    config = RailsConfig.from_content(
        yaml_content="models: []\nrails:\n  output:\n    flows: [check output]\n",
        colang_content="define flow check output\n  $checked = True\n",
    )
    return LLMRails(config=config, llm=FakeLLMModel(responses=["Hi there!"]))


@pytest.mark.asyncio
async def test_function_call_only_last_message_is_rejected_when_output_rails_check_it():
    """With dialog rails off and output rails configured and on, a trailing function_call-only assistant message raises."""
    rails = _rails_with_output_rail()

    with pytest.raises(ValueError, match="only a 'function_call'"):
        await rails.generate_async(messages=[USER, FUNCTION_CALL_ONLY], options={"rails": ["output"]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("with_output_rail", "options"),
    [
        pytest.param(True, None, id="dialog-rails-on"),
        pytest.param(True, {"rails": ["input"]}, id="output-rails-off"),
        pytest.param(False, {"rails": {"dialog": False}}, id="no-output-rails-configured"),
    ],
)
async def test_function_call_only_last_message_is_accepted_when_output_rails_do_not_check_it(with_output_rail, options):
    """A trailing function_call-only assistant message is accepted when no output rail would check it as the bot message."""
    rails = _rails_with_output_rail() if with_output_rail else _rails("1.0")

    await rails.generate_async(messages=[USER, FUNCTION_CALL_ONLY], options=options)


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([USER, {"role": "assistant", "content": "Hi"}, USER], id="assistant-before-last"),
        pytest.param(
            [USER, {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function"}]}],
            id="last-assistant-with-tool-calls",
        ),
    ],
)
def test_stream_async_rejects_colang_2_assistant_history_before_streaming(messages):
    """Under Colang 2.x, stream_async raises for assistant history that event conversion would reject, before streaming."""
    rails = _rails("2.x")

    with pytest.raises(ValueError, match=r"\(role 'assistant'\) is not supported"):
        rails.stream_async(messages=messages)


def test_colang_2_input_check_leaves_a_final_assistant_message_to_output_rails():
    """Under Colang 2.x, the up-front check accepts a final assistant message, which output rails take as $bot_message."""
    rails = _rails("2.x")

    rails._check_generation_input(None, [USER, {"role": "assistant", "content": "Hi"}], None)
