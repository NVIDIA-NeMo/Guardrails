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

import asyncio
import logging
from copy import deepcopy

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.actions.actions import ActionResult
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.exceptions import LLMCallException, RailTypeNotConfiguredError, RailTypeNotSupportedError
from nemoguardrails.rails.llm.llmrails import (
    LLMRails,
    _determine_rails_from_messages,
    _get_blocking_rail,
    _get_last_content_by_role,
    _get_last_response_content,
    _normalize_messages_for_rails,
)
from nemoguardrails.rails.llm.options import ActivatedRail, GenerationLog, GenerationResponse, RailStatus, RailType
from tests.utils import check_entry_points, run_check


class TestDetermineRailsFromMessages:
    def test_empty_messages_returns_none(self, caplog):
        result = _determine_rails_from_messages([])
        assert result is None
        assert "check() called with no user or assistant messages" in caplog.text

    def test_user_only_returns_input_rails(self):
        messages = [{"role": "user", "content": "hello"}]
        result = _determine_rails_from_messages(messages)
        assert result == {"rails": ["input"]}

    def test_assistant_only_returns_output_rails(self):
        messages = [{"role": "assistant", "content": "hello"}]
        result = _determine_rails_from_messages(messages)
        assert result == {"rails": ["output"]}

    def test_user_and_assistant_returns_both_rails(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        result = _determine_rails_from_messages(messages)
        assert result == {"rails": ["input", "output"]}

    def test_only_system_messages_returns_none(self, caplog):
        messages = [{"role": "system", "content": "You are helpful."}]
        result = _determine_rails_from_messages(messages)
        assert result is None
        assert "check() called with no user or assistant messages" in caplog.text

    def test_only_context_messages_returns_none(self, caplog):
        messages = [{"role": "context", "content": {"key": "value"}}]
        result = _determine_rails_from_messages(messages)
        assert result is None

    def test_only_tool_messages_returns_none(self, caplog):
        messages = [{"role": "tool", "content": "tool output", "tool_call_id": "123"}]
        result = _determine_rails_from_messages(messages)
        assert result is None

    def test_system_and_user_returns_input_rails(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hello"},
        ]
        result = _determine_rails_from_messages(messages)
        assert result == {"rails": ["input"]}

    def test_system_and_assistant_returns_output_rails(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "assistant", "content": "hello"},
        ]
        result = _determine_rails_from_messages(messages)
        assert result == {"rails": ["output"]}

    def test_multiple_users_returns_input_rails(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "user", "content": "hello again"},
        ]
        result = _determine_rails_from_messages(messages)
        assert result == {"rails": ["input"]}

    def test_complex_conversation_returns_both_rails(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "how are you?"},
            {"role": "assistant", "content": "I'm fine"},
        ]
        result = _determine_rails_from_messages(messages)
        assert result == {"rails": ["input", "output"]}


class TestNormalizeMessagesForRails:
    def test_input_rails_returns_unchanged(self):
        messages = [{"role": "user", "content": "hello"}]
        result = _normalize_messages_for_rails(messages, ["input"])
        assert result == messages

    def test_output_rails_with_user_returns_unchanged(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        result = _normalize_messages_for_rails(messages, ["output"])
        assert result == messages

    def test_output_rails_without_user_adds_empty_user(self):
        messages = [{"role": "assistant", "content": "hello"}]
        result = _normalize_messages_for_rails(messages, ["output"])
        assert len(result) == 2
        assert result[0] == {"role": "user", "content": ""}
        assert result[1] == messages[0]

    def test_both_rails_returns_unchanged(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        result = _normalize_messages_for_rails(messages, ["input", "output"])
        assert result == messages

    def test_output_rails_with_system_only_adds_empty_user(self):
        messages = [
            {"role": "system", "content": "Be helpful"},
            {"role": "assistant", "content": "hello"},
        ]
        result = _normalize_messages_for_rails(messages, ["output"])
        assert len(result) == 3
        assert result[0] == {"role": "user", "content": ""}


class TestGetContentByRole:
    def test_get_user_content(self):
        messages = [{"role": "user", "content": "hello"}]
        assert _get_last_content_by_role(messages, "user") == "hello"

    def test_get_assistant_content(self):
        messages = [{"role": "assistant", "content": "hi there"}]
        assert _get_last_content_by_role(messages, "assistant") == "hi there"

    def test_returns_last_matching_role(self):
        messages = [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
        ]
        assert _get_last_content_by_role(messages, "user") == "second"

    def test_role_not_found_returns_empty(self):
        messages = [{"role": "system", "content": "Be helpful"}]
        assert _get_last_content_by_role(messages, "user") == ""

    def test_empty_messages_returns_empty(self):
        assert _get_last_content_by_role([], "user") == ""

    def test_missing_content_returns_empty(self):
        messages = [{"role": "user"}]
        assert _get_last_content_by_role(messages, "user") == ""


class TestGetBlockingRail:
    def test_no_log_returns_none(self):
        response = GenerationResponse(response="hello")
        response.log = None
        assert _get_blocking_rail(response) is None

    def test_empty_activated_rails_returns_none(self):
        response = GenerationResponse(response="hello")
        response.log = GenerationLog(activated_rails=[])
        assert _get_blocking_rail(response) is None

    def test_no_blocking_rail_returns_none(self):
        response = GenerationResponse(response="hello")
        rail = ActivatedRail(type="input", name="test rail", stop=False)
        response.log = GenerationLog(activated_rails=[rail])
        assert _get_blocking_rail(response) is None

    def test_blocking_rail_returns_name(self):
        response = GenerationResponse(response="hello")
        rail = ActivatedRail(type="input", name="content safety", stop=True)
        response.log = GenerationLog(activated_rails=[rail])
        assert _get_blocking_rail(response) == "content safety"

    def test_multiple_rails_returns_first_blocking(self):
        response = GenerationResponse(response="hello")
        rail1 = ActivatedRail(type="input", name="rail1", stop=False)
        rail2 = ActivatedRail(type="input", name="rail2", stop=True)
        rail3 = ActivatedRail(type="output", name="rail3", stop=True)
        response.log = GenerationLog(activated_rails=[rail1, rail2, rail3])
        assert _get_blocking_rail(response) == "rail2"


class TestGetResponseContent:
    def test_string_response(self):
        response = GenerationResponse(response="hello world")
        assert _get_last_response_content(response) == "hello world"

    def test_list_response_with_content(self):
        response = GenerationResponse(response=[{"role": "assistant", "content": "hello"}])
        assert _get_last_response_content(response) == "hello"

    def test_list_response_multiple_messages(self):
        response = GenerationResponse(
            response=[
                {"role": "assistant", "content": "first"},
                {"role": "assistant", "content": "second"},
            ]
        )
        assert _get_last_response_content(response) == "second"

    def test_empty_list_response(self):
        response = GenerationResponse(response=[])
        assert _get_last_response_content(response) == ""

    def test_list_response_missing_content(self):
        response = GenerationResponse(response=[{"role": "assistant"}])
        assert _get_last_response_content(response) == ""


class TestContentListStatus:
    @check_entry_points
    @pytest.mark.parametrize("direction,role", [("input", "user"), ("output", "assistant")])
    @pytest.mark.parametrize(
        "content",
        [
            [],
            [{"type": "text", "text": "hello"}],
            [
                {"type": "text", "text": "hello"},
                {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
            ],
        ],
    )
    def test_unchanged_list_passes_with_string_content(self, entry_point, direction, role, content):
        rails = self._rails(direction, "$unchanged = True")
        result = run_check(rails, entry_point, [{"role": role, "content": content}], rail_types=[RailType(direction)])
        assert result.status == RailStatus.PASSED
        assert result.content == str(content)
        assert isinstance(result.content, str)

    @check_entry_points
    @pytest.mark.parametrize(
        "direction,role,variable", [("input", "user", "user_message"), ("output", "assistant", "bot_message")]
    )
    @pytest.mark.parametrize("field", ["text", "image_url"])
    def test_nested_rewrite_is_modified(self, entry_point, direction, role, variable, field):
        rails = self._rails(direction, "$result = execute rewrite")
        content = [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "https://example.com/original.png"}},
        ]
        original = deepcopy(content)
        expected = deepcopy(content)
        if field == "text":
            expected[0]["text"] = "masked"
        else:
            expected[1]["image_url"]["url"] = "https://example.com/replaced.png"

        async def rewrite(context):
            blocks = context[variable]
            if field == "text":
                blocks[0]["text"] = "masked"
            else:
                blocks[1]["image_url"]["url"] = "https://example.com/replaced.png"
            return ActionResult(return_value=True, context_updates={variable: blocks})

        rails.register_action(rewrite)
        result = run_check(rails, entry_point, [{"role": role, "content": content}], rail_types=[RailType(direction)])
        assert result.status == RailStatus.MODIFIED
        assert result.content == str(expected)
        assert result.content != str(original)

    @check_entry_points
    @pytest.mark.parametrize("direction,role", [("input", "user"), ("output", "assistant")])
    def test_blocking_takes_precedence(self, entry_point, direction, role):
        rails = self._rails(direction, "bot refuse to respond\n  stop")
        result = run_check(
            rails,
            entry_point,
            [{"role": role, "content": [{"type": "text", "text": "hello"}]}],
            rail_types=[RailType(direction)],
        )
        assert result.status == RailStatus.BLOCKED
        assert result.content == "I'm sorry, I can't respond to that."
        assert result.rail == "test rail"

    @staticmethod
    def _rails(direction, body):
        return LLMRails(
            RailsConfig.from_content(
                yaml_content=f"models: []\nrails:\n  {direction}:\n    flows: [test rail]\n",
                colang_content=f"define flow test rail\n  {body}\n",
            )
        )


@pytest.fixture
def mock_rails():
    config = RailsConfig.from_content(
        """
        define flow input rail
          if $user_message == "block"
            bot refuse to respond
            stop
          else if $user_message == "modify"
            $user_message = "modified input"

        define flow output rail
          if $bot_message == "block output"
            bot refuse to respond
            stop
          else if $bot_message == "modify output"
            $bot_message = "modified output"
        """,
        """
        rails:
            input:
                flows:
                    - input rail
            output:
                flows:
                    - output rail
        """,
    )
    return LLMRails(config)


class TestCheckAsyncIntegration:
    @check_entry_points
    @pytest.mark.parametrize("stage", ["input", "output"])
    @pytest.mark.parametrize("parallel", [False, True])
    @pytest.mark.parametrize("failure", ["exception", "outcome", "missing"])
    def test_action_failure_sets_typed_failure_flag(self, entry_point, stage, parallel, failure):
        config = RailsConfig.from_content(
            colang_content=(
                "define flow broken rail\n"
                "  $result = execute broken_check\n"
                "  if $result.is_blocked\n"
                "    bot refuse to respond\n"
                "    stop\n"
                "define flow other rail\n"
                "  $result = execute other_check\n"
            ),
            config={
                "models": [],
                "rails": {stage: {"flows": ["broken rail", "other rail"], "parallel": parallel}},
            },
        )
        rails = LLMRails(config)
        calls = []

        async def broken_check():
            calls.append(True)
            if failure == "outcome":
                return RailOutcome.failure(reason="internal-action-failure")
            raise RuntimeError("internal-action-failure")

        async def other_check():
            return RailOutcome.allow()

        if failure != "missing":
            rails.register_action(broken_check, name="broken_check")
        rails.register_action(other_check, name="other_check")
        messages = [{"role": "user", "content": "hello"}]
        if stage == "output":
            messages.append({"role": "assistant", "content": "answer"})
        result = run_check(rails, entry_point, messages, rail_types=[RailType(stage)])

        assert calls == ([] if failure == "missing" else [True])
        assert result.status == RailStatus.BLOCKED
        assert result.failed is True
        assert "internal error" in result.content
        assert "internal-action-failure" not in result.content

        rails.register_action(other_check, name="broken_check")
        next_result = run_check(rails, entry_point, messages, rail_types=[RailType(stage)])
        assert next_result.status == RailStatus.PASSED
        assert next_result.failed is False

    @pytest.mark.asyncio
    async def test_execution_failure_survives_without_generation_log(self, monkeypatch):
        config = RailsConfig.from_content(
            colang_content="define flow broken input\n  $result = execute broken_check\n",
            config={"models": [], "rails": {"input": {"flows": ["broken input"]}}},
        )
        rails = LLMRails(config)

        async def broken_check():
            return RailOutcome.failure(reason="private detail")

        rails.register_action(broken_check, name="broken_check")
        generate = rails.generate_async

        async def without_log(**kwargs):
            assert not kwargs["options"]["log"].get("internal_events")
            response = await generate(**kwargs)
            response.log = None
            assert "_action_failed" not in response.model_dump()
            return response

        monkeypatch.setattr(rails, "generate_async", without_log)
        result = await rails.check_async([{"role": "user", "content": "hello"}])

        assert result.status == RailStatus.BLOCKED
        assert result.failed
        assert "private detail" not in result.content

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content", ["hello", "block", "modify"])
    async def test_legacy_results_do_not_report_typed_failures(self, mock_rails, content):
        result = await mock_rails.check_async([{"role": "user", "content": content}])

        assert result.failed is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parallel", [False, True])
    async def test_policy_block_is_not_a_failure_despite_message_or_metadata(self, parallel):
        config = RailsConfig.from_content(
            colang_content=(
                'define bot refuse to respond\n  "I\'m sorry, an internal error has occurred."\n'
                "define flow block rail\n"
                "  $result = execute block_check\n"
                "  if $result.is_blocked\n"
                "    bot refuse to respond\n"
                "    stop\n"
            ),
            config={"models": [], "rails": {"input": {"flows": ["block rail"], "parallel": parallel}}},
        )
        rails = LLMRails(config)

        async def block_check():
            return RailOutcome.block(metadata={"failed": True, "is_success": False})

        rails.register_action(block_check, name="block_check")
        result = await rails.check_async([{"role": "user", "content": "hello"}])
        assert result.status == RailStatus.BLOCKED
        assert "internal error" in result.content
        assert result.failed is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [LLMCallException("provider failure"), asyncio.CancelledError()])
    async def test_check_preserves_escaping_exceptions(self, error):
        config = RailsConfig.from_content(
            colang_content="define flow broken input\n  $result = execute broken_check\n",
            config={"models": [], "rails": {"input": {"flows": ["broken input"]}}},
        )
        rails = LLMRails(config)

        async def broken_check():
            raise error

        rails.register_action(broken_check, name="broken_check")
        with pytest.raises(type(error)) as caught:
            await rails.check_async([{"role": "user", "content": "hello"}])
        assert caught.value is error

    @pytest.mark.asyncio
    async def test_checks_do_not_grow_events_history_cache(self, mock_rails):
        """A long-lived instance serving checks must not keep one cache entry per call."""
        for i in range(5):
            await mock_rails.check_async([{"role": "user", "content": f"hello {i}"}])
            await mock_rails.check_async(
                [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": f"hello {i}"}]
            )
        assert mock_rails.events_history_cache == {}

    @pytest.mark.asyncio
    async def test_input_passed(self, mock_rails):
        messages = [{"role": "user", "content": "hello"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED
        assert result.content == "hello"
        assert result.rail is None

    @pytest.mark.asyncio
    async def test_input_blocked(self, mock_rails):
        messages = [{"role": "user", "content": "block"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.BLOCKED
        assert result.rail is not None

    @pytest.mark.asyncio
    async def test_blocked_has_no_reason(self, mock_rails):
        """LLMRails names the blocking rail but reports no reason for the block."""
        messages = [{"role": "user", "content": "block"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.BLOCKED
        assert result.reason is None

    @pytest.mark.asyncio
    async def test_input_modified(self, mock_rails):
        messages = [{"role": "user", "content": "modify"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.MODIFIED
        assert result.content == "modified input"
        assert result.rail is None

    @pytest.mark.asyncio
    async def test_output_passed(self, mock_rails):
        messages = [{"role": "assistant", "content": "hello"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED
        assert result.content == "hello"
        assert result.rail is None

    @pytest.mark.asyncio
    async def test_output_blocked(self, mock_rails):
        messages = [{"role": "assistant", "content": "block output"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.BLOCKED
        assert result.rail is not None

    @pytest.mark.asyncio
    async def test_output_modified(self, mock_rails):
        messages = [{"role": "assistant", "content": "modify output"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.MODIFIED
        assert result.content == "modified output"
        assert result.rail is None

    @pytest.mark.asyncio
    async def test_input_output_both_passed(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED

    @pytest.mark.asyncio
    async def test_input_output_input_blocked(self, mock_rails):
        messages = [
            {"role": "user", "content": "block"},
            {"role": "assistant", "content": "hi there"},
        ]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.BLOCKED

    @pytest.mark.asyncio
    async def test_input_output_output_blocked(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
        ]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.BLOCKED

    @pytest.mark.asyncio
    async def test_input_output_input_modified_returns_passed(self, mock_rails):
        messages = [
            {"role": "user", "content": "modify"},
            {"role": "assistant", "content": "hi there"},
        ]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED
        assert result.content == "hi there"

    @pytest.mark.asyncio
    async def test_no_user_or_assistant_returns_passed(self, mock_rails):
        messages = [{"role": "system", "content": "Be helpful"}]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED
        assert result.content == "Be helpful"

    @pytest.mark.asyncio
    async def test_empty_messages_returns_passed(self, mock_rails):
        result = await mock_rails.check_async([])
        assert result.status == RailStatus.PASSED
        assert result.content == ""

    @pytest.mark.asyncio
    async def test_with_system_and_user(self, mock_rails):
        messages = [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "hello"},
        ]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED

    @pytest.mark.asyncio
    async def test_with_context_and_user(self, mock_rails):
        messages = [
            {"role": "context", "content": {"key": "value"}},
            {"role": "user", "content": "hello"},
        ]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED

    @pytest.mark.asyncio
    async def test_complex_conversation(self, mock_rails):
        messages = [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "how are you"},
            {"role": "assistant", "content": "fine"},
        ]
        result = await mock_rails.check_async(messages)
        assert result.status == RailStatus.PASSED
        assert result.content == "fine"

    def test_check_sync_wrapper(self, mock_rails):
        messages = [{"role": "user", "content": "hello"}]
        result = mock_rails.check(messages)
        assert result.status == RailStatus.PASSED
        assert result.content == "hello"


class TestCheckAsyncExplicitRails:
    @pytest.mark.asyncio
    async def test_explicit_input_rails_only(self, mock_rails):
        messages = [{"role": "user", "content": "hello"}]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT])
        assert result.status == RailStatus.PASSED
        assert result.content == "hello"

    @pytest.mark.asyncio
    async def test_explicit_output_rails_only(self, mock_rails):
        messages = [{"role": "assistant", "content": "hello"}]
        result = await mock_rails.check_async(messages, rail_types=[RailType.OUTPUT])
        assert result.status == RailStatus.PASSED
        assert result.content == "hello"

    @pytest.mark.asyncio
    async def test_explicit_input_blocks(self, mock_rails):
        messages = [{"role": "user", "content": "block"}]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT])
        assert result.status == RailStatus.BLOCKED
        assert result.rail is not None

    @pytest.mark.asyncio
    async def test_explicit_output_blocks(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.OUTPUT])
        assert result.status == RailStatus.BLOCKED
        assert result.rail is not None

    @pytest.mark.asyncio
    async def test_explicit_input_skips_output_rail(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT])
        assert result.status == RailStatus.PASSED

    @pytest.mark.asyncio
    async def test_explicit_output_skips_input_rail(self, mock_rails):
        messages = [
            {"role": "user", "content": "block"},
            {"role": "assistant", "content": "hello"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.OUTPUT])
        assert result.status == RailStatus.PASSED

    @pytest.mark.asyncio
    async def test_explicit_both_rails(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT, RailType.OUTPUT])
        assert result.status == RailStatus.PASSED

    @pytest.mark.asyncio
    async def test_explicit_both_rails_input_blocked(self, mock_rails):
        messages = [
            {"role": "user", "content": "block"},
            {"role": "assistant", "content": "hi there"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT, RailType.OUTPUT])
        assert result.status == RailStatus.BLOCKED

    @pytest.mark.asyncio
    async def test_explicit_both_rails_output_blocked(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT, RailType.OUTPUT])
        assert result.status == RailStatus.BLOCKED

    @pytest.mark.asyncio
    async def test_explicit_input_modified(self, mock_rails):
        messages = [{"role": "user", "content": "modify"}]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT])
        assert result.status == RailStatus.MODIFIED
        assert result.content == "modified input"

    @pytest.mark.asyncio
    async def test_explicit_output_modified(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "modify output"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.OUTPUT])
        assert result.status == RailStatus.MODIFIED
        assert result.content == "modified output"

    @pytest.mark.asyncio
    async def test_none_rails_uses_auto_detection(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
        ]
        result = await mock_rails.check_async(messages, rail_types=None)
        assert result.status == RailStatus.BLOCKED

    @pytest.mark.asyncio
    async def test_explicit_input_with_tool_messages_skips_output(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
            {"role": "tool", "content": "tool result", "tool_call_id": "t1"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.INPUT])
        assert result.status != RailStatus.BLOCKED

    @pytest.mark.asyncio
    async def test_explicit_output_with_system_message(self, mock_rails):
        messages = [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]
        result = await mock_rails.check_async(messages, rail_types=[RailType.OUTPUT])
        assert result.status == RailStatus.PASSED
        assert result.content == "hi there"

    def test_check_sync_with_explicit_rails(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
        ]
        result = mock_rails.check(messages, rail_types=[RailType.INPUT])
        assert result.status == RailStatus.PASSED

    def test_check_sync_with_none_rails(self, mock_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "block output"},
        ]
        result = mock_rails.check(messages, rail_types=None)
        assert result.status == RailStatus.BLOCKED


class TestUnsatisfiableRailTypes:
    @pytest.fixture
    def input_only_rails(self):
        config = RailsConfig.from_content(
            """
            define flow input rail
              if $user_message == "block"
                bot refuse to respond
                stop
            """,
            """
            rails:
                input:
                    flows:
                        - input rail
            """,
        )
        return LLMRails(config)

    @pytest.mark.asyncio
    async def test_unsatisfiable_output_raises(self, input_only_rails):
        messages = [{"role": "user", "content": "hello"}]
        with pytest.raises(RailTypeNotConfiguredError, match="output"):
            await input_only_rails.check_async(messages, rail_types=[RailType.OUTPUT])

    @pytest.mark.asyncio
    async def test_satisfiable_input_succeeds(self, input_only_rails):
        messages = [{"role": "user", "content": "hello"}]
        result = await input_only_rails.check_async(messages, rail_types=[RailType.INPUT])
        assert result.status == RailStatus.PASSED

    @pytest.mark.asyncio
    async def test_auto_detect_skips_validation(self, input_only_rails):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        result = await input_only_rails.check_async(messages)
        assert result.status == RailStatus.PASSED


_TOOL_RAIL_TYPE_REQUESTS = pytest.mark.parametrize(
    ("rail_types", "unsupported"),
    [
        ([RailType.TOOL_CALL], "tool_call"),
        ([RailType.TOOL_RESULT], "tool_result"),
        ([RailType.INPUT, RailType.TOOL_CALL], "tool_call"),
        ([RailType.TOOL_RESULT, RailType.TOOL_CALL, RailType.TOOL_CALL], "tool_call, tool_result"),
    ],
    ids=["tool_call", "tool_result", "input_and_tool_call", "both_tool_types_repeated"],
)


class TestToolRailTypesAreNotSupported:
    """LLMRails check() runs input and output rails only, so a tool rail type fails loud instead of passing."""

    @check_entry_points
    @_TOOL_RAIL_TYPE_REQUESTS
    def test_tool_rail_types_raise(self, mock_rails, entry_point, rail_types, unsupported):
        """``check`` and ``check_async`` name each unsupported tool rail type once, in sorted order."""
        with pytest.raises(RailTypeNotSupportedError) as excinfo:
            run_check(mock_rails, entry_point, [{"role": "user", "content": "hello"}], rail_types=rail_types)
        assert str(excinfo.value) == f"LLMRails supports input and output rails only, not {unsupported}"

    @check_entry_points
    @pytest.mark.parametrize("rail_types", [None, [RailType.INPUT]], ids=["auto_detected", "input"])
    def test_tools_raise(self, mock_rails, entry_point, rail_types):
        """Both entry points raise ``RailTypeNotSupportedError`` for ``tools``, which only a tool-call check reads."""
        with pytest.raises(RailTypeNotSupportedError, match="tools"):
            run_check(mock_rails, entry_point, [{"role": "user", "content": "hello"}], rail_types=rail_types, tools=[])


@pytest.fixture
def no_main_llm_config():
    return RailsConfig.from_content(
        """
        define flow input rail
          if $user_message == "block"
            bot refuse to respond
            stop

        define flow output rail
          if $bot_message == "block output"
            bot refuse to respond
            stop
        """,
        """
        rails:
            input:
                flows:
                    - input rail
            output:
                flows:
                    - output rail
        """,
    )


USER_MSG = [{"role": "user", "content": "hello"}]
ASSISTANT_MSG = [{"role": "assistant", "content": "hello"}]
USER_ASSISTANT_MSG = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]

NO_MAIN_LLM_WARNING = "No main LLM specified in the config and no LLM provided via constructor."


class TestNoMainLLMWarning:
    def test_init_logs_info_not_warning(self, no_main_llm_config, caplog):
        with caplog.at_level(logging.INFO, logger="nemoguardrails.rails.llm.llmrails"):
            LLMRails(no_main_llm_config)
        matches = [r for r in caplog.records if NO_MAIN_LLM_WARNING in r.message]
        assert len(matches) == 1
        assert matches[0].levelno == logging.INFO

    @pytest.mark.parametrize(
        "messages, rail_types",
        [
            pytest.param(USER_MSG, None, id="auto-input"),
            pytest.param(ASSISTANT_MSG, None, id="auto-output"),
            pytest.param(USER_ASSISTANT_MSG, None, id="auto-both"),
            pytest.param(USER_MSG, [RailType.INPUT], id="explicit-input"),
            pytest.param(ASSISTANT_MSG, [RailType.OUTPUT], id="explicit-output"),
            pytest.param(USER_ASSISTANT_MSG, [RailType.INPUT, RailType.OUTPUT], id="explicit-both"),
        ],
    )
    @pytest.mark.asyncio
    async def test_check_async_does_not_warn(self, no_main_llm_config, caplog, messages, rail_types):
        rails = LLMRails(no_main_llm_config)
        with caplog.at_level(logging.WARNING, logger="nemoguardrails.rails.llm.llmrails"):
            await rails.check_async(messages, rail_types=rail_types)
        assert NO_MAIN_LLM_WARNING not in caplog.text
