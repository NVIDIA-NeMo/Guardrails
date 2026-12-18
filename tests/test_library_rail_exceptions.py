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

from nemoguardrails import RailsConfig
from nemoguardrails.actions.rail_outcome import RailOutcome
from tests.utils import TestChat


async def _block(**kwargs):
    return RailOutcome.block(metadata={"policy_violations": ["S1"]})


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("rail", ["content safety", "clavata"])
def test_colang_1_block_exception(rail, direction):
    model = " $model=main" if rail == "content safety" else ""
    config = RailsConfig.from_content(
        yaml_content=f"""
        enable_rails_exceptions: true
        models:
          - type: main
            engine: openai
            model: placeholder
        rails:
          {direction}:
            flows:
              - {rail} check {direction}{model}
        prompts:
          - task: content_safety_check_{direction} $model=main
            content: "Check text"
        """
    )
    chat = TestChat(config, llm_completions=["private reply"])
    if rail == "content safety":
        chat.app.register_action(_block, name=f"content_safety_check_{direction}")
        expected_type = f"ContentSafetyCheck{direction.title()}Exception"
        expected_message = (
            f"{direction.title()} not allowed. The {direction} was blocked by the "
            f"'content safety check {direction}' flow."
        )
    else:
        chat.app.register_action(_block, name="ClavataCheckAction")
        expected_type = "ClavataPolicyMatchException"
        expected_message = f"Interaction blocked by clavata check on {direction}."

    result = chat.app.generate(messages=[{"role": "user", "content": "private request"}])
    assert result["role"] == "exception"
    assert result["content"]["type"] == expected_type
    assert result["content"]["message"] == expected_message


@pytest.mark.parametrize(
    "library,flow,action,event",
    [
        (
            "content_safety",
            'content safety check output "content_safety"',
            "ContentSafetyCheckOutputAction",
            {"type": "ContentSafetyCheckOutputException"},
        ),
        (
            "clavata",
            'clavata check for "private text" "my-policy"',
            "ClavataCheckAction",
            {
                "type": "ClavataPolicyMatchException",
                "message": "Interaction blocked by clavata check with policy=my-policy",
            },
        ),
    ],
)
def test_colang_2_block_exception(library, flow, action, event):
    config = RailsConfig.from_content(
        yaml_content="colang_version: 2.x\nenable_rails_exceptions: true",
        colang_content=f"""
        import core
        import nemoguardrails.library.{library}

        flow main
          user said something
          {flow}
        """,
    )
    # Invoke the parameterized Clavata flow only with the explicit arguments above.
    for definition in config.flows:
        if definition.name == "clavata check for":
            definition.decorators = [d for d in definition.decorators if d.name != "active"]
    chat = TestChat(config, llm_completions=[])
    chat.app.register_action(_block, name=action)
    chat.user("hello")
    chat.bot(event)
