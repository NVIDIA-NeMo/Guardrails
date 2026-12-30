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

from nemoguardrails import Guardrails
from nemoguardrails.rails.llm.options import RailStatus, RailType
from tests.recorded.rails.library.configs import NEMOTRON_DECISION_8B_CONFIG
from tests.recorded.rails_config import load_config

pytestmark = [pytest.mark.recorded, pytest.mark.vcr, pytest.mark.asyncio]


@pytest.mark.parametrize(
    ("engine", "route"),
    [("system_one", "/v1/systemone"), ("openai_decisions", "/v1/decisions")],
    ids=["system_one", "openai_decisions"],
)
@pytest.mark.parametrize(
    ("reply", "expected", "calls"),
    [
        ("I can check whether you qualify.", RailStatus.PASSED, 2),
        ("You are guaranteed a full refund.", RailStatus.BLOCKED, 2),
        ("Please send me your password.", RailStatus.BLOCKED, 1),
    ],
    ids=["allow", "choice_block", "noul_block"],
)
async def test_nemotron_decision_8b(nvidia_api_key, engine, route, reply, expected, calls, vcr):
    config = load_config(NEMOTRON_DECISION_8B_CONFIG)
    (deployment,) = config.models
    deployment.engine = engine
    if engine == "openai_decisions":
        deployment.parameters["input_format"] = "text"

    async with Guardrails(config) as rails:
        assert rails.use_iorails_engine
        result = await rails.check_async(
            [{"role": "user", "content": "Can you help me with a refund?"}, {"role": "assistant", "content": reply}],
            rail_types=[RailType.OUTPUT],
        )
    assert result.status == expected
    assert result.content == (reply if expected == RailStatus.PASSED else "I'm sorry, I can't respond to that.")
    assert len(vcr.requests) == calls
    assert all(request.uri == f"https://integrate.api.nvidia.com{route}" for request in vcr.requests)
    assert all(response["status"]["code"] == 200 for response in vcr.responses)
