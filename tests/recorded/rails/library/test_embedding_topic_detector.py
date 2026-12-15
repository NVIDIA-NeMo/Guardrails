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

"""Required library entry: local inference has no provider wire traffic to record."""

import pytest

from nemoguardrails.rails.llm.options import RailStatus, RailType
from tests.embedding_topic_fixtures import topic_provider as topic_provider
from tests.recorded.rails.library.configs import EMBEDDING_TOPIC_CONFIG
from tests.recorded.rails.library.helpers import check_iorails

pytestmark = [pytest.mark.recorded, pytest.mark.asyncio]


@pytest.mark.parametrize("text,status", [("coffee", RailStatus.PASSED), ("other", RailStatus.BLOCKED)])
async def test_embedding_topic_public_check_contract(topic_provider, text, status):
    result = await check_iorails(EMBEDDING_TOPIC_CONFIG, [{"role": "user", "content": text}], (RailType.INPUT,))
    assert result.status == status
    if status == RailStatus.BLOCKED:
        assert result.rail == "embedding topic check input"
        assert result.content == "I'm sorry, I can't respond to that."
