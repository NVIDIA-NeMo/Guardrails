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

from benchmark.locust.checks import build_message, build_request, decision_status, expected_decision


def test_build_message_pads_to_exact_utf8_byte_count():
    message = build_message("é", 5)

    assert len(message.encode("utf-8")) == 5
    assert message == "é   "


def test_build_message_rejects_prefix_larger_than_payload():
    with pytest.raises(ValueError, match="message is larger than payload_bytes"):
        build_message("long", 3)


def test_build_request_uses_plural_config_ids_for_checks():
    request = build_request("pii-mask", "test-model", "hello")

    assert request == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "guardrails": {"config_ids": ["pii-mask"]},
    }


def test_decision_status_accepts_only_documented_results():
    assert decision_status({"status": "passed"}) == "passed"
    assert decision_status({"status": "modified"}) == "modified"
    assert decision_status({"status": "blocked"}) == "blocked"
    assert decision_status({"status": "success"}) is None
    assert decision_status([]) is None


def test_mixed_traffic_assigns_one_trigger_per_ten_users():
    decisions = [expected_decision("mixed", "blocked", user_index) for user_index in range(50)]

    assert decisions.count("passed") == 45
    assert decisions.count("blocked") == 5
    assert decisions[9] == "blocked"
    assert decisions[10] == "passed"
