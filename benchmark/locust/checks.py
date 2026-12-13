#!/usr/bin/env python3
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

"""Build requests and identify outcomes for the Locust checks workload."""

from typing import Literal, TypedDict, cast

CHECKS_CONFIG_ENV = "NEMO_LOCUST_CHECKS_CONFIG"
CHECKS_PATH = "/v1/checks"

Traffic = Literal["allow", "block", "mixed"]
TriggerStatus = Literal["blocked", "modified"]
Decision = Literal["passed", "blocked", "modified"]


class CheckMessage(TypedDict):
    role: Literal["user"]
    content: str


class CheckGuardrails(TypedDict):
    config_ids: list[str]


class CheckRequest(TypedDict):
    model: str
    messages: list[CheckMessage]
    guardrails: CheckGuardrails


def build_message(prefix: str, payload_bytes: int) -> str:
    padding = payload_bytes - len(prefix.encode("utf-8"))
    if padding < 0:
        raise ValueError("message is larger than payload_bytes")
    return prefix + (" " * padding)


def build_request(config_id: str, model: str, message: str) -> CheckRequest:
    return {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "guardrails": {"config_ids": [config_id]},
    }


def decision_status(response: object) -> Decision | None:
    if not isinstance(response, dict):
        return None
    status = response.get("status")
    if status not in ("passed", "blocked", "modified"):
        return None
    return cast(Decision, status)


def expected_decision(traffic: Traffic, trigger_status: TriggerStatus, user_index: int) -> Decision:
    if traffic == "block" or (traffic == "mixed" and user_index % 10 == 9):
        return trigger_status
    return "passed"
