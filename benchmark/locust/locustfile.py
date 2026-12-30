#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Locust workloads for chat completions and direct guardrail checks.

Run directly with ``locust -f /path/to/benchmark/locust/locustfile.py`` or via
the ``python -m benchmark.locust`` CLI.
"""

import os
import sys
from itertools import count
from pathlib import Path

from locust import HttpUser, constant, events, task
from locust.runners import WorkerRunner

# locust loads standalone files outside the package, so add the repository root
# to keep absolute imports working.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmark.locust.checks import (  # noqa: E402
    CHECKS_CONFIG_ENV,
    CHECKS_PATH,
    build_message,
    build_request,
    decision_status,
    expected_decision,
)
from benchmark.locust.locust_models import LocustConfig  # noqa: E402

checks_profile = os.environ.get(CHECKS_CONFIG_ENV)
checks_config = LocustConfig.model_validate_json(checks_profile) if checks_profile is not None else None
user_indices = count()


@events.test_start.add_listener
def reset_user_indices(environment, **kwargs) -> None:
    global user_indices
    user_indices = count()


class GuardrailsUser(HttpUser):
    """Send requests back to back using the selected workload."""

    wait_time = constant(0)

    def on_start(self) -> None:
        self.config_id = os.getenv("LOCUST_CONFIG_ID", "default")
        self.model = os.getenv("LOCUST_MODEL", "mock-llm")
        self.message = os.getenv("LOCUST_MESSAGE", "Hello, what can you do?")

        if checks_config is not None:
            user_index = next(user_indices)
            runner = self.environment.runner
            if isinstance(runner, WorkerRunner):
                user_index = user_index * checks_config.locust_processes + runner.worker_index
            self.expected_status = expected_decision(checks_config.traffic, checks_config.trigger_status, user_index)
            prefix = checks_config.allow_message if self.expected_status == "passed" else checks_config.trigger_message
            self.check_payload = build_request(
                checks_config.config_id, checks_config.model, build_message(prefix, checks_config.payload_bytes)
            )

    @task
    def send_request(self) -> None:
        if checks_config is None:
            self.chat_completion()
        else:
            self.check(checks_config.checks_timeout)

    def chat_completion(self) -> None:
        """
        Send a Guardrails chat completion request (/v1/chat/completions)
        """
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": self.message}],
            "guardrails": {"config_id": self.config_id},
        }

        with self.client.post(
            "/v1/chat/completions",
            json=payload,
            timeout=60,
            catch_response=True,
            name="/v1/chat/completions",
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Got status code {response.status_code}: {response.text}")

    def check(self, timeout: int) -> None:
        with self.client.post(CHECKS_PATH, json=self.check_payload, timeout=timeout, catch_response=True) as response:
            if response.status_code == 0:
                outcome, failure = "transport_error", str(response.error or "No HTTP response")
            elif response.status_code != 200:
                outcome, failure = "http_error", f"Got HTTP status {response.status_code}"
            else:
                try:
                    decision = decision_status(response.json())
                except ValueError:
                    decision = None
                if decision is None:
                    outcome, failure = "service_error", "Response did not contain a valid guardrail decision"
                elif decision != self.expected_status:
                    outcome, failure = "unexpected", f"Expected {self.expected_status}, got {decision}"
                else:
                    outcome, failure = decision, None

            response.request_meta = {**response.request_meta, "name": f"{CHECKS_PATH}/{outcome}"}
            if failure is None:
                response.success()
            else:
                response.failure(failure)
