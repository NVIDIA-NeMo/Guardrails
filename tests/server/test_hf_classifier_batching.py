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

"""The normal HTTP server batches HF classifiers under either execution engine."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from nemoguardrails import Guardrails
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.library.hf_classifier import backends
from nemoguardrails.rails.llm.llmrails import LLMRails
from nemoguardrails.server import api


@pytest.mark.parametrize("runtime", [LLMRails, Guardrails], ids=["default-server", "iorails-opt-in"])
def test_yaml_batching_through_http_server(runtime, monkeypatch, tmp_path):
    directory = tmp_path / "batch"
    directory.mkdir()
    (directory / "config.yml").write_text("""models: []
rails:
  input:
    flows: [hf classifier check input $classifier=hap]
  config:
    hf_classifier:
      hap:
        engine: local
        model: /nonexistent/pr9-review
        blocked_labels: [toxic]
        request_batch_size: 2
        request_batch_wait_ms: 1000
""")
    monkeypatch.setattr(api, "LLMRails", runtime)
    monkeypatch.setattr(api, "llm_rails_instances", {})
    monkeypatch.setattr(api, "llm_rails_events_history_cache", {})
    monkeypatch.setattr(api.app, "rails_config_path", str(tmp_path))
    monkeypatch.setattr(api.app, "single_config_mode", False)
    monkeypatch.setattr(api.app, "auto_reload", False)
    monkeypatch.setattr(backends, "_pipelines", {})
    monkeypatch.setattr(backends, "_backend_instances", {})
    monkeypatch.setattr("nemoguardrails.guardrails.compiled_rail._is_installed", lambda _: True)
    calls = []

    def classify(texts, **kwargs):
        calls.append(texts)
        if isinstance(texts, list):
            return [[{"label": text, "score": 0.99}] for text in texts]
        return [{"label": texts, "score": 0.99}]

    monkeypatch.setattr(backends, "_get_or_create_pipeline", lambda *args: classify)
    with TestClient(api.app) as client:

        def check(text):
            return client.post(
                "/v1/checks",
                json={
                    "model": "",
                    "messages": [{"role": "user", "content": text}],
                    "guardrails": {"config_id": "batch", "rail_types": ["input"]},
                },
            )

        try:
            with ThreadPoolExecutor(max_workers=2) as threads:
                responses = list(threads.map(check, ["safe", "toxic"]))
            assert [response.status_code for response in responses] == [200, 200]
            assert [response.json()["status"] for response in responses] == ["passed", "blocked"]
            assert len(calls) == 1 and isinstance(calls[0], list), calls
        finally:
            for rails in api.llm_rails_instances.values():
                if isinstance(rails, Guardrails) and isinstance(rails.rails_engine, IORails):
                    client.portal.call(rails.rails_engine.stop)
