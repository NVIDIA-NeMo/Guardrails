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

from unittest.mock import AsyncMock, patch

import pytest

pytest.importorskip("openai", reason="openai is required for server tests")
from fastapi.testclient import TestClient

from nemoguardrails.colang.v1_0.runtime.runtime import RuntimeV1_0
from nemoguardrails.rails import LLMRails
from nemoguardrails.rails.llm.config import RailsConfig
from nemoguardrails.server import api
from nemoguardrails.testing.fake_model import FakeLLMModel

client = TestClient(api.app)

ACTIONS_SERVER_URL = "http://127.0.0.1:9"
MARKER_TEXT = "outside-directory-marker"
MESSAGE = "hello there"

LOOKUP_RAIL_YAML = "models: []\nrails:\n  input:\n    flows:\n      - lookup input\n"
LOOKUP_RAIL_CO = "define flow lookup input\n  execute lookup(query=$user_message)\n"
INLINE_LOOKUP_FLOWS = [
    {
        "id": "lookup input",
        "elements": [{"_type": "run_action", "action_name": "lookup", "action_params": {"query": "$user_message"}}],
    }
]


class Server:
    """Server-side configs plus a record of every LLMRails the server builds and every local `lookup` call."""

    def __init__(self, configs):
        self.configs = configs
        self.built = []
        self.local_calls = []

    def build_rails(self, config, verbose=False):
        self.built.append(config)
        rails = LLMRails(config, llm=FakeLLMModel(responses=["ok"] * 4), verbose=verbose)

        async def lookup(query=None):
            self.local_calls.append(query)
            return True

        rails.register_action(lookup, name="lookup")
        return rails

    @property
    def loaded_paths(self):
        return [config.config_path for config in self.built]


def _write_lookup_config(path, extra_yaml=""):
    path.mkdir(parents=True)
    (path / "config.yml").write_text(LOOKUP_RAIL_YAML + extra_yaml)
    (path / "rails.co").write_text(LOOKUP_RAIL_CO)


def _request_body(guardrails=None):
    return {"model": "test", "messages": [{"role": "user", "content": MESSAGE}], "guardrails": guardrails or {}}


def _check(guardrails=None, params=None):
    return client.post("/v1/checks", json=_request_body(guardrails), params=params)


def _assert_inline_config_ignored(response, server):
    assert response.status_code == 200
    assert server.loaded_paths == [str(server.configs / "default")]


@pytest.fixture
def server(tmp_path, monkeypatch):
    configs = tmp_path / "configs"
    _write_lookup_config(configs / "default")
    _write_lookup_config(configs / "remote", f"actions_server_url: {ACTIONS_SERVER_URL}\n")
    state = Server(configs)
    monkeypatch.delenv("DEFAULT_CONFIG_ID", raising=False)
    monkeypatch.setattr(api.app, "rails_config_path", str(configs))
    monkeypatch.setattr(api.app, "single_config_mode", False)
    monkeypatch.setattr(api.app, "default_config_id", "default")
    monkeypatch.setattr(api, "LLMRails", state.build_rails)
    api.llm_rails_instances.clear()
    yield state
    api.llm_rails_instances.clear()


@pytest.fixture
def remote_calls():
    with patch.object(RuntimeV1_0, "_get_action_resp", new_callable=AsyncMock, return_value=({}, "success")) as spy:
        yield spy


@pytest.fixture
def outside(tmp_path):
    """A directory outside the config root whose YAML, kb and Colang carry a marker and whose config.py leaves one."""
    path = tmp_path / "outside"
    (path / "kb").mkdir(parents=True)
    (path / "config.yml").write_text(f"models: []\ninstructions:\n- type: general\n  content: {MARKER_TEXT}\n")
    (path / "kb" / "notes.md").write_text(f"# Notes\n\n{MARKER_TEXT}\n")
    (path / "extra.co").write_text(f'define user ask marker\n  "{MARKER_TEXT}"\n')
    executed = tmp_path / "config_py_ran"
    (path / "config.py").write_text(f"import pathlib\n\npathlib.Path({str(executed)!r}).mkdir()\n")
    return path, executed


def test_checks_ignores_inline_import_paths(server, outside):
    """An inline config naming a server directory in import_paths neither loads that directory nor runs its config.py."""
    path, executed = outside

    with patch.object(RailsConfig, "from_content", wraps=RailsConfig.from_content) as from_content:
        response = _check({"config": {"models": [], "import_paths": [str(path)]}})

    assert not executed.exists()
    from_content.assert_not_called()
    assert all(MARKER_TEXT not in repr(config) for config in server.built)
    _assert_inline_config_ignored(response, server)


def test_checks_inline_config_without_default_config_is_rejected(server, outside, monkeypatch):
    """Without a server default config, a request carrying only an inline config gets 422 and loads nothing."""
    path, executed = outside
    monkeypatch.setattr(api.app, "default_config_id", None)

    response = _check({"config": {"models": [], "import_paths": [str(path)]}})

    assert response.status_code == 422
    assert not executed.exists()
    assert server.built == []


@pytest.mark.usefixtures("server")
def test_checks_inline_import_paths_do_not_reveal_whether_a_directory_exists(outside, tmp_path):
    """Inline import_paths naming an existing and a missing directory get identical responses."""
    path, _ = outside

    existing = _check({"config": {"models": [], "import_paths": [str(path)]}})
    missing = _check({"config": {"models": [], "import_paths": [str(tmp_path / "missing")]}})

    assert (existing.status_code, existing.json()) == (missing.status_code, missing.json())


@pytest.mark.parametrize("source", ["body", "query"])
def test_checks_ignores_request_supplied_actions_server_url(server, remote_calls, source):
    """An actions_server_url from the request body or query string never routes a rail's action to that server."""
    if source == "body":
        inline = {
            "models": [],
            "actions_server_url": ACTIONS_SERVER_URL,
            "rails": {"input": {"flows": ["lookup input"]}},
            "flows": INLINE_LOOKUP_FLOWS,
        }
        response = _check({"config": inline})
    else:
        response = _check(params={"actions_server_url": ACTIONS_SERVER_URL})

    remote_calls.assert_not_awaited()
    assert server.local_calls == [MESSAGE]
    _assert_inline_config_ignored(response, server)


def test_checks_server_config_actions_server_url_reaches_actions_server(server, remote_calls):
    """A server-side config's actions_server_url still routes the rail's action to the actions server."""
    response = _check({"config_id": "remote"})

    assert response.status_code == 200
    remote_calls.assert_awaited_once()
    _, action_name, action_params = remote_calls.await_args.args
    assert (action_name, action_params) == ("lookup", {"query": MESSAGE})
    assert server.local_calls == []


@pytest.mark.parametrize(("route", "rejected_status"), [("/v1/checks", 422), ("/v1/chat/completions", 400)])
@pytest.mark.parametrize("config_id", ["..", "../configs", "default/..", "a/b", "a\\b", "/absolute"])
def test_config_id_outside_the_config_root_is_rejected(server, route, rejected_status, config_id):
    """A config_id containing a path separator or `..` is rejected before any config loads."""
    with patch.object(api.RailsConfig, "from_path", wraps=api.RailsConfig.from_path) as from_path:
        response = client.post(route, json=_request_body({"config_id": config_id}))

    assert response.status_code == rejected_status
    from_path.assert_not_called()
    assert server.built == []


@pytest.mark.parametrize("route", ["/v1/checks", "/v1/chat/completions"])
def test_empty_config_id_loads_the_default_config(server, route):
    """An empty config_id loads the server's default config, never the config root itself."""
    response = client.post(route, json=_request_body({"config_id": ""}))

    assert response.status_code == 200
    assert server.loaded_paths == [str(server.configs / "default")]
