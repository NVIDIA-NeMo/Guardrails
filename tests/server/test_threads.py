# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import hashlib
import logging
import os
from typing import Optional

import pytest

pytest.importorskip("openai", reason="openai is required for server tests")
from fastapi.testclient import TestClient
from starlette.requests import Request

from nemoguardrails.server import api
from nemoguardrails.server.api import register_datastore
from nemoguardrails.server.datastore.memory_store import MemoryStore

register_datastore(MemoryStore())
client = TestClient(api.app)

THREAD_ID = "0123456789abcdef-thread"
SCOPE_ENV = "NEMO_GUARDRAILS_THREAD_SCOPE_HEADER"


@pytest.fixture(scope="function", autouse=True)
def setup_test_env():
    original_path = api.app.rails_config_path
    original_engine = os.environ.get("MAIN_MODEL_ENGINE")
    api.app.rails_config_path = os.path.join(os.path.dirname(__file__), "..", "test_configs", "simple_server")
    os.environ["MAIN_MODEL_ENGINE"] = "custom_llm"
    api.llm_rails_instances.clear()
    yield
    api.app.rails_config_path = original_path
    api.llm_rails_instances.clear()
    if original_engine is not None:
        os.environ["MAIN_MODEL_ENGINE"] = original_engine
    else:
        os.environ.pop("MAIN_MODEL_ENGINE", None)


@pytest.fixture
def store(monkeypatch):
    store = MemoryStore()
    monkeypatch.setattr(api, "datastore", store)
    return store


def say_hi(thread_id: Optional[str] = THREAD_ID, headers=None):
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"content": "hi", "role": "user"}],
            "guardrails": {"config_id": "config_1", "thread_id": thread_id},
        },
        headers=headers,
    )


def test_get():
    response = client.get("/v1/rails/configs")
    assert response.status_code == 200

    # Check that we have at least one config
    result = response.json()
    assert len(result) > 0


def test_1():
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [
                {
                    "content": "hi",
                    "role": "user",
                }
            ],
            "guardrails": {
                "config_id": "config_1",
                "thread_id": "as9d8f7s9d8f7a9s8df79asdf879",
            },
        },
    )
    assert response.status_code == 200
    res = response.json()
    assert "choices" in res
    assert "message" in res["choices"][0]
    assert res["choices"][0]["message"]["content"] == "Hello!"

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [
                {
                    "content": "hi",
                    "role": "user",
                }
            ],
            "guardrails": {
                "config_id": "config_1",
                "thread_id": "as9d8f7s9d8f7a9s8df79asdf879",
            },
        },
    )
    res = response.json()
    assert res["choices"][0]["message"]["content"] == "Hello again!"


@pytest.mark.parametrize(
    "thread_id, status_code",
    [
        (None, 200),  # thread_id is None
        ("a" * 16, 200),  # thread_id is a valid string
        ("abcd", 422),  # thread_id is too short
        ("a" * 256, 422),  # thread_id is too long
        (123, 422),  # thread_id is not a string
    ],
)
def test_thread_id(thread_id, status_code):
    guardrails_data = {"config_id": "config_1"}
    if thread_id is not None:
        guardrails_data["thread_id"] = thread_id
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o",
            "messages": [{"content": "hi", "role": "user"}],
            "guardrails": guardrails_data,
        },
    )
    assert response.status_code == status_code


@pytest.mark.parametrize(
    "stored",
    ["", "not json", "null", "5", '"hi"', '{"role": "user", "content": "hi"}', '["hi"]'],
    ids=["empty", "not-json", "null", "number", "string", "object", "list-of-strings"],
)
def test_invalid_stored_history_returns_500_and_is_kept(store, caplog, stored):
    """Stored thread history that is not a JSON list of message objects gets 500, stays stored, and is logged without the thread ID."""
    # Building the rails lowers root handler levels to WARNING, so build them before raising the capture level.
    say_hi(thread_id=None)
    caplog.set_level(logging.DEBUG)
    store.data["thread-" + THREAD_ID] = stored

    response = say_hi()

    assert response.status_code == 500
    assert response.json()["error"]["message"] == "The stored conversation thread is invalid."
    assert store.data == {"thread-" + THREAD_ID: stored}
    assert "Stored conversation thread history is not a JSON list of message objects." in caplog.text
    assert THREAD_ID not in caplog.text


def reply(response):
    assert response.status_code == 200
    return response.json()["choices"][0]["message"]["content"]


def test_scope_header_separates_callers_that_share_a_thread_id(store, monkeypatch):
    """With a scope header configured, each caller keeps its own history for the same thread_id, keyed by the SHA-256 of the raw header bytes, config and thread."""
    monkeypatch.setenv(SCOPE_ENV, "X-Authenticated-User")
    alice, zoe = "alice".encode(), "Zoë".encode()

    assert reply(say_hi(headers={"x-authenticated-user": alice})) == "Hello!"
    assert reply(say_hi(headers={"x-authenticated-user": zoe})) == "Hello!"
    assert reply(say_hi(headers={"x-authenticated-user": alice})) == "Hello again!"
    assert set(store.data) == {
        f"thread:{hashlib.sha256(alice).hexdigest()}:config_1:{THREAD_ID}",
        f"thread:{hashlib.sha256(zoe).hexdigest()}:config_1:{THREAD_ID}",
    }


@pytest.mark.parametrize(
    "headers",
    [[], [("X-Authenticated-User", "")], [("X-Authenticated-User", "alice"), ("X-Authenticated-User", "bob")]],
    ids=["missing", "empty", "repeated"],
)
def test_scope_header_needs_exactly_one_value(store, monkeypatch, headers):
    """With a scope header configured, a thread request without exactly one non-empty header value gets 400 and stores nothing."""
    monkeypatch.setenv(SCOPE_ENV, "X-Authenticated-User")

    response = say_hi(headers=headers)

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "thread_id requires a caller identity header on this server."
    assert store.data == {}


def test_scope_header_not_needed_without_thread_id(store, monkeypatch):
    """With a scope header configured, a request without thread_id needs no scope header and stores nothing."""
    monkeypatch.setenv(SCOPE_ENV, "X-Authenticated-User")

    assert reply(say_hi(thread_id=None)) == "Hello!"
    assert store.data == {}


@pytest.mark.parametrize("scope_header", [None, ""], ids=["unset", "empty"])
def test_without_scope_header_callers_share_a_thread_by_id(store, monkeypatch, scope_header):
    """Without a scope header configured, every caller with the same thread_id shares one history under thread-<thread_id>."""
    if scope_header is not None:
        monkeypatch.setenv(SCOPE_ENV, scope_header)

    assert reply(say_hi(headers={"x-authenticated-user": "alice"})) == "Hello!"
    assert reply(say_hi(headers={"x-authenticated-user": "bob"})) == "Hello again!"
    assert set(store.data) == {"thread-" + THREAD_ID}


def test_thread_id_without_scope_header_never_reaches_a_scoped_thread(store, monkeypatch):
    """A thread_id sent while no scope header is configured never reaches a thread stored under a scope header."""
    monkeypatch.setenv(SCOPE_ENV, "X-Authenticated-User")
    assert reply(say_hi(headers={"x-authenticated-user": "alice"})) == "Hello!"
    (scoped_key,) = store.data
    monkeypatch.delenv(SCOPE_ENV)
    lookalike_thread_id = scoped_key[len("thread-") :]

    assert reply(say_hi(thread_id=lookalike_thread_id)) == "Hello!"


@pytest.mark.parametrize(
    "first, second",
    [((["a"], "b:" + THREAD_ID), (["a:b"], THREAD_ID)), ((["a,b"], THREAD_ID), (["a", "b"], THREAD_ID))],
    ids=["colon", "comma"],
)
def test_scoped_key_keeps_config_sets_apart(monkeypatch, first, second):
    """With a scope header configured, one caller's key differs for different config sets, even when config IDs contain separators."""
    monkeypatch.setenv(SCOPE_ENV, "X-Authenticated-User")
    request = Request({"type": "http", "headers": [(b"x-authenticated-user", b"alice")]})

    assert api._thread_datastore_key(request, *first) != api._thread_datastore_key(request, *second)


@pytest.mark.skip(reason="Should only be run locally when Redis is available.")
def test_with_redis():
    from nemoguardrails.server.datastore.redis_store import RedisStore

    register_datastore(RedisStore("redis://localhost/1"))
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "content": "hi",
                    "role": "user",
                }
            ],
            "guardrails": {
                "config_id": "config_1",
                "thread_id": "as9d8f7s9d8f7a9s8df79asdf879",
            },
        },
    )
    assert response.status_code == 200
    res = response.json()
    assert len(res["messages"]) == 1
    assert res["messages"][0]["content"] == "Hello!"

    register_datastore(RedisStore("redis://localhost/1"))

    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "content": "hi",
                    "role": "user",
                }
            ],
            "guardrails": {
                "config_id": "config_1",
                "thread_id": "as9d8f7s9d8f7a9s8df79asdf879",
            },
        },
    )
    res = response.json()
    assert res["choices"][0]["message"]["content"] == "Hello again!"
