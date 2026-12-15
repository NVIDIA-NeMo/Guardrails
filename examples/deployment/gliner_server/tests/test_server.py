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

"""Tests for the GLiNER server's /v1/extract endpoint with a stub model."""

import pytest
from fastapi.testclient import TestClient
from gliner_server import server
from gliner_server.models import MAX_CHUNK_LENGTH, MAX_CHUNKS
from gliner_server.pii_utils import create_text_chunks


class StubModel:
    """Records the chunks it receives and finds no entities."""

    def __init__(self):
        self.received_chunks = []

    def inference(self, texts, **kwargs):
        self.received_chunks.append(texts)
        return [[] for _ in texts]


@pytest.fixture
def stub_model(monkeypatch):
    """Install a StubModel as the server's loaded model."""
    model = StubModel()
    monkeypatch.setattr(server, "model", model)
    return model


@pytest.fixture
def client():
    """Return a test client that skips the startup hook, so no real model loads."""
    return TestClient(server.app)


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"text": "hello world", "chunk_length": 8, "overlap": 8}, id="overlap-equals-chunk-length"),
        pytest.param({"text": "hello world", "chunk_length": 8, "overlap": 9}, id="overlap-above-chunk-length"),
        pytest.param({"text": "hello world", "chunk_length": 0, "overlap": 0}, id="zero-chunk-length"),
        pytest.param(
            {"text": "hello world", "chunk_length": MAX_CHUNK_LENGTH + 1, "overlap": 0},
            id="chunk-length-above-max",
        ),
        pytest.param(
            {"text": "A" * (MAX_CHUNKS + 1), "chunk_length": 1, "overlap": 0},
            id="text-above-chunk-limit",
        ),
    ],
)
def test_extract_rejects_invalid_chunking_before_inference(client, stub_model, body):
    """Invalid chunking parameters get a 422 and never reach the model."""
    response = client.post("/v1/extract", json=body)

    assert response.status_code == 422
    assert stub_model.received_chunks == []


def test_extract_validation_error_omits_request_text(client):
    """A 422 response states the validation error without echoing the request text."""
    body = {"text": "My SSN is 123-45-6789", "chunk_length": 8, "overlap": 8}

    response = client.post("/v1/extract", json=body)

    assert response.status_code == 422
    assert "overlap must be less than chunk_length" in response.json()["detail"][0]["msg"]
    assert "123-45-6789" not in response.text


def test_extract_sends_default_chunks_to_model(client, stub_model):
    """A valid request sends the model exactly the chunks create_text_chunks produces."""
    text = "X" * 500

    response = client.post("/v1/extract", json={"text": text})

    assert response.status_code == 200
    assert stub_model.received_chunks == [create_text_chunks(text)[0]]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
