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

"""An offline embedding provider; matching and engines remain real."""

import threading

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.embeddings.providers.base import EmbeddingModel
from nemoguardrails.embeddings.providers.registry import EmbeddingProviderRegistry
from tests.testing.embeddings import _vectorize


class HashEmbeddings(EmbeddingModel):
    def encode(self, documents):
        return [_vectorize(text) for text in documents]

    async def encode_async(self, documents):
        return self.encode(documents)


def prepare_hash_policies(config):
    """Use local hash embeddings while leaving policy preparation to the rail."""
    for settings in config.rails.config.embedding_topic_detector.values():
        if settings._runtime.embedding.model is None:
            settings._runtime.embedding.model = HashEmbeddings()
    return config


@pytest.fixture
def topic_provider(monkeypatch):
    class VectorProvider(EmbeddingModel):
        vectors = {"coffee": [1.0, 0.0], "tea": [0.0, 1.0], "other": [-1.0, -1.0]}
        calls = []
        threads = []
        instances = []
        started = threading.Event()
        release = threading.Event()
        release.set()
        failure = False

        def __init__(self, embedding_model, **kwargs):
            self.threads.append(threading.get_ident())
            self.instances.append(self)

        def encode(self, documents):
            self.threads.append(threading.get_ident())
            self.calls.append(tuple(documents))
            self.started.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError("Test provider was not released")
            if self.failure:
                raise RuntimeError("sensitive provider payload")
            return [self.vectors[text] for text in documents]

        async def encode_async(self, documents):
            raise AssertionError("The rail must offload the complete synchronous encoding")

    monkeypatch.setitem(EmbeddingProviderRegistry().items, "FastEmbed", VectorProvider)
    return VectorProvider


def topic_config(direction="input", **settings):
    return RailsConfig.from_content(
        config={
            "models": [],
            "rails": {
                "config": {
                    "embedding_topic_detector": {
                        "default": {
                            "threshold": 0.8,
                            "examples": {"drinks": ["coffee", "tea"]},
                            **settings,
                        }
                    }
                },
                direction: {"flows": [f"embedding topic check {direction} $policy=default"]},
            },
        }
    )
