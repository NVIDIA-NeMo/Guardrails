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

"""Configuration-scoped preparation, executed entirely in a worker thread."""

from _thread import LockType
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np

from nemoguardrails.embeddings.providers.base import EmbeddingModel
from nemoguardrails.embeddings.providers.registry import EmbeddingProviderRegistry
from nemoguardrails.library.embedding_topic_detector.matching import (
    ALGORITHMS,
    Matcher,
    MatchResult,
    normalized_vectors,
)

if TYPE_CHECKING:
    from nemoguardrails.library.embedding_topic_detector.rail_config import EmbeddingTopicDetector


@dataclass(frozen=True)
class PreparedTopic:
    matcher: Matcher
    dimension: int


@dataclass
class SharedEmbeddingModel:
    model: EmbeddingModel | None = None
    lock: LockType = field(default_factory=Lock, repr=False)


@dataclass
class TopicRuntime:
    embedding: SharedEmbeddingModel = field(default_factory=SharedEmbeddingModel)
    prepared: PreparedTopic | None = None

    def __deepcopy__(self, memo: dict) -> "TopicRuntime":
        # IORails copies config for synchronous calls. Share immutable preparation,
        # and its lock, rather than copying model clients or thread primitives.
        return self

    def match(self, settings: "EmbeddingTopicDetector", text: str) -> MatchResult:
        with self.embedding.lock:
            if self.embedding.model is None:
                provider = EmbeddingProviderRegistry().get(settings.embedding_engine)
                self.embedding.model = provider(embedding_model=settings.embedding_model)
            model = self.embedding.model
            if self.prepared is None:
                self.prepared = self._prepare(settings, model)
            prepared = self.prepared
            query = normalized_vectors(model.encode([text]), 1, prepared.dimension)[0]
            result = prepared.matcher.match(query, settings.threshold)
            if not isinstance(result, MatchResult):
                raise TypeError("Embedding algorithms must return MatchResult.")
            return result

    @staticmethod
    def _prepare(settings: "EmbeddingTopicDetector", model: EmbeddingModel) -> PreparedTopic:
        texts = [text for _, group in settings.examples for text in group]
        topics = tuple(topic for topic, group in settings.examples for _ in group)
        vectors = []
        for start in range(0, len(texts), settings.batch_size):
            batch = texts[start : start + settings.batch_size]
            encoded = model.encode(batch)
            # Validate each batch before combining; missing rows must not shift labels.
            dimension = vectors[0].shape[1] if vectors else None
            vectors.append(normalized_vectors(encoded, len(batch), dimension))
        matrix = np.concatenate(vectors)
        matrix.setflags(write=False)
        matcher = ALGORITHMS[settings.algorithm](matrix, topics)
        return PreparedTopic(matcher, matrix.shape[1])
