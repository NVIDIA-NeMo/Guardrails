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

"""Pure vector matching. Algorithms own matching; the action owns allow/block."""

from dataclasses import dataclass
from math import isfinite
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class MatchResult:
    matched: bool
    topic: str
    score: float

    def __post_init__(self) -> None:
        if type(self.matched) is not bool or not self.topic or not isfinite(self.score):
            raise ValueError("Invalid embedding match result.")


class Matcher(Protocol):
    """Prepared algorithms must be immutable, deterministic, and free of I/O."""

    def __init__(self, vectors: NDArray[np.float64], topics: tuple[str, ...]) -> None: ...

    @staticmethod
    def validate_threshold(threshold: float) -> None: ...

    def match(self, query: NDArray[np.float64], threshold: float) -> MatchResult: ...


def normalized_vectors(vectors: object, count: int, dimension: int | None = None) -> NDArray[np.float64]:
    """Validate a provider batch and return an owned, normalized matrix."""
    matrix = np.array(vectors, dtype=np.float64, copy=True)
    if matrix.ndim != 2 or matrix.shape[0] != count or matrix.shape[1] == 0:
        raise ValueError("Embedding batch has an invalid shape.")
    if dimension is not None and matrix.shape[1] != dimension:
        raise ValueError("Embedding dimensions do not match.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(matrix).all() or not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("Embeddings must be finite and have nonzero norms.")
    matrix /= norms
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True, slots=True)
class NearestExample:
    """Cosine similarity >= threshold matches; ties select the first example."""

    vectors: NDArray[np.float64]
    topics: tuple[str, ...]

    @staticmethod
    def validate_threshold(threshold: float) -> None:
        if not -1 <= threshold <= 1:
            raise ValueError("Cosine similarity requires a threshold in [-1, 1].")

    def match(self, query: NDArray[np.float64], threshold: float) -> MatchResult:
        similarities = self.vectors @ query
        index = int(np.argmax(similarities))
        score = float(np.clip(similarities[index], -1.0, 1.0))
        # Normalizing and dotting identical vectors can round just below one.
        if 1.0 - score <= 8 * np.finfo(np.float64).eps:
            score = 1.0
        return MatchResult(score >= threshold, self.topics[index], score)


# Factories consume normalized example rows and one topic label per row.
ALGORITHMS: dict[str, type[Matcher]] = {
    "nearest_example": NearestExample,
}
