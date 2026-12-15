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

"""Pydantic models for GLiNER server API."""

import math

from pydantic import BaseModel, Field, model_validator

# Bound how many chunks, and how long each, a single request can send to the model.
MAX_CHUNK_LENGTH = 4096
MAX_CHUNKS = 1000

# =============================================================================
# Core Entity Models
# =============================================================================


class EntitySpan(BaseModel):
    """Represents a detected entity with its position and metadata."""

    value: str
    suggested_label: str
    start_position: int  # inclusive - character index where entity starts
    end_position: int  # exclusive - character index where entity ends (Python slicing style)
    score: float


class GLiNERRequest(BaseModel):
    """Request model for GLiNER entity extraction."""

    text: str
    labels: list[str] | None = None  # None means use server defaults
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    chunk_length: int = Field(default=384, gt=0, le=MAX_CHUNK_LENGTH)
    overlap: int = Field(default=128, ge=0)
    flat_ner: bool = False

    @model_validator(mode="after")
    def _validate_chunking(self) -> "GLiNERRequest":
        if self.overlap >= self.chunk_length:
            raise ValueError("overlap must be less than chunk_length")
        chunk_count = math.ceil(len(self.text) / (self.chunk_length - self.overlap))
        if chunk_count > MAX_CHUNKS:
            raise ValueError(f"text splits into {chunk_count} chunks, but at most {MAX_CHUNKS} are allowed")
        return self


class GLiNERResponse(BaseModel):
    """Response model for GLiNER entity extraction."""

    entities: list[EntitySpan]  # List of entity spans with positions
    total_entities: int  # Total count of entities found
    tagged_text: str  # Tagged text with [entity](label) format


# =============================================================================
# Models Endpoint Models
# =============================================================================


class ModelInfo(BaseModel):
    """Model information for OpenAI-compatible models endpoint."""

    id: str
    object: str = "model"
    created: int
    owned_by: str = "gliner"


class ModelsResponse(BaseModel):
    """Response for models listing endpoint."""

    object: str = "list"
    data: list[ModelInfo]
