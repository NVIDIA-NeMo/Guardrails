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

from typing import Any, Literal, Optional

from nemoguardrails.manifests.config_schema import Field, RailConfigBaseModel, RailConfigSpec, rail_field


class RAGDefenderConfig(RailConfigBaseModel):
    """Configuration for the RAGDefender post-retrieval poisoning defense rail."""

    task_type: Literal["single_hop", "multi_hop"] = Field(
        default="single_hop",
        description="Stage-1 grouping strategy: 'single_hop' (hierarchical clustering + TF-IDF vote) "
        "or 'multi_hop' (pairwise cosine concentration).",
    )
    embedding_engine: str = Field(
        default="FastEmbed",
        description="Embedding provider name registered in nemoguardrails.embeddings.providers.",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Embedding model identifier passed to the configured embedding_engine.",
    )
    embedding_params: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional keyword arguments forwarded to the embedding provider.",
    )
    p: int = Field(
        default=2,
        ge=1,
        description="Stage-2 frequency-score similarity weighting exponent (RAGDefender Eq. 6).",
    )
    m: int = Field(
        default=5,
        ge=1,
        description="Stage-1 number of top TF-IDF terms used for single_hop cluster selection (RAGDefender Eq. 1).",
    )
    min_chunks: int = Field(
        default=2,
        ge=2,
        description="Minimum number of retrieved chunks required before RAGDefender filtering runs.",
    )
    chunk_separator: str = Field(
        default="\n",
        description="Delimiter used to split and rejoin string-valued $relevant_chunks.",
    )


def build_config_spec() -> RailConfigSpec:
    return RailConfigSpec(
        annotation=Optional[RAGDefenderConfig],
        field_info=rail_field(
            default_factory=RAGDefenderConfig,
            description="Configuration for the RAGDefender post-retrieval chunk filtering rail.",
        ),
        exports={"RAGDefenderConfig": RAGDefenderConfig},
    )
