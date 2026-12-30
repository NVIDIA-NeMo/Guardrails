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

from nemoguardrails.manifests import (
    ActionRef,
    Binding,
    ConfigSpecRef,
    ModelRequirement,
    RailActions,
    RailConfigSchema,
    RailDirection,
    RailFlows,
    RailManifest,
    RailMetadata,
    RailPrivacy,
    RailRequirements,
    RailSpec,
    RailSurface,
    ServiceRequirement,
    TransformTarget,
)

FILTER_CHUNKS = ActionRef(
    name="ragdefender_filter_chunks",
    target="nemoguardrails.library.ragdefender.actions:ragdefender_filter_chunks",
)

RAIL = RailManifest(
    name="ragdefender",
    metadata=RailMetadata(
        display_name="RAGDefender",
        description="Post-retrieval rail that detects and removes poisoned chunks using RAGDefender (ACSAC 2025).",
        categories=("retrieval",),
        capabilities=("classify", "transform"),
        tags=("built-in", "retrieval", "rag", "embeddings", "poisoning"),
        docs_url="docs/configure-rails/guardrail-catalog/ragdefender.mdx",
    ),
    spec=RailSpec(
        config_schema=RailConfigSchema(
            key="ragdefender",
            spec=ConfigSpecRef(target="nemoguardrails.library.ragdefender.rail_config:build_config_spec"),
        ),
        flows=RailFlows(
            flow_names=("ragdefender filter chunks",),
        ),
        actions=RailActions(refs=(FILTER_CHUNKS,)),
        surfaces=(
            RailSurface(
                name="ragdefender filter chunks",
                direction=RailDirection.RETRIEVAL,
                action=FILTER_CHUNKS,
                bindings=(Binding.context("relevant_chunks", "relevant_chunks"),),
                transform_target=TransformTarget.RELEVANT_CHUNKS,
            ),
        ),
        requirements=RailRequirements(
            models=(
                ModelRequirement(
                    type="embeddings",
                    required=True,
                    description="Local model selected by ragdefender's embedding_engine and embedding_model settings. "
                    "FastEmbed is included; SentenceTransformers requires sentence-transformers and torch.",
                ),
            ),
            services=(
                ServiceRequirement(
                    name="Embedding model downloads",
                    required=False,
                    description="Downloads uncached model files from Hugging Face Hub or the model's configured source; "
                    "does not receive checked text or perform remote inference.",
                ),
            ),
        ),
        privacy=RailPrivacy(remote_services=("Embedding model downloads",)),
    ),
)
