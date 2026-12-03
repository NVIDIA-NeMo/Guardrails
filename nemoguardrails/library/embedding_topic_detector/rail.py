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
)

CHECK = ActionRef(
    name="embedding_topic_check", target="nemoguardrails.library.embedding_topic_detector.actions:embedding_topic_check"
)
CHECK_TOOL_CALL = ActionRef(
    name="embedding_topic_check_tool_call",
    target="nemoguardrails.library.embedding_topic_detector.actions:embedding_topic_check_tool_call",
)
CHECK_TOOL_RESULT = ActionRef(
    name="embedding_topic_check_tool_result",
    target="nemoguardrails.library.embedding_topic_detector.actions:embedding_topic_check_tool_result",
)

RAIL = RailManifest(
    name="embedding_topic_detector",
    metadata=RailMetadata(
        display_name="Embedding Topic Detector",
        description="Matches text against topic examples using local embeddings.",
        categories=("input", "output", "tool_call", "tool_result"),
        capabilities=("allow", "block", "classify"),
        tags=("built-in", "embeddings", "topic"),
        docs_url="docs/configure-rails/guardrail-catalog/embedding-topic-detector.mdx",
    ),
    spec=RailSpec(
        config_schema=RailConfigSchema(
            key="embedding_topic_detector",
            spec=ConfigSpecRef(target="nemoguardrails.library.embedding_topic_detector.rail_config:build_config_spec"),
        ),
        actions=RailActions(refs=(CHECK, CHECK_TOOL_CALL, CHECK_TOOL_RESULT)),
        flows=RailFlows(
            flow_names=(
                "embedding topic check input",
                "embedding topic check output",
                "embedding topic check tool call",
                "embedding topic check tool result",
            )
        ),
        surfaces=(
            RailSurface(
                name="embedding topic check input",
                direction=RailDirection.INPUT,
                action=CHECK,
                bindings=(
                    Binding.literal("source", "input"),
                    Binding.context("text", "user_message"),
                    Binding.surface_param("policy", "policy"),
                ),
            ),
            RailSurface(
                name="embedding topic check output",
                direction=RailDirection.OUTPUT,
                action=CHECK,
                bindings=(
                    Binding.literal("source", "output"),
                    Binding.context("text", "bot_message"),
                    Binding.surface_param("policy", "policy"),
                ),
            ),
            RailSurface(
                name="embedding topic check tool call",
                direction=RailDirection.TOOL_CALL,
                action=CHECK_TOOL_CALL,
                bindings=(
                    Binding.surface_param("policy", "policy"),
                    Binding.surface_param("argument_name", "argument"),
                    Binding.context("tool_call", "tool_call"),
                    Binding.context("tool_definition", "tool_definition"),
                ),
            ),
            RailSurface(
                name="embedding topic check tool result",
                direction=RailDirection.TOOL_RESULT,
                action=CHECK_TOOL_RESULT,
                bindings=(
                    Binding.context("tool_result", "tool_result"),
                    Binding.surface_param("policy", "policy"),
                ),
            ),
        ),
        requirements=RailRequirements(
            models=(
                ModelRequirement(
                    type="embeddings",
                    required=True,
                    description="Local model selected by each policy's embedding_engine and embedding_model settings. "
                    "SentenceTransformers requires sentence-transformers and torch; FastEmbed is included.",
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
