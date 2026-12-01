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
    RailActions,
    RailConfigSchema,
    RailDirection,
    RailFlows,
    RailManifest,
    RailMetadata,
    RailPrivacy,
    RailSpec,
    RailSurface,
    TransformTarget,
)

DETECT_SECRETS = ActionRef(
    name="detect_secrets",
    target="nemoguardrails.library.secret_detection.actions:detect_secrets",
)
MASK_SECRETS = ActionRef(
    name="mask_secrets",
    target="nemoguardrails.library.secret_detection.actions:mask_secrets",
)
DETECT_TOOL_CALL_SECRETS = ActionRef(
    name="detect_tool_call_secrets",
    target="nemoguardrails.library.secret_detection.actions:detect_tool_call_secrets",
)
DETECT_TOOL_RESULT_SECRETS = ActionRef(
    name="detect_tool_result_secrets",
    target="nemoguardrails.library.secret_detection.actions:detect_tool_result_secrets",
)

RAIL = RailManifest(
    name="secret_detection",
    metadata=RailMetadata(
        display_name="Secret Detection",
        description=(
            "Zero-dependency detection and redaction of API keys, tokens, private keys, and credentials "
            "across inputs, outputs, retrieval chunks, tool calls, and tool results."
        ),
        categories=("input", "output", "retrieval", "tool_call", "tool_result"),
        capabilities=("block", "transform", "mask"),
        tags=("built-in", "secrets", "credentials", "redaction"),
        docs_url="docs/configure-rails/guardrail-catalog/community/secret-detection.mdx",
    ),
    spec=RailSpec(
        config_schema=RailConfigSchema(
            key="secret_detection",
            spec=ConfigSpecRef(target="nemoguardrails.library.secret_detection.rail_config:build_config_spec"),
        ),
        flows=RailFlows(
            flow_names=(
                "detect secrets on input",
                "mask secrets on input",
                "detect secrets on output",
                "mask secrets on output",
                "detect secrets on retrieval",
                "mask secrets on retrieval",
                "secret check tool call",
                "secret check tool result",
            )
        ),
        actions=RailActions(refs=(DETECT_SECRETS, MASK_SECRETS, DETECT_TOOL_CALL_SECRETS, DETECT_TOOL_RESULT_SECRETS)),
        surfaces=(
            RailSurface(
                name="detect secrets on input",
                direction=RailDirection.INPUT,
                action=DETECT_SECRETS,
                bindings=(Binding.literal("source", "input"), Binding.context("text", "user_message")),
            ),
            RailSurface(
                name="mask secrets on input",
                direction=RailDirection.INPUT,
                action=MASK_SECRETS,
                bindings=(Binding.literal("source", "input"), Binding.context("text", "user_message")),
                transform_target=TransformTarget.USER_MESSAGE,
            ),
            RailSurface(
                name="detect secrets on output",
                direction=RailDirection.OUTPUT,
                action=DETECT_SECRETS,
                bindings=(Binding.literal("source", "output"), Binding.context("text", "bot_message")),
            ),
            RailSurface(
                name="mask secrets on output",
                direction=RailDirection.OUTPUT,
                action=MASK_SECRETS,
                bindings=(Binding.literal("source", "output"), Binding.context("text", "bot_message")),
                transform_target=TransformTarget.BOT_MESSAGE,
            ),
            RailSurface(
                name="detect secrets on retrieval",
                direction=RailDirection.RETRIEVAL,
                action=DETECT_SECRETS,
                bindings=(Binding.literal("source", "retrieval"), Binding.context("text", "relevant_chunks")),
            ),
            RailSurface(
                name="mask secrets on retrieval",
                direction=RailDirection.RETRIEVAL,
                action=MASK_SECRETS,
                bindings=(Binding.literal("source", "retrieval"), Binding.context("text", "relevant_chunks")),
                transform_target=TransformTarget.RELEVANT_CHUNKS,
            ),
            RailSurface(
                name="secret check tool call",
                direction=RailDirection.TOOL_CALL,
                action=DETECT_TOOL_CALL_SECRETS,
                bindings=(
                    Binding.literal("source", "tool_call"),
                    Binding.surface_param("argument_name", "argument", required=False),
                    Binding.context("tool_call", "tool_call"),
                    Binding.context("tool_definition", "tool_definition"),
                ),
            ),
            RailSurface(
                name="secret check tool result",
                direction=RailDirection.TOOL_RESULT,
                action=DETECT_TOOL_RESULT_SECRETS,
                bindings=(
                    Binding.literal("source", "tool_result"),
                    Binding.context("tool_call", "tool_call"),
                    Binding.context("tool_result", "tool_result"),
                ),
            ),
        ),
        privacy=RailPrivacy(),
    ),
)
