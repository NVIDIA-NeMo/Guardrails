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

"""Shared text checking with input, output, and tool adapters."""

import asyncio
import logging

from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.guardrails.tool_schema import Tool, ToolResult, tool_call_validation
from nemoguardrails.rails.llm.config import RailsConfig
from nemoguardrails.types import ToolCall

log = logging.getLogger(__name__)


class EmbeddingTopicError(RuntimeError):
    """Topic matching failed; this is not a non-match."""


@action(is_system_action=True)
async def embedding_topic_check(source: str, text: str, config: RailsConfig, policy: str) -> RailOutcome:
    if source not in ("input", "output", "tool_call", "tool_result"):
        raise EmbeddingTopicError("Invalid embedding topic source.")
    policies = config.rails.config.embedding_topic_detector or {}
    settings = policies.get(policy)
    if settings is None:
        raise EmbeddingTopicError("The selected embedding topic policy is not configured.")
    if not isinstance(text, str):
        raise EmbeddingTopicError("Embedding topic checks require text.")
    if not text.strip():
        return RailOutcome.block(reason="Empty text cannot establish topic membership.")

    try:
        result = await asyncio.get_running_loop().run_in_executor(
            settings._runtime.embedding.executor, settings._runtime.match, settings, text
        )
    except ImportError:
        # Imports can also fail inside model code; never forward arbitrary text.
        package = "sentence-transformers" if settings.embedding_engine == "SentenceTransformers" else "fastembed"
        raise EmbeddingTopicError(
            f"Embedding topic matching failed. Check provider dependencies: `pip install {package}`."
        ) from None
    except Exception as exc:
        # Provider exception messages may contain checked text or download credentials.
        log.error("Embedding topic matching failed (%s).", type(exc).__name__)
        raise EmbeddingTopicError("Embedding topic matching failed.") from None

    metadata = {
        "policy": policy,
        "matched": result.matched,
        "topic": result.topic,
        "score": result.score,
        "threshold": settings.threshold,
        "mode": settings.mode,
        "source": source,
    }
    allowed = result.matched == (settings.mode == "allowlist")
    return (
        RailOutcome.allow(metadata=metadata)
        if allowed
        else RailOutcome.block(reason="Text does not satisfy the topic policy.", metadata=metadata)
    )


@action(is_system_action=True)
@tool_call_validation
async def embedding_topic_check_tool_call(
    tool_call: ToolCall, tool_definition: Tool | None, argument_name: str, config: RailsConfig, policy: str
) -> RailOutcome:
    if not argument_name or argument_name not in tool_call.function.arguments:
        raise EmbeddingTopicError("Embedding topic checks require the selected tool argument.")
    return await embedding_topic_check("tool_call", tool_call.function.arguments[argument_name], config, policy)


@action(is_system_action=True)
async def embedding_topic_check_tool_result(tool_result: ToolResult, config: RailsConfig, policy: str) -> RailOutcome:
    if not isinstance(tool_result.content, str):
        raise EmbeddingTopicError("Embedding topic checks require a plain-text tool result.")
    return await embedding_topic_check("tool_result", tool_result.content, config, policy)
