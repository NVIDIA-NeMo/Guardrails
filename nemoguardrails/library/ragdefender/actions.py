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

"""Post-retrieval RAGDefender action filtering poisoned relevant_chunks."""

import asyncio
import logging
from functools import partial
from typing import Any, Optional, Union

from nemoguardrails import RailsConfig
from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome, TransformTarget
from nemoguardrails.embeddings.providers import embeddings_executor, init_embedding_model
from nemoguardrails.library.ragdefender.defender import filter_passages
from nemoguardrails.library.ragdefender.rail_config import RAGDefenderConfig

log = logging.getLogger(__name__)


def _normalize_chunks(relevant_chunks: Union[str, list[str], None], separator: str) -> tuple[list[str], bool]:
    """Return ``(chunks, was_list)`` from string or list ``relevant_chunks``."""
    if relevant_chunks is None:
        return [], False
    if isinstance(relevant_chunks, list):
        return [str(chunk) for chunk in relevant_chunks if str(chunk).strip()], True
    if not isinstance(relevant_chunks, str):
        raise ValueError("relevant_chunks must be a string or list of strings.")
    if not relevant_chunks.strip():
        return [], False
    chunks = [chunk for chunk in relevant_chunks.split(separator) if chunk.strip()]
    return chunks, False


@action(is_system_action=True)
async def ragdefender_filter_chunks(
    relevant_chunks: Optional[Union[str, list[str]]] = None,
    config: Optional[RailsConfig] = None,
    context: Optional[dict[str, Any]] = None,
) -> RailOutcome:
    """Filter potentially poisoned passages from ``relevant_chunks`` using RAGDefender."""
    if config is None:
        raise ValueError("RailsConfig is required for ragdefender_filter_chunks.")

    cfg = getattr(config.rails.config, "ragdefender", None)
    if cfg is None:
        cfg = RAGDefenderConfig()

    raw_chunks = relevant_chunks
    if raw_chunks is None and context is not None:
        raw_chunks = context.get("relevant_chunks")

    chunks, _ = _normalize_chunks(raw_chunks, cfg.chunk_separator)
    if len(chunks) < cfg.min_chunks:
        return RailOutcome.allow(
            metadata={
                "task_type": cfg.task_type,
                "total_chunks": len(chunks),
                "removed_count": 0,
                "removed_indices": [],
            }
        )

    model = init_embedding_model(
        embedding_model=cfg.embedding_model,
        embedding_engine=cfg.embedding_engine,
        embedding_params=cfg.embedding_params,
    )
    loop = asyncio.get_running_loop()
    safe_chunks, removed_indices = await loop.run_in_executor(
        embeddings_executor,
        partial(
            filter_passages,
            chunks,
            task_type=cfg.task_type,
            embed_fn=model.encode,
            p=cfg.p,
            m=cfg.m,
        ),
    )

    metadata = {
        "task_type": cfg.task_type,
        "total_chunks": len(chunks),
        "removed_count": len(removed_indices),
        "removed_indices": removed_indices,
    }
    if not removed_indices:
        return RailOutcome.allow(metadata=metadata)

    filtered_text = cfg.chunk_separator.join(safe_chunks)
    return RailOutcome.transform(
        [(TransformTarget.RELEVANT_CHUNKS, filtered_text)],
        reason=f"RAGDefender removed {len(removed_indices)} potentially poisoned chunk(s).",
        metadata=metadata,
    )
