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

"""Shared model selection and construction for runtime adapters.

Configured models retain their selected framework's ownership contract. An
injected main model is borrowed. This module neither closes models nor resets
frameworks; managed runtime lifetimes must be wired separately.
"""

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Sequence, Tuple

from nemoguardrails.exceptions import InvalidModelConfigurationError
from nemoguardrails.llm.cache import CacheInterface, LFUCache
from nemoguardrails.llm.models.initializer import init_llm_model
from nemoguardrails.rails.llm.config import Model
from nemoguardrails.types import LLMModel

if TYPE_CHECKING:
    from nemoguardrails.library.decision_model.model import SystemOneModel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelResourcePlan:
    """Validated selection with a single configured or injected main model."""

    main: Model | LLMModel | None
    specialized_configs: Tuple[Model, ...]
    cache_configs: Tuple[Model, ...]

    @property
    def main_config(self) -> Optional[Model]:
        return self.main if isinstance(self.main, Model) else None

    @property
    def main_model(self) -> Optional[LLMModel]:
        return None if isinstance(self.main, Model) else self.main

    @property
    def model_configs(self) -> Tuple[Model, ...]:
        """Configured models in construction order, excluding an injected main."""
        main_config = self.main_config
        return ((main_config,) if main_config is not None else ()) + self.specialized_configs


@dataclass
class ModelResources:
    """Constructed models and fresh caches for one runtime's action bindings."""

    main_model: Optional[LLMModel]
    specialized_models: Dict[str, LLMModel]
    caches: Dict[str, CacheInterface]


def split_decision_models(models: Sequence[Model]) -> tuple[list[Model], dict[str, "SystemOneModel"]]:
    """Build action-only decision adapters and retain chat configurations for resource selection."""
    chat_configs = []
    decision_models = {}
    for model in models:
        if model.engine == "system_one":
            from nemoguardrails.library.decision_model.model import SystemOneModel

            if model.type in {"main", "embeddings", "jailbreak_detection"}:
                raise InvalidModelConfigurationError("System One requires a dedicated decision model type.")
            if not model.model or not model.model.strip():
                raise InvalidModelConfigurationError(f"`model` field must be set for model type '{model.type}'.")
            decision_models[model.type] = SystemOneModel(model)
        else:
            chat_configs.append(model)
            # When types overlap, the last configuration supplies the action binding.
            if model.type in decision_models:
                del decision_models[model.type]
    return chat_configs, decision_models


def resolve_model_resources(
    models: Sequence[Model],
    *,
    main_model: Optional[LLMModel] = None,
) -> ModelResourcePlan:
    """Select and validate resources without constructing models or reading secrets.

    Embeddings are managed separately. Jailbreak detection can own a rail
    cache without using a generation model.
    The first configured main wins, unless a caller supplies one.
    """
    main: Model | LLMModel | None = main_model
    specialized_configs = []
    cache_configs = []
    for model in models:
        if model.type == "main":
            if main is None:
                main = model
        elif model.type not in {"embeddings", "jailbreak_detection"}:
            specialized_configs.append(model)
        if model.type not in {"main", "embeddings"} and model.cache and model.cache.enabled:
            _validate_model_cache(model)
            cache_configs.append(model)

    plan = ModelResourcePlan(
        main=main,
        specialized_configs=tuple(specialized_configs),
        cache_configs=tuple(cache_configs),
    )
    for model in plan.model_configs:
        if not model.model or not model.model.strip():
            raise InvalidModelConfigurationError(f"`model` field must be set for model type '{model.type}'.")

    return plan


def prepare_model_kwargs(model: Model) -> Dict[str, Any]:
    """Resolve an optional environment credential without mutating configuration."""
    kwargs = dict(model.parameters or {})
    if model.api_key_env_var:
        api_key = os.environ.get(model.api_key_env_var)
        if api_key:
            kwargs["api_key"] = api_key
    return kwargs


def _validate_model_cache(model: Model) -> None:
    assert model.cache is not None
    if model.cache.maxsize <= 0:
        raise ValueError(
            f"Invalid cache maxsize for model '{model.type}': {model.cache.maxsize}. "
            "Capacity must be greater than 0. Skipping cache creation."
        )


def _create_model_cache(model: Model) -> LFUCache:
    """Create a per-runtime cache using the configured capacity and statistics."""
    assert model.cache is not None
    stats_logging_interval = None
    if model.cache.stats.enabled and model.cache.stats.log_interval is not None:
        stats_logging_interval = model.cache.stats.log_interval
    cache = LFUCache(
        maxsize=model.cache.maxsize,
        track_stats=model.cache.stats.enabled,
        stats_logging_interval=stats_logging_interval,
    )
    log.info("Created cache for model '%s' with maxsize %s", model.type, model.cache.maxsize)
    return cache


def build_model_resources(
    plan: ModelResourcePlan,
    *,
    main_mode: Optional[Literal["chat", "text"]] = None,
) -> ModelResources:
    """Construct through the selected framework, preserving legacy duplicate rules.

    Specialized models keep the first binding; caches keep the last enabled
    binding. Adapters may override the configured main mode for compatibility.
    """
    main_model = plan.main_model
    if plan.main_config is not None:
        config = plan.main_config
        assert config.model is not None
        main_model = init_llm_model(
            model_name=config.model,
            provider_name=config.engine,
            mode=main_mode if main_mode is not None else config.mode,
            kwargs=prepare_model_kwargs(config),
        )

    specialized_models = {}
    for config in plan.specialized_configs:
        assert config.model is not None
        model = init_llm_model(
            model_name=config.model,
            provider_name=config.engine,
            mode=config.mode,
            kwargs=prepare_model_kwargs(config),
        )
        specialized_models.setdefault(config.type, model)

    caches: Dict[str, CacheInterface] = {config.type: _create_model_cache(config) for config in plan.cache_configs}
    return ModelResources(main_model=main_model, specialized_models=specialized_models, caches=caches)
