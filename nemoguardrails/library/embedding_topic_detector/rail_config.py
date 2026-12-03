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

"""Typed configuration for local embedding topic matching."""

from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import AfterValidator, BeforeValidator, ConfigDict, PlainSerializer, TypeAdapter, WithJsonSchema

from nemoguardrails.manifests.config_schema import (
    Field,
    PrivateAttr,
    RailConfigBaseModel,
    RailConfigSpec,
    model_validator,
    rail_field,
)

if TYPE_CHECKING:
    from nemoguardrails.library.embedding_topic_detector.runtime import TopicRuntime


def _example_items(value: object) -> tuple:
    if not isinstance(value, dict):
        raise ValueError("Examples must map topic names to example texts.")
    return tuple(value.items())


Examples = Annotated[
    tuple[tuple[str, tuple[str, ...]], ...],
    BeforeValidator(_example_items),
    WithJsonSchema(
        TypeAdapter(Annotated[dict[str, tuple[str, ...]], Field(min_length=1)]).json_schema(),
        mode="validation",
    ),
    # Pydantic 2.5 requires an inspectable serializer signature.
    PlainSerializer(lambda items: dict(items), return_type=dict[str, tuple[str, ...]]),
]


def _new_runtime() -> "TopicRuntime":
    from nemoguardrails.library.embedding_topic_detector.runtime import TopicRuntime

    return TopicRuntime()


class EmbeddingTopicDetector(RailConfigBaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    embedding_engine: Literal["FastEmbed", "SentenceTransformers"] = "FastEmbed"
    embedding_model: str = Field(default="all-MiniLM-L6-v2", min_length=1)
    algorithm: Literal["nearest_example"] = "nearest_example"
    threshold: float = Field(allow_inf_nan=False)
    mode: Literal["allowlist", "blocklist"] = "allowlist"
    examples: Examples = Field(min_length=1)
    batch_size: int = Field(default=32, ge=1, strict=True)

    _runtime: "TopicRuntime" = PrivateAttr(default_factory=_new_runtime)

    @model_validator(mode="after")
    def validate_settings(self) -> "EmbeddingTopicDetector":
        from nemoguardrails.library.embedding_topic_detector.matching import ALGORITHMS

        ALGORITHMS[self.algorithm].validate_threshold(self.threshold)
        if not self.embedding_model.strip():
            raise ValueError("An embedding model is required.")
        if any(
            not topic.strip() or not texts or any(not text.strip() for text in texts) for topic, texts in self.examples
        ):
            raise ValueError("Each topic requires a nonblank name and at least one nonblank example.")
        return self


def _share_models(policies: dict[str, EmbeddingTopicDetector]) -> dict[str, EmbeddingTopicDetector]:
    from nemoguardrails.library.embedding_topic_detector.runtime import SharedEmbeddingModel, TopicRuntime

    models: dict[tuple[str, str], SharedEmbeddingModel] = {}
    result = {}
    for name, settings in policies.items():
        key = (settings.embedding_engine, settings.embedding_model)
        if key not in models:
            models[key] = SharedEmbeddingModel()
        # Supplied config objects may already belong to another configuration.
        policy = settings.model_copy()
        policy._runtime = TopicRuntime(embedding=models[key])
        result[name] = policy
    return result


def build_config_spec() -> RailConfigSpec:
    return RailConfigSpec(
        annotation=Annotated[dict[str, EmbeddingTopicDetector], AfterValidator(_share_models)] | None,
        field_info=rail_field(default=None, description="Named embedding topic policies referenced by flows."),
        exports={"EmbeddingTopicDetector": EmbeddingTopicDetector},
    )
