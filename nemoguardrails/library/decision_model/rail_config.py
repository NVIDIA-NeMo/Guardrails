# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Named decision rules for input and output decision rails."""

from typing import Literal, Optional

from pydantic import ConfigDict, field_validator, model_validator

from nemoguardrails.manifests.config_schema import Field, RailConfigBaseModel, RailConfigSpec, rail_field


class _Question(RailConfigBaseModel):
    model_config = ConfigDict(extra="forbid")
    instructions: str = Field(min_length=1, description="Instructions for the decision model.")

    @field_validator("instructions")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("instructions must not be blank")
        return value


class NoulQuestionConfig(_Question):
    """A yes/no question whose answer is a probability."""

    type: Literal["noul"]


class ChoiceQuestionConfig(_Question):
    """A question answered by selecting one of the declared labels."""

    type: Literal["choice"]
    choices: dict[str, str] = Field(min_length=2)

    @field_validator("choices")
    @classmethod
    def _nonblank_choices(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not label.strip() or not description.strip() for label, description in value.items()):
            raise ValueError("Choice labels and descriptions must not be blank.")
        return value


class ProbabilityBlockCondition(RailConfigBaseModel):
    model_config = ConfigDict(extra="forbid")
    probability_at_least: float = Field(ge=0.0, le=1.0, description="Block at or above this probability.")


class ChoiceBlockCondition(RailConfigBaseModel):
    model_config = ConfigDict(extra="forbid")
    choice_in: list[str] = Field(min_length=1, description="Block when the selected label is in this list.")


class DecisionRule(RailConfigBaseModel):
    model_config = ConfigDict(extra="forbid")
    question: NoulQuestionConfig | ChoiceQuestionConfig = Field(discriminator="type")
    block_if: ProbabilityBlockCondition | ChoiceBlockCondition

    @model_validator(mode="after")
    def validate_block_condition(self):
        if isinstance(self.question, ChoiceQuestionConfig) and isinstance(self.block_if, ChoiceBlockCondition):
            if not set(self.block_if.choice_in) <= self.question.choices.keys():
                raise ValueError("choice_in must reference declared choices.")
        elif not (
            isinstance(self.question, NoulQuestionConfig) and isinstance(self.block_if, ProbabilityBlockCondition)
        ):
            raise ValueError("block_if must match the question type.")
        return self


class DecisionModelConfig(RailConfigBaseModel):
    """Rules selected by each flow's $rule parameter."""

    model_config = ConfigDict(extra="forbid")
    rules: dict[str, DecisionRule] = Field(min_length=1, description="Named decision rules.")
    fail_open: bool = Field(default=False, description="Allow text on provider failure instead of blocking.")

    @field_validator("rules")
    @classmethod
    def _nonblank_names(cls, value: dict[str, DecisionRule]) -> dict[str, DecisionRule]:
        if any(not name.strip() for name in value):
            raise ValueError("rule names must not be blank")
        return value


def build_config_spec() -> RailConfigSpec:
    return RailConfigSpec(
        annotation=Optional[DecisionModelConfig],
        field_info=rail_field(default=None, description="Configuration for the decision model rail."),
        exports={
            "DecisionModelConfig": DecisionModelConfig,
            "DecisionRule": DecisionRule,
            "ProbabilityBlockCondition": ProbabilityBlockCondition,
            "NoulQuestionConfig": NoulQuestionConfig,
            "ChoiceQuestionConfig": ChoiceQuestionConfig,
            "ChoiceBlockCondition": ChoiceBlockCondition,
        },
    )
