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

"""Typed settings declared by the public rail factories."""

import pickle

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nemoguardrails import Guardrails, RailsConfig, input_rail, output_rail, tool_call_rail, tool_result_rail
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.rails.llm.options import RailStatus


class MessageLengthConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_chars: int = Field(default=2000, gt=0, strict=True)


class RequiredLimit(BaseModel):
    max_chars: int


def check_message_length(user_message, config):
    limit = config.rails.config.message_length.max_chars
    return RailOutcome.block() if len(user_message) > limit else RailOutcome.allow()


def test_directory_rail_uses_typed_settings_without_registration(tmp_path):
    (tmp_path / "rails").mkdir()
    (tmp_path / "rails/rail.py").write_text(
        f"""from nemoguardrails import input_rail

RAIL = input_rail(
    "check message length",
    action="check_message_length",
    target="{__name__}:check_message_length",
    config_key="message_length",
    config_schema="{__name__}:MessageLengthConfig",
)
"""
    )
    (tmp_path / "config.yml").write_text(
        """rails:
  input:
    flows: [check message length]
  config:
    message_length:
      max_chars: 1000
"""
    )
    config = RailsConfig.from_path(str(tmp_path))
    assert isinstance(config.rails.config.message_length, MessageLengthConfig)
    app = Guardrails(config, require_iorails=True)
    for size, expected in [(1000, RailStatus.PASSED), (1001, RailStatus.BLOCKED)]:
        assert app.check([{"role": "user", "content": "a" * size}]).status == expected


@pytest.mark.parametrize(
    ("factory", "selection"),
    [
        (input_rail, "input: {flows: [limit]}"),
        (output_rail, "output: {flows: [limit]}"),
        (tool_call_rail, "tool_call: {per_tool: {lookup: [limit]}}"),
        (tool_result_rail, "tool_result: {per_tool: {lookup: [limit]}}"),
    ],
)
def test_selected_rail_validates_missing_settings_against_its_model(factory, selection):
    def load(model):
        rail = factory("limit", config_key="message_length", config_schema=f"{__name__}:{model.__name__}")
        return RailsConfig.from_content(yaml_content=f"rails:\n  {selection}", rail_manifests=[rail])

    assert load(MessageLengthConfig).rails.config.message_length.max_chars == 2000
    with pytest.raises(ValidationError, match=r"rails\.config\.message_length\.max_chars"):
        load(RequiredLimit)


def test_unused_rail_does_not_require_its_settings_but_validates_explicit_values():
    rail = input_rail("limit", config_key="message_length", config_schema=f"{__name__}:RequiredLimit")
    RailsConfig.from_content(config={"rails": {"input": {"flows": []}}}, rail_manifests=[rail])
    with pytest.raises(ValidationError, match="max_chars"):
        RailsConfig.from_content(config={"rails": {"config": {"message_length": {}}}}, rail_manifests=[rail])


@pytest.mark.parametrize("settings", [{"max_chars": 0}, {"max_chars": True}, {"max_char": 12}])
def test_invalid_settings_fail_during_configuration_loading(settings):
    rail = input_rail("limit", config_key="message_length", config_schema=f"{__name__}:MessageLengthConfig")
    with pytest.raises(ValidationError, match="message_length"):
        RailsConfig.from_content(
            config={"rails": {"input": {"flows": ["limit"]}, "config": {"message_length": settings}}},
            rail_manifests=[rail],
        )


def test_typed_settings_survive_an_in_memory_round_trip():
    rail = input_rail("limit", config_key="message_length", config_schema=f"{__name__}:RequiredLimit")
    config = RailsConfig.from_content(
        yaml_content="rails: {input: {flows: [limit]}, config: {message_length: {max_chars: 1000}}}",
        rail_manifests=[rail],
    )
    restored = pickle.loads(pickle.dumps(Guardrails(config, require_iorails=True)))
    assert restored.config.rails.config.message_length == RequiredLimit(max_chars=1000)


def test_schema_reference_is_resolved_when_loading_the_configuration():
    rail = input_rail("limit", config_key="message_length", config_schema="builtins:str")
    with pytest.raises(TypeError, match="limit.*Pydantic"):
        RailsConfig.from_content(yaml_content="rails: {input: {flows: [limit]}}", rail_manifests=[rail])


def test_schema_and_key_must_be_provided_together():
    with pytest.raises(ValueError, match="config_key and config_schema"):
        input_rail("limit", config_key="message_length")
    with pytest.raises(ValueError, match="config_key and config_schema"):
        input_rail("limit", config_schema=f"{__name__}:MessageLengthConfig")


@pytest.mark.parametrize("key", ["message length", "class", "_private", "model_config", "model_dump"])
def test_config_key_must_be_an_accessible_field(key):
    with pytest.raises(ValueError, match="config_key"):
        input_rail("limit", config_key=key, config_schema=f"{__name__}:MessageLengthConfig")
