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


import pytest
import yaml
from pydantic import ValidationError

from nemoguardrails.rails.llm.config import (
    HooksServerConfig,
    Model,
    Rails,
    RailsConfig,
    RailsConfigData,
    TaskPrompt,
    ToolCallRails,
    ToolEntry,
    ToolResultRails,
)


def test_tool_rail_fields_use_canonical_names():
    config = RailsConfig.from_content(
        config={
            "models": [],
            "rails": {
                "tool_call": {"flows": ["tool call validation"]},
                "tool_result": {"flows": ["tool result validation"]},
            },
        }
    )
    rails = config.rails

    assert rails.tool_call.flows == ["tool call validation"]
    assert rails.tool_result.flows == ["tool result validation"]
    assert set(rails.model_dump()) >= {"tool_call", "tool_result"}
    assert "tool_output" not in rails.model_dump()
    assert "tool_input" not in rails.model_dump()


def test_deprecated_tool_rail_fields_migrate():
    with pytest.warns(DeprecationWarning) as warnings:
        config = RailsConfig.from_content(
            config={
                "models": [],
                "rails": {
                    "tool_output": {"flows": ["tool call validation"]},
                    "tool_input": {"flows": ["tool result validation"]},
                },
            }
        )
    rails = config.rails

    tool_warnings = {str(item.message) for item in warnings if str(item.message).startswith("rails.tool_")}
    assert tool_warnings == {
        "rails.tool_output is deprecated; use rails.tool_call instead.",
        "rails.tool_input is deprecated; use rails.tool_result instead.",
    }
    assert rails.tool_call.flows == ["tool call validation"]
    assert rails.tool_result.flows == ["tool result validation"]

    with pytest.warns(DeprecationWarning, match="Use 'tool_call' instead"):
        assert rails.tool_output is rails.tool_call
    with pytest.warns(DeprecationWarning, match="Use 'tool_result' instead"):
        assert rails.tool_input is rails.tool_result


@pytest.mark.parametrize(
    ("canonical_name", "deprecated_name"),
    [("tool_call", "tool_output"), ("tool_result", "tool_input")],
)
def test_tool_rail_fields_reject_canonical_and_deprecated_names(canonical_name, deprecated_name):
    with pytest.raises(
        ValidationError, match=f"Cannot configure both rails.{deprecated_name} and rails.{canonical_name}"
    ):
        RailsConfig.from_content(config={"models": [], "rails": {canonical_name: {}, deprecated_name: {}}})


def test_non_dict_rails_input_is_left_to_pydantic_validation():
    with pytest.raises(ValidationError):
        Rails.model_validate(None)


def test_assigning_deprecated_tool_rail_fields_sets_canonical_fields():
    rails = Rails()
    tool_call = ToolCallRails(flows=["tool call validation"])
    tool_result = ToolResultRails(flows=["tool result validation"])

    with pytest.warns(DeprecationWarning, match="rails.tool_output is deprecated"):
        rails.tool_output = tool_call
    with pytest.warns(DeprecationWarning, match="rails.tool_input is deprecated"):
        rails.tool_input = tool_result

    assert rails.tool_call is tool_call
    assert rails.tool_result is tool_result


def test_assigning_canonical_tool_rail_fields_updates_deprecated_aliases():
    rails = Rails()
    rails.tool_call = ToolCallRails(flows=["tool call validation"])
    rails.tool_result = ToolResultRails(flows=["tool result validation"])

    with pytest.warns(DeprecationWarning, match="Use 'tool_call' instead"):
        assert rails.tool_output is rails.tool_call
    with pytest.warns(DeprecationWarning, match="Use 'tool_result' instead"):
        assert rails.tool_input is rails.tool_result


def test_deprecated_tool_rail_fields_are_marked_in_schema():
    properties = Rails.model_json_schema()["properties"]

    assert properties["tool_output"]["deprecated"] is True
    assert properties["tool_input"]["deprecated"] is True


def _hooks_server_config(hooks_server: dict) -> RailsConfig:
    """A config with *hooks_server* as its hooks_server section, and no models."""
    return RailsConfig.from_content(config={"models": [], "hooks_server": hooks_server})


def test_hooks_server_section_takes_names_and_entries_with_arguments():
    """The hooks_server section's tool lists take bare names and names with argument lists, and load as written."""
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            hooks_server:
              allowed_tools:
                - Read
                - name: Bash
                  arguments: [command, description]
              blocked_tools:
                - WebFetch
                - name: Read
                  arguments: [pages]
              allow_unlisted_tools: false
        """
    )

    assert config.hooks_server.allowed_tools == ["Read", ToolEntry(name="Bash", arguments=["command", "description"])]
    assert config.hooks_server.blocked_tools == ["WebFetch", ToolEntry(name="Read", arguments=["pages"])]
    assert config.hooks_server.allow_unlisted_tools is False
    assert config.hooks_server.can_deny is True


def test_hooks_server_section_defaults_to_allowing_every_tool():
    """Without a hooks_server section, both lists are empty, unlisted tools are allowed, and nothing can be denied."""
    hooks_server = RailsConfig.from_content(config={"models": []}).hooks_server

    assert (hooks_server.allowed_tools, hooks_server.blocked_tools, hooks_server.allow_unlisted_tools) == ([], [], True)
    assert hooks_server.can_deny is False


@pytest.mark.parametrize(
    ("hooks", "can_deny"),
    [
        pytest.param({"blocked_tools": ["Bash"]}, True, id="blocked-by-name"),
        pytest.param({"blocked_tools": [{"name": "Bash", "arguments": ["sandbox"]}]}, True, id="blocked-argument"),
        pytest.param({"allow_unlisted_tools": False}, True, id="unlisted-denied"),
        pytest.param({"allowed_tools": [{"name": "search", "arguments": ["query"]}]}, True, id="allowed-entry"),
        pytest.param({"allowed_tools": ["Bash", "Read"]}, False, id="allowed-bare-names"),
        pytest.param({}, False, id="defaults"),
    ],
)
def test_hooks_server_policy_can_deny_only_when_a_setting_restricts_a_call(hooks, can_deny):
    """The policy can deny a call only by blocking, denying unlisted tools, or restricting a tool's arguments."""
    assert _hooks_server_config(hooks).hooks_server.can_deny is can_deny


def test_hooks_server_section_with_an_unknown_key_is_refused():
    """An unknown key in the hooks_server section fails validation rather than being ignored."""
    with pytest.raises(ValidationError, match=r"hooks_server\.alowed_tools"):
        _hooks_server_config({"alowed_tools": ["Bash"]})


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param({"name": "Bash", "arguments": ["command"], "values": ["ls"]}, id="unknown-key"),
        pytest.param({"name": "Bash"}, id="no-arguments"),
        pytest.param({"name": "Bash", "arguments": []}, id="empty-arguments"),
    ],
)
def test_hooks_server_tool_entry_that_is_not_a_name_with_arguments_is_refused(entry):
    """A hooks tool list entry with an unknown key, or without a non-empty argument list, fails validation."""
    with pytest.raises(ValidationError, match=r"hooks_server\.allowed_tools\.0\.ToolEntry"):
        _hooks_server_config({"allowed_tools": [entry]})


def test_hooks_server_tool_entry_naming_an_argument_twice_is_refused():
    """A hooks tool list entry that lists the same argument twice fails validation, naming the argument."""
    with pytest.raises(ValidationError, match=r"arguments names \['command'\] more than once"):
        _hooks_server_config({"blocked_tools": [{"name": "Bash", "arguments": ["command", "command"]}]})


@pytest.mark.parametrize("list_name", ["allowed_tools", "blocked_tools"])
@pytest.mark.parametrize(
    "entries",
    [
        pytest.param(["Bash", "Bash"], id="bare-twice"),
        pytest.param(["Bash", {"name": "Bash", "arguments": ["command"]}], id="bare-and-entry"),
    ],
)
def test_hooks_server_tool_named_twice_in_one_list_is_refused(list_name, entries):
    """A hooks list that names a tool twice, in either shape, fails validation naming the list and the tool."""
    with pytest.raises(ValidationError, match=f"hooks_server.{list_name} names tool 'Bash' more than once"):
        _hooks_server_config({list_name: entries})


@pytest.mark.parametrize(
    "allowed",
    [pytest.param("Bash", id="bare"), pytest.param({"name": "Bash", "arguments": ["command"]}, id="entry")],
)
def test_hooks_server_tool_allowed_and_blocked_by_name_is_refused(allowed):
    """A tool that hooks_server.blocked_tools blocks by name and allowed_tools also lists fails validation."""
    with pytest.raises(
        ValidationError,
        match="hooks_server.allowed_tools allows tool 'Bash', which hooks_server.blocked_tools blocks by name",
    ):
        _hooks_server_config({"allowed_tools": [allowed], "blocked_tools": ["Bash"]})


def test_hooks_server_argument_entry_in_blocked_tools_beside_an_allowed_name_loads():
    """Blocking one argument of a tool that hooks_server.allowed_tools allows by name is a valid config."""
    config = _hooks_server_config(
        {
            "allowed_tools": ["Bash"],
            "blocked_tools": [{"name": "Bash", "arguments": ["dangerouslyDisableSandbox"]}],
            "allow_unlisted_tools": False,
        }
    )

    assert config.hooks_server.blocked_tools == [ToolEntry(name="Bash", arguments=["dangerouslyDisableSandbox"])]


STRICT_HOOKS_SERVER = {"blocked_tools": ["WebFetch"], "allow_unlisted_tools": False}
SECTION_SET_TWICE = "The hooks_server section is set in more than one file of this config"


def _config_dir(path, content: dict):
    """A config directory at *path* holding *content* as its `config.yml`."""
    path.mkdir()
    (path / "config.yml").write_text(yaml.safe_dump(content))
    return path


@pytest.mark.parametrize("strict_first", [True, False], ids=["strict-first", "strict-last"])
def test_added_configs_keep_the_one_hooks_server_section_either_sets(strict_first):
    """Adding a config without a hooks_server section to one with it keeps that section, whichever comes first."""
    strict = _hooks_server_config(STRICT_HOOKS_SERVER)
    plain = RailsConfig.from_content(config={"models": []})

    merged = strict + plain if strict_first else plain + strict

    assert merged.hooks_server == strict.hooks_server


@pytest.mark.parametrize(
    "section",
    [{"allowed_tools": ["Read"]}, {"allowed_tools": ["Read"], "allow_unlisted_tools": True}],
    ids=["allow-unlisted-unset", "allow-unlisted-set"],
)
@pytest.mark.parametrize("section_first", [True, False], ids=["section-first", "section-last"])
def test_added_configs_keep_which_hooks_server_fields_the_section_sets(section, section_first):
    """Adding configs keeps which hooks_server fields were set, so a default never reads as an explicit choice."""
    with_section = _hooks_server_config(section)
    plain = RailsConfig.from_content(config={"models": []})

    merged = with_section + plain if section_first else plain + with_section

    assert merged.hooks_server.model_fields_set == set(section)


def test_added_configs_that_both_set_hooks_server_are_refused():
    """Adding two configs that both set a hooks_server section fails, rather than widening either's allowlist."""
    only_read = _hooks_server_config({"allowed_tools": ["Read"], "allow_unlisted_tools": False})
    only_bash = _hooks_server_config({"allowed_tools": ["Bash"], "allow_unlisted_tools": False})

    with pytest.raises(ValueError, match="Both configs set a hooks_server section"):
        only_read + only_bash


def test_hooks_server_section_set_in_two_files_of_a_directory_is_refused(tmp_path):
    """A config directory where two files set hooks_server fails to load, naming whichever file is found second."""
    _config_dir(tmp_path / "config", {"models": [], "hooks_server": STRICT_HOOKS_SERVER})
    (tmp_path / "config" / "extra.yml").write_text(yaml.safe_dump({"hooks_server": {"allowed_tools": ["Read"]}}))

    with pytest.raises(ValueError, match=SECTION_SET_TWICE) as error:
        RailsConfig.from_path(str(tmp_path / "config"))

    assert any(
        f"found again in {tmp_path / 'config' / name}" in str(error.value) for name in ("config.yml", "extra.yml")
    )


def test_hooks_server_section_set_in_a_config_and_its_import_is_refused(tmp_path):
    """A config that sets hooks_server and imports a config that sets it too fails to load, naming the import."""
    shared = _config_dir(tmp_path / "shared", {"hooks_server": STRICT_HOOKS_SERVER})
    local = _config_dir(
        tmp_path / "local",
        {"models": [], "import_paths": [str(shared)], "hooks_server": {"allowed_tools": ["Read"]}},
    )

    with pytest.raises(ValueError, match=SECTION_SET_TWICE) as error:
        RailsConfig.from_path(str(local))

    assert f"found again in {shared}" in str(error.value)


def test_hooks_server_section_set_in_both_contents_is_refused():
    """from_content() with a hooks_server section in both the config dict and the YAML content fails to load."""
    with pytest.raises(ValueError, match=SECTION_SET_TWICE):
        RailsConfig.from_content(
            config={"models": [], "hooks_server": STRICT_HOOKS_SERVER},
            yaml_content=yaml.safe_dump({"hooks_server": {"allowed_tools": ["Read"]}}),
        )


def test_hooks_server_section_in_one_file_of_a_directory_loads_as_written(tmp_path):
    """A hooks_server section in one file of a config directory loads as written beside the other files."""
    config_dir = _config_dir(tmp_path / "config", {"models": []})
    (config_dir / "policy.yml").write_text(yaml.safe_dump({"hooks_server": STRICT_HOOKS_SERVER}))

    assert RailsConfig.from_path(str(config_dir)).hooks_server == HooksServerConfig(**STRICT_HOOKS_SERVER)


def test_hooks_server_section_only_in_an_imported_config_loads_as_written(tmp_path):
    """A hooks_server section set only in a config that another imports loads as written."""
    shared = _config_dir(tmp_path / "shared", {"hooks_server": STRICT_HOOKS_SERVER})
    local = _config_dir(tmp_path / "local", {"models": [], "import_paths": [str(shared)]})

    assert RailsConfig.from_path(str(local)).hooks_server == HooksServerConfig(**STRICT_HOOKS_SERVER)


@pytest.mark.parametrize(
    "config_path",
    [
        pytest.param("config,comma", id="comma"),
        pytest.param(" config", id="leading-space"),
        pytest.param("config ", id="trailing-space"),
        pytest.param("\tconfig", id="leading-tab"),
        pytest.param("config\n", id="trailing-newline"),
    ],
)
def test_from_path_rejects_ambiguous_path_characters(config_path):
    with pytest.raises(
        ValueError,
        match="Paths cannot contain commas or begin or end with whitespace",
    ):
        RailsConfig.from_path(config_path)


def test_from_path_allows_internal_spaces(tmp_path):
    config_path = tmp_path / "config with spaces"
    config_path.mkdir()
    (config_path / "config.yml").write_text("models: []\n", encoding="utf-8")

    config = RailsConfig.from_path(str(config_path))

    assert config.config_path == str(config_path)


def test_task_prompt_valid_content():
    prompt = TaskPrompt(task="example_task", content="This is a valid prompt.")
    assert prompt.task == "example_task"
    assert prompt.content == "This is a valid prompt."
    assert prompt.messages is None


def test_clavata_config_field_preserves_legacy_exports():
    import nemoguardrails.rails.llm.config as config_module
    from nemoguardrails.library.clavata import rail_config as clavata_config
    from nemoguardrails.rails.llm.config import ClavataRailConfig, ClavataRailOptions

    assert ClavataRailConfig is clavata_config.ClavataRailConfig
    assert ClavataRailOptions is clavata_config.ClavataRailOptions
    assert "ClavataRailConfig" not in config_module.__dict__
    assert "ClavataRailConfig" in config_module.__all__
    assert "ClavataRailConfig" in dir(config_module)


def test_clavata_config_field_preserves_defaults_and_schema():
    from nemoguardrails.rails.llm.config import ClavataRailConfig

    field = RailsConfigData.model_fields["clavata"]

    assert field.default_factory is ClavataRailConfig
    assert field.description == "Configuration for Clavata."
    assert isinstance(RailsConfigData().clavata, ClavataRailConfig)
    assert RailsConfigData.__module__ == "nemoguardrails.rails.llm.config"
    assert "clavata" in RailsConfigData.model_json_schema()["properties"]


def test_clavata_config_field_yaml_preserves_default_and_null():
    from nemoguardrails.rails.llm.config import ClavataRailConfig

    default_config = RailsConfig.from_content(
        yaml_content="""
            models: []
        """,
    )
    null_config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                clavata: null
        """,
    )

    assert isinstance(default_config.rails.config.clavata, ClavataRailConfig)
    assert null_config.rails.config.clavata is None


def test_clavata_config_field_yaml_parses_configured_value():
    config = RailsConfig.from_content(
        yaml_content="""
            models: []
            rails:
              config:
                clavata:
                  policies:
                    AnimalSounds: 00000000-0000-0000-0000-000000000000
                  input:
                    policy: AnimalSounds
                    labels:
                      - DogBarking
        """,
    )

    assert config.rails.config.clavata.policies["AnimalSounds"] == "00000000-0000-0000-0000-000000000000"
    assert config.rails.config.clavata.input.policy == "AnimalSounds"
    assert config.rails.config.clavata.input.labels == ["DogBarking"]


def test_builtin_rails_config_fields_canonical_set_and_legacy_exports():
    import nemoguardrails.rails.llm.config as config_module
    from nemoguardrails.manifests import all_rail_manifests
    from nemoguardrails.manifests.config_schema import RailConfigSpec
    from nemoguardrails.rails.llm.rails_config_fields import (
        all_config_fields,
        config_key_to_rail_name,
    )

    expected_exports = {
        "ai_defense": ("AIDefenseRailConfig",),
        "autoalign": ("AutoAlignOptions", "AutoAlignRailConfig"),
        "cel": ("CelConfig", "CelOptions"),
        "clavata": ("ClavataRailConfig", "ClavataRailOptions"),
        "content_safety": ("ContentSafetyConfig", "MultilingualConfig", "ReasoningConfig"),
        "context_bloat_detection": ("ContextBloatDetectionConfig",),
        "crowdstrike_aidr": ("CrowdStrikeAIDRRailConfig",),
        "embedding_topic_detector": ("EmbeddingTopicDetector",),
        "factchecking": ("FactCheckingRailConfig",),
        "f5": ("F5GuardrailsRailConfig",),
        "fiddler": ("FiddlerGuardrails",),
        "gliner": ("GLiNERDetection", "GLiNERDetectionOptions"),
        "guardrails_ai": ("GuardrailsAIRailConfig", "GuardrailsAIValidatorConfig"),
        "hf_classifier": (
            "HFClassifierConfig",
            "LocalHFClassifierConfig",
            "RemoteHFClassifierConfig",
        ),
        "decision_model": (
            "DecisionModelConfig",
            "DecisionRule",
            "ProbabilityBlockCondition",
            "NoulQuestionConfig",
            "ChoiceQuestionConfig",
            "ChoiceBlockCondition",
        ),
        "hiddenlayer": ("HiddenLayerRailConfig",),
        "atr": ("ATRDetection",),
        "injection_detection": ("InjectionDetection",),
        "jailbreak_detection": ("JailbreakDetectionConfig",),
        "language_detector": ("LanguageDetectorConfig",),
        "pangea": ("PangeaRailConfig", "PangeaRailOptions"),
        "patronusai": (
            "PatronusEvaluationSuccessStrategy",
            "PatronusEvaluateApiParams",
            "PatronusEvaluateConfig",
            "PatronusRailConfig",
        ),
        "polygraf": ("PolygrafDetection", "PolygrafDetectionOptions"),
        "privateai": ("PrivateAIDetection", "PrivateAIDetectionOptions"),
        "regex": ("RegexDetection", "RegexDetectionOptions"),
        "sensitive_data_detection": (
            "SensitiveDataDetection",
            "SensitiveDataDetectionOptions",
        ),
        "trend_micro": ("TrendMicroRailConfig",),
    }
    expected_rail_names = set(expected_exports) | {
        "activefence",
        "cleanlab",
        "factchecking.align_score",
        "gcp_moderate_text",
        "hallucination",
        "llama_guard",
        "policyai",
        "prompt_security",
        "self_check.facts",
        "self_check.input_check",
        "self_check.output_check",
        "tool_safety_check",
        "topic_safety",
        "zscaler_aiguard",
    }
    expected_config_keys = {
        "ai_defense",
        "atr",
        "autoalign",
        "cel",
        "clavata",
        "content_safety",
        "context_bloat_detection",
        "crowdstrike_aidr",
        "embedding_topic_detector",
        "fact_checking",
        "f5",
        "fiddler",
        "gliner",
        "guardrails_ai",
        "hf_classifier",
        "decision_model",
        "hiddenlayer",
        "injection_detection",
        "jailbreak_detection",
        "language_detector",
        "pangea",
        "patronus",
        "polygraf",
        "privateai",
        "regex_detection",
        "sensitive_data_detection",
        "trend_micro",
    }

    manifests = all_rail_manifests()
    config_fields = all_config_fields()
    config_specs = {field.config_key: field.config for field in config_fields.values()}

    assert set(manifests) == expected_rail_names
    assert set(config_specs) == expected_config_keys
    assert set(RailsConfigData.model_fields) == expected_config_keys
    assert config_key_to_rail_name() == {
        "fact_checking": "factchecking",
        "patronus": "patronusai",
        "regex_detection": "regex",
    }

    for rail_name, export_names in expected_exports.items():
        field = config_fields[rail_name]
        assert isinstance(field.config, RailConfigSpec)
        assert set(field.config.exports) == set(export_names)
        for export_name in export_names:
            assert getattr(config_module, export_name) is field.config.exports[export_name]

    assert "topic_safety" not in config_fields


def test_rail_config_specs_are_not_hashable():
    from nemoguardrails.manifests.config_schema import RailConfigSpec, rail_field

    assert RailConfigSpec.__hash__ is None

    with pytest.raises(TypeError, match="unhashable"):
        hash(RailConfigSpec(annotation=str, field_info=rail_field(default=None)))


def test_legacy_config_spec_key_is_accepted():
    from nemoguardrails.manifests.config_schema import RailConfigSpec, rail_field

    spec = RailConfigSpec(key="legacy", annotation=str, field_info=rail_field(default=None))

    assert spec.key == "legacy"


def test_discover_rails_config_fields_fails_on_reentrant_discovery():
    import nemoguardrails.rails.llm.rails_config_fields as rails_config_fields

    rails_config_fields._reset_rails_config_fields_cache()
    rails_config_fields._discovering = True

    try:
        with pytest.raises(RuntimeError, match="re-entered"):
            rails_config_fields.discover_rails_config_fields()
    finally:
        rails_config_fields._reset_rails_config_fields_cache()


def test_builtin_rail_config_modules_use_supported_imports():
    import ast
    from pathlib import Path

    allowed_imports = {
        "__future__",
        "enum",
        "logging",
        "os",
        "pydantic",
        "re",
        "typing",
        "warnings",
        "nemoguardrails.manifests.config_schema",
    }
    library_path = Path("nemoguardrails/library")
    disallowed_imports = []

    for path in sorted(library_path.rglob("rail_config.py")):
        module = ast.parse(path.read_text(encoding="utf-8"))
        for node in module.body:
            if isinstance(node, ast.Import):
                disallowed_imports.extend(
                    f"{path}: import {alias.name}" for alias in node.names if alias.name not in allowed_imports
                )
            elif isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                if module_name not in allowed_imports:
                    disallowed_imports.append(f"{path}: from {module_name} import ...")

    assert disallowed_imports == []


def test_builtin_rail_config_models_use_supported_base_model():
    import importlib

    from pydantic import BaseModel

    from nemoguardrails.manifests.config_schema import RailConfigBaseModel
    from nemoguardrails.rails.llm.rails_config_fields import all_config_fields

    unsupported_models = []
    for origin in sorted({field.origin for field in all_config_fields().values()}):
        module = importlib.import_module(origin)
        for name, value in vars(module).items():
            if not isinstance(value, type):
                continue
            if value.__module__ != origin:
                continue
            if not issubclass(value, BaseModel) or value is RailConfigBaseModel:
                continue
            if not issubclass(value, RailConfigBaseModel):
                unsupported_models.append(f"{origin}.{name}")
                continue
    assert unsupported_models == []

    from nemoguardrails.library.gliner.rail_config import GLiNERDetection, GLiNERDetectionOptions

    assert RailConfigBaseModel.model_config.get("extra") == "ignore"
    assert GLiNERDetection.model_config.get("extra") == "forbid"
    assert GLiNERDetectionOptions.model_config.get("extra") == "forbid"


def test_rail_config_schema_exposes_supported_surface():
    import nemoguardrails.manifests.config_schema as rail_config_schema

    assert "BaseModel" not in rail_config_schema.__all__
    assert not hasattr(rail_config_schema, "BaseModel")
    assert rail_config_schema.RailConfigBaseModel.model_config.get("extra") == "ignore"


def test_rail_config_modules_are_referenced_by_manifests():
    from pathlib import Path

    from nemoguardrails.manifests import all_rail_manifests, import_ref_target

    library_path = Path("nemoguardrails/library")
    config_files = sorted(library_path.rglob("config.py"))
    rail_config_modules = {
        ".".join(("nemoguardrails", "library", *path.relative_to(library_path).with_suffix("").parts))
        for path in sorted(library_path.rglob("rail_config.py"))
    }
    manifest_config_modules = [
        import_ref_target(manifest.config_schema.spec).partition(":")[0]
        for manifest in all_rail_manifests().values()
        if manifest.config_schema is not None
    ]

    assert config_files == []
    assert rail_config_modules == set(manifest_config_modules)
    assert len(manifest_config_modules) == len(set(manifest_config_modules))


def test_builtin_rail_exports_do_not_shadow_core_config_names():
    import ast
    from pathlib import Path

    import nemoguardrails.rails.llm.config as config_module
    from nemoguardrails.rails.llm.rails_config_fields import config_exported_names

    def collect_targets(target):
        if isinstance(target, ast.Name):
            return {target.id}
        if isinstance(target, (ast.Tuple, ast.List)):
            return {name for element in target.elts for name in collect_targets(element)}
        return set()

    config_source = Path(config_module.__file__).read_text(encoding="utf-8")
    module = ast.parse(config_source)
    core_names = set()

    for node in module.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            core_names.add(node.name)
        elif isinstance(node, ast.Import):
            core_names.update(alias.asname or alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            core_names.update(alias.asname or alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                core_names.update(collect_targets(target))
        elif isinstance(node, ast.AnnAssign):
            core_names.update(collect_targets(node.target))
        elif isinstance(node, ast.For):
            core_names.update(collect_targets(node.target))

    assert config_module.Model is Model
    assert config_module.Model.__module__ == "nemoguardrails.rails.llm.config"
    assert set(config_exported_names()).isdisjoint(core_names)


def test_rail_config_export_shadowing_validation_reports_origin():
    from nemoguardrails.rails.llm.rails_config_fields import validate_no_config_export_shadowing

    with pytest.raises(ValueError, match="ClavataRailConfig.*clavata.*rail_config"):
        validate_no_config_export_shadowing({"ClavataRailConfig"})

    validate_no_config_export_shadowing({"MissingRailExport"})


def test_task_prompt_valid_messages():
    prompt = TaskPrompt(task="example_task", messages=["Hello", "How can I help you?"])
    assert prompt.task == "example_task"
    assert prompt.messages == ["Hello", "How can I help you?"]
    assert prompt.content is None


def test_task_prompt_missing_content_and_messages():
    with pytest.raises(ValidationError) as excinfo:
        TaskPrompt(task="example_task")
    assert "One of `content` or `messages` must be provided." in str(excinfo.value)


def test_task_prompt_both_content_and_messages():
    with pytest.raises(ValidationError) as excinfo:
        TaskPrompt(
            task="example_task",
            content="This is a prompt.",
            messages=["Hello", "How can I help you?"],
        )
    assert "Only one of `content` or `messages` must be provided." in str(excinfo.value)


def test_task_prompt_models_validation():
    prompt = TaskPrompt(
        task="example_task",
        content="Test prompt",
        models=["openai", "openai/gpt-3.5-turbo"],
    )
    assert prompt.models == ["openai", "openai/gpt-3.5-turbo"]

    prompt = TaskPrompt(task="example_task", content="Test prompt", models=[])
    assert prompt.models == []

    prompt = TaskPrompt(task="example_task", content="Test prompt", models=None)
    assert prompt.models is None


def test_task_prompt_max_length_validation():
    prompt = TaskPrompt(task="example_task", content="Test prompt")
    assert prompt.max_length == 16000

    prompt = TaskPrompt(task="example_task", content="Test prompt", max_length=1000)
    assert prompt.max_length == 1000

    with pytest.raises(ValidationError) as excinfo:
        TaskPrompt(task="example_task", content="Test prompt", max_length=0)
    assert "Input should be greater than or equal to 1" in str(excinfo.value)

    with pytest.raises(ValidationError) as excinfo:
        TaskPrompt(task="example_task", content="Test prompt", max_length=-1)
    assert "Input should be greater than or equal to 1" in str(excinfo.value)


def test_task_prompt_mode_validation():
    prompt = TaskPrompt(task="example_task", content="Test prompt")
    # default mode is "standard"
    assert prompt.mode == "standard"

    prompt = TaskPrompt(task="example_task", content="Test prompt", mode="chat")
    assert prompt.mode == "chat"

    prompt = TaskPrompt(task="example_task", content="Test prompt", mode=None)
    assert prompt.mode is None


def test_task_prompt_stop_tokens_validation():
    prompt = TaskPrompt(task="example_task", content="Test prompt", stop=["\n", "Human:", "Assistant:"])
    assert prompt.stop == ["\n", "Human:", "Assistant:"]

    prompt = TaskPrompt(task="example_task", content="Test prompt", stop=[])
    assert prompt.stop == []

    prompt = TaskPrompt(task="example_task", content="Test prompt", stop=None)
    assert prompt.stop is None

    with pytest.raises(ValidationError) as excinfo:
        TaskPrompt(task="example_task", content="Test prompt", stop=[1, 2, 3])
    assert "Input should be a valid string" in str(excinfo.value)


def test_task_prompt_max_tokens_validation():
    prompt = TaskPrompt(task="example_task", content="Test prompt")
    assert prompt.max_tokens is None

    prompt = TaskPrompt(task="example_task", content="Test prompt", max_tokens=1000)
    assert prompt.max_tokens == 1000

    with pytest.raises(ValidationError) as excinfo:
        TaskPrompt(task="example_task", content="Test prompt", max_tokens=0)
    assert "Input should be greater than or equal to 1" in str(excinfo.value)

    with pytest.raises(ValidationError) as excinfo:
        TaskPrompt(task="example_task", content="Test prompt", max_tokens=-1)
    assert "Input should be greater than or equal to 1" in str(excinfo.value)


def test_rails_config_addition():
    """Tests that adding two RailsConfig objects merges both into a single RailsConfig."""
    config1 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        config_path="test_config.yml",
    )
    config2 = RailsConfig(
        models=[Model(type="secondary", engine="anthropic", model="claude-3")],
        config_path="test_config2.yml",
    )

    result = config1 + config2

    assert isinstance(result, RailsConfig)
    assert len(result.models) == 2
    assert result.config_path == "test_config.yml,test_config2.yml"


def test_rails_config_model_conflicts():
    """Tests that adding two RailsConfig objects with conflicting models raises an error."""
    config1 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        config_path="config1.yml",
    )

    # Different engine for same model type
    config2 = RailsConfig(
        models=[Model(type="main", engine="nim", model="gpt-3.5-turbo")],
        config_path="config2.yml",
    )
    with pytest.raises(
        ValueError,
        match="Both config files should have the same engine for the same model type",
    ):
        config1 + config2

    # Different model for same model type
    config3 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-4")],
        config_path="config3.yml",
    )
    with pytest.raises(
        ValueError,
        match="Both config files should have the same model for the same model type",
    ):
        config1 + config3


def test_rails_config_actions_server_url_conflicts():
    """Tests that adding two RailsConfig objects with different values for `actions_server_url` raises an error."""
    config1 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        actions_server_url="http://localhost:8000",
    )

    config2 = RailsConfig(
        models=[Model(type="secondary", engine="anthropic", model="claude-3")],
        actions_server_url="http://localhost:9000",
    )

    with pytest.raises(ValueError, match="Both config files should have the same actions_server_url"):
        config1 + config2


def test_rails_config_simple_field_overwriting():
    """Tests that fields from the second config overwrite fields from the first config."""
    config1 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        lowest_temperature=0.1,
        colang_version="1.0",
    )

    config2 = RailsConfig(
        models=[Model(type="secondary", engine="anthropic", model="claude-3")],
        lowest_temperature=0.5,
        colang_version="2.x",
    )

    result = config1 + config2

    assert result.lowest_temperature == 0.5
    assert result.colang_version == "2.x"


def test_rails_config_nested_dictionary_merging():
    """Tests nested dictionaries are merged correctly."""
    config1 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        rails={
            "input": {"flows": ["flow1"], "parallel": False},
            "output": {"flows": ["flow2"]},
        },
        knowledge_base={
            "folder": "kb1",
            "embedding_search_provider": {"name": "provider1"},
        },
        custom_data={"setting1": "value1", "nested": {"key1": "val1"}},
    )

    config2 = RailsConfig(
        models=[Model(type="secondary", engine="anthropic", model="claude-3")],
        rails={
            "input": {"flows": ["flow3"], "parallel": True},
            "retrieval": {"flows": ["flow4"]},
        },
        knowledge_base={
            "folder": "kb2",
            "embedding_search_provider": {"name": "provider2"},
        },
        custom_data={"setting2": "value2", "nested": {"key2": "val2"}},
    )

    result = config1 + config2

    assert result.rails.input.flows == ["flow3", "flow1"]
    assert result.rails.input.parallel is True
    assert result.rails.output.flows == ["flow2"]
    assert result.rails.retrieval.flows == ["flow4"]

    assert result.knowledge_base.folder == "kb2"
    assert result.knowledge_base.embedding_search_provider.name == "provider2"

    assert result.custom_data["setting1"] == "value1"
    assert result.custom_data["setting2"] == "value2"
    assert result.custom_data["nested"]["key1"] == "val1"
    assert result.custom_data["nested"]["key2"] == "val2"


def test_rails_config_none_prompts():
    """Test that configs with None prompts can be added without errors."""
    config1 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        prompts=None,
        rails={"input": {"flows": ["self_check_input"]}},
    )
    config2 = RailsConfig(
        models=[Model(type="secondary", engine="anthropic", model="claude-3")],
        prompts=[],
    )

    result = config1 + config2
    assert result is not None
    assert result.prompts is not None


def test_rails_config_none_config_path():
    """Test that configs with None config_path can be added."""
    config1 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        config_path=None,
    )
    config2 = RailsConfig(
        models=[Model(type="secondary", engine="anthropic", model="claude-3")],
        config_path="config2.yml",
    )

    result = config1 + config2
    # should not have leading comma after fix
    assert result.config_path == "config2.yml"

    config3 = RailsConfig(
        models=[Model(type="main", engine="openai", model="gpt-3.5-turbo")],
        config_path=None,
    )
    config4 = RailsConfig(
        models=[Model(type="secondary", engine="anthropic", model="claude-3")],
        config_path=None,
    )

    result2 = config3 + config4
    assert result2.config_path == ""
