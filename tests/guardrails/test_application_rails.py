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

"""Exercise application rail discovery, registration, and execution through the public facade."""

import asyncio
import pickle
from textwrap import dedent

import pytest
import yaml

from nemoguardrails import Guardrails, RailsConfig, input_rail, output_rail, tool_call_rail, tool_result_rail
from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.exceptions import InvalidRailsConfigurationError
from nemoguardrails.guardrails import compiled_rail
from nemoguardrails.guardrails.compiled_rail import RailCompilationError, RailPlan
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.manifests import ActionRef, Binding, RailActions, RailManifest, RailSpec, RailSurface
from nemoguardrails.rails.llm.options import RailStatus, RailType, ToolViolationType
from nemoguardrails.testing.fake_model import FakeLLMModel
from nemoguardrails.types import LLMResponse, ToolCall, ToolCallFunction
from tests.guardrails.tool_helpers import make_tool_conversation, tool_call_turn, wire_tool_call


def manifest(
    root,
    surface="case lookup",
    action_name="check_case_reference",
    direction="input",
    *,
    target=None,
    bindings=None,
    import_target=None,
):
    folder = root / "rails" / surface.replace(" ", "_")
    folder.mkdir(parents=True)
    if bindings is None:
        bindings = {"text": "user_message" if direction == "input" else "bot_message"}
    (folder / "rail.py").write_text(
        dedent(f"""
        from nemoguardrails.manifests import Binding, RailActions, RailManifest, RailSpec, RailSurface, ActionRef
        ref = ActionRef(name={action_name!r}, target={import_target!r})
        RAIL = RailManifest(name={folder.name!r}, spec=RailSpec(
            actions=RailActions(refs=(ref,)),
            surfaces=(RailSurface(name={surface!r}, direction={direction!r}, action=ref, transform_target={target!r},
                                  bindings=tuple(Binding.context(param, key) for param, key in {bindings!r}.items())),),
        ))
    """)
    )


def write_config(root, *, inputs=("case lookup",), outputs=(), extra=None):
    (root / "config.yml").write_text(
        yaml.safe_dump(
            {
                "models": [],
                "rails": {"input": {"flows": list(inputs)}, "output": {"flows": list(outputs)}},
                **(extra or {}),
            }
        )
    )


def message(text):
    return [{"role": "user", "content": text}]


HOOK = """
from nemoguardrails.actions.rail_outcome import RailOutcome

def check_case_reference(text, case_directory):
    if text in case_directory:
        return RailOutcome.allow()
    return RailOutcome.block(metadata={"refusal_message": "Unknown case."})

def init(app):
    app.register_action(check_case_reference)
    app.register_action_param("case_directory", {"CASE-17"})
"""


@pytest.mark.asyncio
async def test_hook_and_execution_log(tmp_path):
    manifest(tmp_path)
    write_config(tmp_path)
    (tmp_path / "config.py").write_text(HOOK)
    llm = FakeLLMModel(responses=[])
    config = RailsConfig.from_path(str(tmp_path))
    async with Guardrails(config, llm=llm, require_iorails=True) as app:
        assert isinstance(app.rails_engine, IORails)
        assert (await app.check_async(message("CASE-17"))).status.value == "passed"
        denied = await app.check_async(message("CASE-99"))
        assert (denied.status.value, denied.rail, denied.content) == ("blocked", "case lookup", "Unknown case.")
        response = await app.generate_async(messages=message("CASE-99"), options={"log": {"activated_rails": True}})
        (rail,) = response.log.activated_rails
        (executed,) = rail.executed_actions
        assert (rail.name, rail.stop, executed.action_name, executed.llm_calls) == (
            "case lookup",
            True,
            "check_case_reference",
            [],
        )
        assert llm.inference_count == 0


@pytest.mark.asyncio
async def test_embedded_registration_retry_and_isolation(tmp_path):
    manifest(tmp_path)
    write_config(tmp_path)
    config = RailsConfig.from_path(str(tmp_path))
    app, other = (Guardrails(config, require_iorails=True) for _ in range(2))

    @action(name="check_case_reference")
    async def check(text, allowed):
        return RailOutcome.allow() if text in allowed else RailOutcome.block()

    try:
        with pytest.raises(RailCompilationError, match="case lookup.*check_case_reference"):
            await app.startup()
        assert app.register_action(check) is app
        with pytest.raises(RailCompilationError, match="check_case_reference.*allowed"):
            await app.startup()
        app.register_action_param("allowed", {"A"})
        other.register_action(check).register_action_param("allowed", {"B"})
        assert (await app.check_async(message("A"))).status.value == "passed"
        assert (await other.check_async(message("A"))).status.value == "blocked"
        with pytest.raises(RailCompilationError, match="text"):
            app.register_action(lambda: False, "check_case_reference")
        assert (await app.check_async(message("A"))).status.value == "passed"
        app.register_action_param("allowed", {"B"})
        assert (await app.check_async(message("A"))).status.value == "blocked"
    finally:
        await app.shutdown()
        await other.shutdown()


@pytest.mark.asyncio
async def test_inflight_override_and_multiple_rails(tmp_path):
    manifest(tmp_path, "wait", "pause")
    manifest(tmp_path)
    write_config(tmp_path, inputs=("wait", "case lookup"))
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def pause(text):
        entered.set()
        await resume.wait()
        return RailOutcome.allow()

    app.register_action(pause).register_action(lambda text: RailOutcome.allow(), "check_case_reference")
    async with app:
        pending = asyncio.create_task(app.check_async(message("A")))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            app.register_action(lambda text: RailOutcome.block(), "check_case_reference")
        finally:
            resume.set()
        assert (await pending).status.value == "passed"
        assert (await app.check_async(message("A"))).status.value == "blocked"


@pytest.mark.asyncio
async def test_queued_request_keeps_the_action_registered_at_admission(tmp_path, monkeypatch):
    monkeypatch.setattr("nemoguardrails.guardrails.iorails.NONSTREAM_MAX_CONCURRENCY", 1)
    manifest(tmp_path)
    write_config(tmp_path)
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def check(text):
        entered.set()
        await resume.wait()
        return RailOutcome.allow()

    app.register_action(check, "check_case_reference")
    async with app:
        first = asyncio.create_task(app.check_async(message("first")))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            queued = asyncio.create_task(app.check_async(message("second")))
            await asyncio.sleep(0)
            assert app.rails_engine._generate_async_queue.num_pending() == 1
            app.register_action(lambda text: RailOutcome.block(), "check_case_reference")
        finally:
            resume.set()
        assert (await first).status == RailStatus.PASSED
        assert (await queued).status == RailStatus.PASSED
        assert (await app.check_async(message("third"))).status == RailStatus.BLOCKED


@pytest.mark.asyncio
async def test_registration_rebinds_only_rails_that_use_the_action_or_parameter(tmp_path, monkeypatch):
    manifest(tmp_path, "first policy", "first")
    manifest(tmp_path, "second policy", "second")
    write_config(tmp_path, inputs=("first policy", "second policy"))
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)

    bound = []
    bind = RailPlan.bind

    def record_binding(plan, *args, **kwargs):
        bound.append(plan.flow)
        return bind(plan, *args, **kwargs)

    monkeypatch.setattr(RailPlan, "bind", record_binding)
    app.register_action(lambda text: RailOutcome.allow(), "first")
    app.register_action(lambda text: RailOutcome.allow(), "second")
    async with app:
        assert bound == ["first policy", "second policy"]
        bound.clear()
        app.register_action_param("blocked_text", "A")
        app.register_action(lambda: RailOutcome.block(), "unused")
        assert bound == []

        def replacement(text, blocked_text):
            return RailOutcome.block() if text == blocked_text else RailOutcome.allow()

        app.register_action(replacement, "second")
        assert bound == ["second policy"]
        assert (await app.check_async(message("A"))).status == RailStatus.BLOCKED
        bound.clear()
        app.register_action_param("blocked_text", "B")
        assert bound == ["second policy"]
        assert (await app.check_async(message("A"))).status == RailStatus.PASSED


def test_a_rail_selected_for_two_tools_is_prepared_once(tmp_path, monkeypatch):
    manifest(tmp_path, "tool policy", "inspect_call", "tool_call", bindings={"call": "tool_call"})
    routes = {"get_weather": ["tool policy"], "get_forecast": ["tool policy"]}
    write_config(tmp_path, extra={"rails": {"tool_call": {"per_tool": routes}}})
    prepared = []
    resolve_surface = compiled_rail._resolve_surface

    def record_surface(flow, direction, catalog):
        prepared.append((flow, direction.value))
        return resolve_surface(flow, direction, catalog)

    monkeypatch.setattr(compiled_rail, "_resolve_surface", record_surface)
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    assert prepared == [("tool policy", "tool_call")]
    app.register_action(lambda call: RailOutcome.allow(), "inspect_call")
    for tool in routes:
        result = app.check(tool_call_turn(wire_tool_call(tool)), rail_types=[RailType.TOOL_CALL])
        assert result.status == RailStatus.PASSED
    assert prepared == [("tool policy", "tool_call")]


@pytest.mark.asyncio
async def test_per_tool_hook_checks_calls_and_linked_results(tmp_path):
    manifest(
        tmp_path, "allowed city", "check_city", "tool_call", bindings={"call": "tool_call", "tool": "tool_definition"}
    )
    manifest(
        tmp_path,
        "public forecast",
        "check_forecast",
        "tool_result",
        bindings={"call": "tool_call", "result": "tool_result"},
    )
    write_config(
        tmp_path,
        extra={
            "rails": {
                "tool_call": {"per_tool": {"get_weather": ["allowed city"]}},
                "tool_result": {"per_tool": {"get_weather": ["public forecast"]}},
            }
        },
    )
    (tmp_path / "config.py").write_text(
        dedent("""
        from nemoguardrails.actions.rail_outcome import RailOutcome

        def check_city(call, tool, city):
            if tool and tool.key == call.function.name and call.function.arguments.get("city") == city:
                return RailOutcome.allow()
            return RailOutcome.block()

        async def check_forecast(call, result):
            if result.call_id == call.id and result.content == "18C":
                return RailOutcome.allow()
            return RailOutcome.block()

        def init(app):
            app.register_action(check_city)
            app.register_action(check_forecast)
            app.register_action_param("city", "Paris")
    """)
    )
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    history = make_tool_conversation(result_name=None)
    denied_result = [*history[:-1], {**history[-1], "content": "private"}]
    model = FakeLLMModel(responses=[])
    async with Guardrails(RailsConfig.from_path(str(tmp_path)), llm=model, require_iorails=True) as app:

        async def check_call(messages):
            return await app.check_async(messages, rail_types=[RailType.TOOL_CALL], tools=tools)

        assert (await check_call(history[:-1])).status == RailStatus.PASSED
        assert (await check_call(tool_call_turn(wire_tool_call("other_tool")))).status == RailStatus.PASSED
        assert (await app.check_async(history, rail_types=[RailType.TOOL_RESULT])).status == RailStatus.PASSED
        app.register_action_param("city", "London")
        call = await check_call(history[:-1])
        result = await app.check_async(denied_result, rail_types=[RailType.TOOL_RESULT])
        for checked, direction, rail, index in (
            (call, "tool_call", "allowed city", 0),
            (result, "tool_result", "public forecast", 2),
        ):
            assert (checked.status, checked.rail) == (RailStatus.BLOCKED, rail)
            (violation,) = checked.tool_violations
            assert (
                violation.kind,
                violation.violation_type,
                violation.tool_name,
                violation.tool_call_id,
                violation.index,
            ) == (
                direction,
                ToolViolationType.PER_TOOL_RAIL,
                "get_weather",
                "call_1",
                index,
            )
        response = await app.generate_async(messages=denied_result, options={"log": {"activated_rails": True}})
        (activated,) = response.log.activated_rails
        assert (activated.name, activated.type, activated.executed_actions[0].action_name) == (
            "public forecast",
            "tool_result",
            "check_forecast",
        )
        assert model.inference_count == 0


@pytest.mark.asyncio
async def test_inflight_generation_preserves_tool_call_and_registered_action(tmp_path):
    manifest(tmp_path, "wait", "pause")
    manifest(tmp_path, "city policy", "check_city", "tool_call", bindings={"call": "tool_call"})
    write_config(
        tmp_path,
        extra={"rails": {"input": {"flows": ["wait"]}, "tool_call": {"per_tool": {"get_weather": ["city policy"]}}}},
    )
    call = ToolCall(id="call_1", function=ToolCallFunction(name="get_weather", arguments={"city": "Paris"}))
    answer = LLMResponse(content="", tool_calls=[call], finish_reason="tool_calls")
    model = FakeLLMModel(llm_responses=[answer, answer])
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), llm=model, require_iorails=True)
    entered, resume = asyncio.Event(), asyncio.Event()

    async def pause(text):
        entered.set()
        await resume.wait()
        return RailOutcome.allow()

    def check_city(call):
        call.function.arguments["city"] = "London"
        return RailOutcome.allow()

    app.register_action(pause).register_action(check_city)
    async with app:
        pending = asyncio.create_task(
            app.generate_async(messages=message("Weather?"), options={"log": {"activated_rails": True}})
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            app.register_action(lambda call: RailOutcome.block(), "check_city")
        finally:
            resume.set()
        first = await pending
        assert first.tool_calls[0]["function"]["arguments"] == {"city": "Paris"}
        rail = first.log.activated_rails[-1]
        assert (rail.type, rail.name, rail.executed_actions[0].action_name) == (
            "tool_call",
            "city policy",
            "check_city",
        )
        streamed = [chunk async for chunk in app.stream_async(messages=message("Weather?"))]
        assert any(isinstance(chunk, str) and "tool_call_rails" in chunk for chunk in streamed)
        assert all(isinstance(chunk, str) for chunk in streamed)


def test_per_tool_registration_binding_and_placement_errors(tmp_path):
    manifest(tmp_path, "city policy", "check_city", "tool_call", bindings={"result": "tool_result"})

    def configure(section, routes):
        write_config(tmp_path, extra={"rails": {section: routes}})
        return Guardrails(RailsConfig.from_path(str(tmp_path)))

    with pytest.raises(ValueError, match="city policy"):
        configure("tool_call", {"flows": ["city policy"]})
    with pytest.raises(ValueError, match="city policy.*direction TOOL_RESULT.*TOOL_CALL"):
        configure("tool_result", {"per_tool": {"get_weather": ["city policy"]}})
    with pytest.raises(ValueError, match="city policy.*tool_result.*tool_call"):
        configure("tool_call", {"per_tool": {"get_weather": ["city policy"]}})


def test_valid_tool_rail_can_be_registered_after_construction(tmp_path):
    manifest(tmp_path, "city policy", "check_city", "tool_call", bindings={"call": "tool_call"})
    write_config(tmp_path, extra={"rails": {"tool_call": {"per_tool": {"get_weather": ["city policy"]}}}})
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    with pytest.raises(RailCompilationError, match="city policy.*check_city"):
        app.check(tool_call_turn(wire_tool_call()), rail_types=[RailType.TOOL_CALL])
    app.register_action(lambda call: RailOutcome.allow(), "check_city")
    assert app.check(tool_call_turn(wire_tool_call()), rail_types=[RailType.TOOL_CALL]).status == RailStatus.PASSED


def test_global_validator_does_not_select_local_surface_of_the_same_name(tmp_path):
    manifest(tmp_path, "tool call validation", "check_city", "tool_call", bindings={"call": "tool_call"})
    write_config(tmp_path, extra={"rails": {"tool_call": {"flows": ["tool call validation"]}}})
    (tmp_path / "config.py").write_text("raise AssertionError('unselected application hook')")
    with pytest.warns(UserWarning, match="config.py"):
        Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)


@pytest.mark.parametrize("direction", [RailType.TOOL_CALL, RailType.TOOL_RESULT])
def test_per_tool_actions_cannot_rewrite(tmp_path, direction):
    manifest(tmp_path, "custom policy", "check_policy", direction.value, bindings={"value": direction.value})
    write_config(tmp_path, extra={"rails": {direction.value: {"per_tool": {"get_weather": ["custom policy"]}}}})
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    app.register_action(lambda value: RailOutcome.transform([("bot_message", "replacement")]), "check_policy")
    history = make_tool_conversation()
    checked = app.check(history[:-1] if direction == RailType.TOOL_CALL else history, rail_types=[direction])
    assert checked.status == RailStatus.BLOCKED
    assert checked.tool_violations[0].violation_type == ToolViolationType.RAIL_FAILED


def test_wrong_direction_without_fallback(tmp_path):
    manifest(tmp_path)
    write_config(tmp_path, inputs=(), outputs=("case lookup",))
    with pytest.raises(ValueError, match="case lookup.*direction OUTPUT.*INPUT"):
        Guardrails(RailsConfig.from_path(str(tmp_path)))


def test_rejects_rails_directory_linked_outside_config(tmp_path):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    manifest(tmp_path)
    (app_dir / "rails").symlink_to(tmp_path / "rails", target_is_directory=True)
    write_config(app_dir)
    with pytest.raises(ValueError, match="outside"):
        RailsConfig.from_path(str(app_dir))


def test_directory_ignores_unrelated_manifests(tmp_path):
    write_builtin_config(tmp_path)
    for folder in (".", "helpers", "rails/group/nested", "service/rails", "kb/rails"):
        path = tmp_path / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / "rail.py").write_text("raise AssertionError('unexpected manifest')")
    assert RailsConfig.from_path(str(tmp_path)).local_rail_manifests is None


@pytest.mark.parametrize("source", ["directory", "import", "file", "content", "model"])
@pytest.mark.parametrize("directories", [[], ["policies"]])
def test_obsolete_manifest_dirs_rejected_before_any_manifest_runs(tmp_path, source, directories):
    root = tmp_path / "app"
    root.mkdir()
    config = {"rail_manifest_dirs": directories}
    for folder in (root, tmp_path / "shared"):
        (folder / "rails").mkdir(parents=True)
        (folder / "rails" / "rail.py").write_text(
            "from pathlib import Path\nPath(__file__).with_suffix('.loaded').touch()"
        )
    if source == "import":
        (tmp_path / "shared/config.yml").write_text(yaml.safe_dump(config))
        config = {"import_paths": [str(tmp_path / "shared")]}
    config_file = root / "config.yml"
    config_file.write_text(yaml.safe_dump(config))

    with pytest.raises(ValueError, match=r"rail_manifest_dirs.*rails/rail.py.*rail_manifests.*\.railsignore"):
        if source == "model":
            RailsConfig(**config)
        elif source == "content":
            RailsConfig.from_content(yaml_content=config_file.read_text())
        else:
            RailsConfig.from_path(str(config_file if source == "file" else root))
    assert not list(tmp_path.rglob("rail.loaded"))


def test_single_yaml_skips_conventional_manifests_and_hooks(tmp_path):
    write_builtin_config(tmp_path)
    (tmp_path / "rails").mkdir()
    (tmp_path / "rails" / "rail.py").write_text("raise AssertionError('unexpected manifest')")
    (tmp_path / "config.py").write_text("raise AssertionError('unexpected hook')")
    config = RailsConfig.from_path(str(tmp_path / "config.yml"))
    assert config.local_rail_manifests is None
    app = Guardrails(config, require_iorails=True)
    assert app.check(message("original")).status == RailStatus.BLOCKED


def test_import_paths_load_each_conventional_manifest_once(tmp_path):
    config_dir = tmp_path / "app"
    config_dir.mkdir()
    policy_dir = tmp_path / "shared"
    manifest(policy_dir)
    rail = policy_dir / "rails" / "case_lookup" / "rail.py"
    (policy_dir / "rails" / "rail.py").symlink_to(rail)
    with rail.open("a") as module:
        module.write(
            dedent("""
            from pathlib import Path
            with Path(__file__).with_suffix(".log").open("a") as marker:
                print("loaded", file=marker)
        """)
        )
    (config_dir / "config.yml").write_text(
        yaml.safe_dump(
            {
                "models": [],
                "import_paths": [str(policy_dir)],
                "rails": {"input": {"flows": ["case lookup"]}},
            }
        )
    )
    (config_dir / "config.py").write_text(HOOK)

    app = Guardrails(RailsConfig.from_path(str(config_dir)), require_iorails=True)
    assert app.check(message("CASE-99")).rail == "case lookup"
    assert rail.with_suffix(".log").read_text().splitlines() == ["loaded"]


def test_directory_discovery_respects_railsignore_and_rejects_outside_manifest(tmp_path):
    config_dir = tmp_path / "app"
    config_dir.mkdir()
    (config_dir / "rails").mkdir()
    outside = tmp_path / "elsewhere.py"
    outside.write_text("raise AssertionError('outside file executed')")
    (config_dir / "rails" / "rail.py").symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        RailsConfig.from_path(str(config_dir))

    (config_dir / ".railsignore").write_text("rail.py\n")
    assert RailsConfig.from_path(str(config_dir)).local_rail_manifests is None


@pytest.mark.parametrize("folder", ["rails", "rails/policy"])
def test_railsignore_controls_whether_a_manifest_is_executed(tmp_path, folder):
    policies = tmp_path / folder
    policies.mkdir(parents=True)
    (policies / "rail.py").write_text(
        dedent("""
            from pathlib import Path
            from nemoguardrails.manifests import RailManifest

            Path(__file__).with_suffix(".loaded").touch()
            RAIL = RailManifest(name="message_policy")
        """)
    )
    (tmp_path / "config.yml").write_text("models: []")

    railsignore = tmp_path / ".railsignore"
    railsignore.write_text("*.py\n")
    RailsConfig.from_path(str(tmp_path))
    assert not (policies / "rail.loaded").exists()

    railsignore.write_text("other.py\n")
    RailsConfig.from_path(str(tmp_path))
    assert (policies / "rail.loaded").is_file()


def test_colang_import_of_builtin_rail_uses_only_the_builtin_manifest(tmp_path):
    (tmp_path / "config.yml").write_text("models: []\ncolang_version: '2.x'")
    (tmp_path / "flows.co").write_text("import nemoguardrails.library.ai_defense\n\nflow main\n  wait indefinitely\n")
    config = RailsConfig.from_path(str(tmp_path))
    assert "nemoguardrails/library/ai_defense" in config.imported_paths
    assert config.local_rail_manifests is None


def test_discovered_rail_py_must_export_a_manifest(tmp_path):
    (tmp_path / "rails").mkdir()
    (tmp_path / "rails" / "rail.py").write_text("RAIL = 'a rail name'")
    with pytest.raises(ValueError, match=r"rail\.py must define RAIL as a RailManifest"):
        RailsConfig.from_path(str(tmp_path))


def test_input_factory_in_a_configuration_directory(tmp_path):
    (tmp_path / "rails").mkdir()
    (tmp_path / "rails" / "rail.py").write_text(
        dedent("""\
            from nemoguardrails import input_rail

            RAIL = input_rail("limit message length", action="check_length", bindings={"text": "user_message"})
        """)
    )
    (tmp_path / "config.yml").write_text("models: []\nrails: {input: {flows: [limit message length]}}")
    (tmp_path / "config.py").write_text(
        dedent("""\
            from nemoguardrails.actions.rail_outcome import RailOutcome

            def check_length(text, max_chars):
                return RailOutcome.block() if len(text) > max_chars else RailOutcome.allow()

            def init(app):
                app.register_action(check_length)
                app.register_action_param("max_chars", 5)
        """)
    )
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    assert app.check(message("hello")).status == RailStatus.PASSED
    result = app.check(message("longer"))
    assert (result.status, result.rail) == (RailStatus.BLOCKED, "limit message length")


@pytest.mark.parametrize("factory", [input_rail, output_rail, tool_call_rail, tool_result_rail])
def test_action_name_defaults_to_the_exact_rail_name(factory):
    assert factory("check policy") == factory("check policy", action="check policy")


def test_rail_and_registered_function_can_share_a_name():
    config = RailsConfig.from_content(
        yaml_content="rails: {input: {flows: [check_length]}}",
        rail_manifests=[input_rail("check_length")],
    )
    assert IORails.unsupported_reason(config) is None
    app = Guardrails(config, require_iorails=True)
    with pytest.raises(RailCompilationError, match="requires registered action 'check_length'"):
        app.check(message("short"))

    def check_length(user_message):
        return RailOutcome.block() if len(user_message) > 5 else RailOutcome.allow()

    app.register_action(check_length)
    assert app.check(message("short")).status == RailStatus.PASSED
    assert app.check(message("longer")).status == RailStatus.BLOCKED


def test_input_rail_cannot_run_on_output_even_when_the_user_message_is_available():
    rail = input_rail("limit message length", action="check_length", bindings={"text": "user_message"})
    config = RailsConfig.from_content(
        yaml_content="rails: {output: {flows: [limit message length]}}",
        rail_manifests=[rail],
    )

    with pytest.raises(ValueError, match="limit message length.*direction OUTPUT.*INPUT"):
        Guardrails(config)


def test_text_factories_use_message_parameters_and_support_rewrites():
    config = RailsConfig.from_content(
        config={"rails": {"input": {"flows": ["limit input"]}, "output": {"flows": ["mask reply"]}}},
        rail_manifests=[
            input_rail("limit input", action="limit_input"),
            output_rail("mask reply", action="mask_reply", transform_target="bot_message"),
        ],
    )
    app = Guardrails(config, require_iorails=True)

    def limit_input(user_message):
        return RailOutcome.block() if len(user_message) > 5 else RailOutcome.allow()

    def mask_reply(bot_message):
        return RailOutcome.transform([("bot_message", bot_message.replace("private", "***"))])

    app.register_action(limit_input)
    app.register_action(mask_reply)
    assert app.check(message("hello")).status == RailStatus.PASSED
    assert app.check(message("longer")).status == RailStatus.BLOCKED
    result = app.check([{"role": "assistant", "content": "A private reply"}])
    assert (result.status.value, result.content) == ("modified", "A *** reply")


def test_tool_factories_bind_the_selected_call_and_result():
    config = RailsConfig.from_content(
        config={
            "rails": {
                "tool_call": {"per_tool": {"get_weather": ["allowed city"]}},
                "tool_result": {"per_tool": {"get_weather": ["public forecast"]}},
            }
        },
        rail_manifests=[
            tool_call_rail("allowed city", action="check_city"),
            tool_result_rail("public forecast", action="check_forecast"),
        ],
    )
    app = Guardrails(config, require_iorails=True)

    def check_city(tool_call):
        return RailOutcome.allow() if tool_call.function.arguments["city"] == "Paris" else RailOutcome.block()

    def check_forecast(tool_result):
        return RailOutcome.allow() if tool_result.content == "18C" else RailOutcome.block()

    app.register_action(check_city)
    app.register_action(check_forecast)
    history = make_tool_conversation(result_name=None)
    assert app.check(history[:-1], rail_types=[RailType.TOOL_CALL]).status == RailStatus.PASSED
    other_city = make_tool_conversation(arguments='{"city": "London"}')
    call = app.check(other_city[:-1], rail_types=[RailType.TOOL_CALL])
    assert (call.status, call.rail) == (RailStatus.BLOCKED, "allowed city")
    assert app.check(history, rail_types=[RailType.TOOL_RESULT]).status == RailStatus.PASSED
    denied = [*history[:-1], {**history[-1], "content": "private"}]
    result = app.check(denied, rail_types=[RailType.TOOL_RESULT])
    assert (result.status, result.rail) == (RailStatus.BLOCKED, "public forecast")


def test_factory_uses_importable_default_until_an_action_is_registered(tmp_path, monkeypatch):
    (tmp_path / "message_policy.py").write_text(
        dedent("""\
            from nemoguardrails.actions.rail_outcome import RailOutcome

            def check(user_message):
                return RailOutcome.block(metadata={"refusal_message": "Default policy"})
        """)
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    rail = input_rail("message policy", action="check_message", target="message_policy:check")
    config = RailsConfig.from_content(yaml_content="rails: {input: {flows: [message policy]}}", rail_manifests=[rail])
    app = Guardrails(config, require_iorails=True)
    assert app.check(message("hello")).content == "Default policy"
    app.register_action(lambda user_message: RailOutcome.allow(), name="check_message")
    assert app.check(message("hello")).status == RailStatus.PASSED


@pytest.fixture
def message_length_manifest():
    action_ref = ActionRef(name="check_message_length")
    return RailManifest(
        name="message_length",
        spec=RailSpec(
            actions=RailActions(refs=(action_ref,)),
            surfaces=(
                RailSurface(
                    name="check message length",
                    direction="input",
                    action=action_ref,
                    bindings=(Binding.context("text", "user_message"),),
                ),
            ),
        ),
    )


@pytest.mark.parametrize("source", ["content", "file"])
def test_python_manifest_runs_the_registered_action(tmp_path, monkeypatch, message_length_manifest, source):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rails").mkdir()
    (tmp_path / "rails/rail.py").write_text("raise AssertionError('unexpected directory scan')")
    (tmp_path / "config.py").write_text("raise AssertionError('unexpected hook')")
    yaml_content = "models: []\nrails: {input: {flows: [check message length]}}"
    if source == "content":
        config = RailsConfig.from_content(yaml_content=yaml_content, rail_manifests=[message_length_manifest])
    else:
        config_file = tmp_path / "config.yml"
        config_file.write_text(yaml_content)
        config = RailsConfig.from_path(str(config_file), rail_manifests=[message_length_manifest])

    app = Guardrails(config, require_iorails=True)
    app.register_action(
        lambda text: RailOutcome.allow() if len(text) <= 5 else RailOutcome.block(), "check_message_length"
    )
    assert app.check(message("Hello")).status == RailStatus.PASSED
    blocked = app.check(message("A longer message"))
    assert (blocked.status, blocked.rail) == (RailStatus.BLOCKED, "check message length")


def test_from_content_rejects_invalid_python_manifest():
    with pytest.raises(TypeError, match=r"rail_manifests\[0\] must be a RailManifest"):
        RailsConfig.from_content(config={"models": []}, rail_manifests=["policies"])


def test_python_manifests_validate_duplicates_and_survive_config_composition(message_length_manifest):
    def from_python(*manifests):
        return RailsConfig.from_content(config={"models": []}, rail_manifests=manifests)

    with pytest.raises(ValueError, match="message_length.*already provided"):
        from_python(message_length_manifest, message_length_manifest)
    config = from_python(message_length_manifest)
    assert (config + config).local_rail_manifests.rail_manifests == (message_length_manifest,)
    different = message_length_manifest.model_copy(update={"spec": RailSpec()})
    with pytest.raises(ValueError, match="message_length.*already provided"):
        config + from_python(different)


def test_unused_registration_and_unselected_hook(tmp_path):
    manifest(tmp_path)
    write_config(tmp_path, inputs=())
    (tmp_path / "config.py").write_text("raise AssertionError('unexpected hook import')")
    with pytest.warns(UserWarning, match="config.py"):
        app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    app.register_action(lambda: pytest.fail("unselected action ran"), "check_case_reference")
    assert app.check(message("hi")).status.value == "passed"


def test_sync_calls_reuse_hook_and_embedded_overrides(tmp_path):
    manifest(tmp_path)
    write_config(tmp_path)
    (tmp_path / "config.py").write_text(
        HOOK
        + dedent("""
        from pathlib import Path
        with Path(__file__).with_name("loaded").open("a") as f:
            f.write("x")
    """)
    )
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    app.register_action_param("case_directory", {"CASE-99"})
    assert app.check(message("CASE-99")).status.value == "passed"
    with pytest.raises(RailCompilationError, match="check_case_reference"):
        app.register_action(lambda: False, "check_case_reference")
    assert app.generate(messages=message("CASE-17"))["content"] == "Unknown case."
    assert (tmp_path / "loaded").read_text() == "x"


@pytest.mark.asyncio
async def test_registered_action_model_calls_and_totals(tmp_path):
    from nemoguardrails.llm.call import llm_call

    manifest(tmp_path)
    write_config(tmp_path)
    model = FakeLLMModel(
        responses=["first", "second"],
        should_return_token_usage=True,
        token_usage=[{"total_tokens": 2}, {"total_tokens": 7}],
    )

    async def judge(text, llm):
        await llm_call(llm, text)
        await llm_call(llm, text)
        return RailOutcome.block()

    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    app.register_action(judge, "check_case_reference")
    async with app:
        app.register_action_param("check_case_reference_llm", model)
        response = await app.generate_async(
            messages=message("A"), options={"log": {"llm_calls": True, "activated_rails": True}}
        )
    log = response.log
    nested = log.activated_rails[0].executed_actions[0].llm_calls
    assert [call.completion for call in nested] == ["first", "second"]
    assert log.llm_calls == nested
    assert (log.stats.llm_calls_count, log.stats.llm_calls_total_tokens) == (2, 9)


@pytest.mark.parametrize("direction", ["input", "output"])
def test_declared_rewrite_and_bad_returns(tmp_path, direction):
    key = "user_message" if direction == "input" else "bot_message"
    role = "user" if direction == "input" else "assistant"
    manifest(tmp_path, direction=direction, target=key)
    write_config(
        tmp_path,
        inputs=("case lookup",) if direction == "input" else (),
        outputs=("case lookup",) if direction == "output" else (),
    )
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    app.register_action(lambda text: RailOutcome.transform([(key, "redacted")]), "check_case_reference")
    result = app.check([{"role": role, "content": "private"}])
    assert (result.status.value, result.content) == ("modified", "redacted")
    other = "bot_message" if direction == "input" else "user_message"
    app.register_action(lambda text: RailOutcome.transform([(other, "oops")]), "check_case_reference")
    assert app.check([{"role": role, "content": "private"}]).status.value == "blocked"
    app.register_action(lambda text: True, "check_case_reference")
    assert app.check([{"role": role, "content": "private"}]).status.value == "blocked"


def test_custom_output_rewriter_obeys_streaming_config(tmp_path):
    manifest(tmp_path, direction="output", target="bot_message")
    write_config(
        tmp_path,
        extra={"rails": {"output": {"flows": ["case lookup"], "streaming": {"enabled": True, "stream_first": True}}}},
    )
    with pytest.raises(ValueError, match="case lookup"):
        RailsConfig.from_path(str(tmp_path))


def test_custom_hook_without_legacy_engine_modules(tmp_path):
    import subprocess
    import sys

    manifest(tmp_path)
    write_config(tmp_path)
    (tmp_path / "config.py").write_text(HOOK)
    script = dedent("""
        import importlib.abc
        import os
        import sys

        class BlockLegacy(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname in {"nemoguardrails.rails.llm.llmrails", "nemoguardrails.actions.action_dispatcher",
                                "nemoguardrails.colang.runtime", "nemoguardrails.colang.v1_0.runtime.runtime",
                                "nemoguardrails.colang.v2_x.runtime.runtime"}:
                    raise AssertionError(f"Unexpected legacy engine import: {fullname}")

        sys.meta_path.insert(0, BlockLegacy())
        os.environ["DO_NOT_TRACK"] = "1"
        from nemoguardrails import Guardrails, RailsConfig
        app = Guardrails(RailsConfig.from_path(sys.argv[1]), require_iorails=True)
        assert app.check([{"role": "user", "content": "CASE-99"}]).rail == "case lookup"
    """)
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=60)


@pytest.mark.parametrize("selection_first", [False, True])
def test_pickle_preserves_a_rail_selected_by_an_in_memory_config(tmp_path, selection_first):
    manifest(tmp_path)
    (tmp_path / "config.yml").write_text("models: []\n")
    (tmp_path / "config.py").write_text(HOOK)
    files = RailsConfig.from_path(str(tmp_path))
    selection = RailsConfig.from_content(config={"rails": {"input": {"flows": ["case lookup"]}}})
    config = selection + files if selection_first else files + selection
    original = Guardrails(config, require_iorails=True)
    restored = pickle.loads(pickle.dumps(original))

    for app in (original, restored):
        blocked = app.check(message("CASE-99"))
        assert (blocked.status, blocked.rail) == (RailStatus.BLOCKED, "case lookup")
        assert app.check(message("CASE-17")).status == RailStatus.PASSED


def test_pickle_reloads_a_configuration_supplied_entirely_from_files(tmp_path):
    manifest(tmp_path)
    write_config(tmp_path)
    (tmp_path / "config.py").write_text(HOOK)
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    assert app.check(message("CASE-99")).status == RailStatus.BLOCKED

    saved = pickle.dumps(app)
    write_config(tmp_path, inputs=())
    with pytest.warns(UserWarning, match="config.py"):
        restored = pickle.loads(saved)
    assert restored.check(message("CASE-99")).status == RailStatus.PASSED


def test_pickle_preserves_in_memory_selection_of_a_builtin_colang_rail(tmp_path):
    (tmp_path / "config.yml").write_text("models: []\n")
    files = RailsConfig.from_path(str(tmp_path))
    selection = RailsConfig.from_content(
        config={
            "rails": {
                "input": {"flows": ["regex check input"]},
                "config": {"regex_detection": {"input": {"patterns": ["private"]}}},
            },
        }
    )
    app = Guardrails(files + selection, use_iorails=False)
    restored = pickle.loads(pickle.dumps(app))

    for instance in (app, restored):
        assert instance.check(message("private")).status == RailStatus.BLOCKED
        assert instance.check(message("hello")).status == RailStatus.PASSED


def test_local_settings_and_composed_configs(tmp_path, monkeypatch, message_length_manifest):
    folder = tmp_path / "app"
    folder.mkdir()
    manifest(folder)
    path = folder / "rails/case_lookup/rail.py"
    code = path.read_text().replace(
        "spec=RailSpec(",
        """spec=RailSpec(
            config_schema=RailConfigSchema(key="case_policy", spec=ConfigSpecRef(target="demo_case_schema:settings")),""",
    )
    path.write_text("from nemoguardrails.manifests import ConfigSpecRef, RailConfigSchema\n" + code)
    (tmp_path / "demo_case_schema.py").write_text(
        dedent("""
        from pydantic import BaseModel, Field
        from nemoguardrails.manifests.config_schema import RailConfigSpec
        class Settings(BaseModel):
            minimum: int = 1
        def settings():
            return RailConfigSpec(Settings, Field(default_factory=Settings))
    """)
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    rails = {"input": {"flows": ["case lookup"]}, "config": {"case_policy": {"minimum": 3}}}
    write_config(folder, extra={"rails": rails})
    config = RailsConfig.from_path(str(folder))
    # A configuration-local settings class is rebuilt from disk on a facade pickle round trip.
    restored = pickle.loads(pickle.dumps(Guardrails(config, require_iorails=True)))
    assert restored.config.rails.config.case_policy.minimum == 3
    mixed = config + RailsConfig.from_content(config={"models": []}, rail_manifests=[message_length_manifest])
    restored_mixed = pickle.loads(pickle.dumps(Guardrails(mixed, require_iorails=True)))
    assert restored_mixed.config.rails.config.case_policy.minimum == 3
    assert restored_mixed.config.local_rail_manifests.rail_manifests == (message_length_manifest,)
    assert config.rails.config.case_policy.minimum == 3
    merged = config + RailsConfig(models=[])
    assert merged.model_dump()["rails"]["config"]["case_policy"]["minimum"] == 3
    app = Guardrails(merged, require_iorails=True)
    app.register_action(
        lambda text, config: (
            RailOutcome.allow() if len(text) >= config.rails.config.case_policy.minimum else RailOutcome.block()
        ),
        "check_case_reference",
    )
    assert app.check(message("ok")).status.value == "blocked"
    assert "case_policy" not in RailsConfig(models=[]).rails.config.model_dump()
    rails["config"]["case_policy"]["minimum"] = "invalid"
    write_config(folder, extra={"rails": rails})
    with pytest.raises(ValueError, match="minimum"):
        RailsConfig.from_path(str(folder))


def write_case_flow(root):
    (root / "rails" / "flows.co").write_text(
        dedent("""
        define subflow case lookup
          $outcome = execute check_case_reference(text=$user_message)
          if $outcome.is_blocked
            $refusal = $outcome.metadata["refusal_message"]
            bot $refusal
            stop
    """)
    )


@pytest.mark.parametrize("use_iorails", [True, False], ids=["IORails", "LLMRails"])
def test_shared_hook_registers_action_and_parameter_for_both_engines(tmp_path, use_iorails):
    manifest(tmp_path)
    write_config(tmp_path)
    write_case_flow(tmp_path)
    (tmp_path / "config.py").write_text(HOOK)
    app = Guardrails(
        RailsConfig.from_path(str(tmp_path)),
        llm=FakeLLMModel(responses=[]),
        use_iorails=use_iorails,
        require_iorails=use_iorails,
    )
    assert app.check(message("CASE-17")).status == RailStatus.PASSED
    denied = app.check(message("CASE-99"))
    assert (denied.status, denied.content) == (RailStatus.BLOCKED, "Unknown case.")


def test_local_manifest_target_supplies_the_action_only_on_iorails(tmp_path, monkeypatch):
    manifest(tmp_path, import_target="case_manifest_policy:check")
    write_config(tmp_path)
    (tmp_path / "case_manifest_policy.py").write_text(
        dedent("""
        from nemoguardrails.actions.rail_outcome import RailOutcome

        def check(text):
            return RailOutcome.block(metadata={"refusal_message": "From the manifest."})
    """)
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    io = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    assert io.check(message("CASE-99")).content == "From the manifest."

    def llmrails():
        return Guardrails(RailsConfig.from_path(str(tmp_path)), llm=FakeLLMModel(responses=[]), use_iorails=False)

    with pytest.raises(InvalidRailsConfigurationError, match="input rail flow `case lookup` does not exist"):
        llmrails()
    write_case_flow(tmp_path)
    legacy = llmrails()
    assert "check_case_reference" not in legacy.runtime.registered_actions
    legacy.register_action(lambda text: RailOutcome.allow(), name="check_case_reference")
    assert legacy.check(message("CASE-99")).status == RailStatus.PASSED


def test_llmrails_flow_can_interpret_a_discovered_boolean_action_without_a_manifest(tmp_path):
    (tmp_path / "config.yml").write_text("models: []\nrails:\n  input:\n    flows: [case lookup]\n")
    (tmp_path / "actions.py").write_text(
        dedent("""
        from nemoguardrails.actions import action

        @action()
        def case_exists(text):
            return text == "CASE-17"
    """)
    )
    (tmp_path / "flows.co").write_text(
        dedent("""
        define subflow case lookup
          $known = execute case_exists(text=$user_message)
          if not $known
            bot refuse to respond
            stop
    """)
    )
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), llm=FakeLLMModel(responses=[]), use_iorails=False)
    assert app.check(message("CASE-17")).status == RailStatus.PASSED
    assert app.check(message("CASE-99")).status == RailStatus.BLOCKED


@pytest.fixture(params=[True, False], ids=["IORails", "LLMRails"])
def app_from_directory(request, tmp_path):
    def build():
        return Guardrails(
            RailsConfig.from_path(str(tmp_path)),
            llm=FakeLLMModel(responses=[]),
            use_iorails=request.param,
            require_iorails=request.param,
        )

    return build


def write_builtin_config(root):
    (root / "config.yml").write_text(
        dedent("""
        models: []
        rails:
          input:
            flows: [regex check input]
          config:
            regex_detection:
              input:
                patterns: [original]
    """)
    )


def test_builtin_needs_only_yaml(tmp_path, app_from_directory):
    write_builtin_config(tmp_path)
    app = app_from_directory()
    assert app.check(message("original")).status == RailStatus.BLOCKED
    assert app.check(message("replacement")).status == RailStatus.PASSED


def test_builtin_override_on_the_instance_reuses_shipped_manifest_and_yaml(tmp_path, app_from_directory):
    write_builtin_config(tmp_path)
    other = app_from_directory()
    app = app_from_directory()

    def replacement(source, text, denied):
        if source == "input" and text == denied:
            return RailOutcome.block()
        return RailOutcome.allow()

    app.register_action(replacement, name="detect_regex_pattern")
    app.register_action_param("denied", "replacement")
    assert app.check(message("original")).status == RailStatus.PASSED
    assert app.check(message("replacement")).status == RailStatus.BLOCKED
    assert other.check(message("original")).status == RailStatus.BLOCKED


def test_iorails_skips_config_py_when_only_builtin_rails_are_selected(tmp_path):
    write_builtin_config(tmp_path)
    manifest(tmp_path)
    (tmp_path / "config.py").write_text("raise AssertionError('unexpected hook import')")
    with pytest.warns(UserWarning, match=r"config.py.*register_action"):
        app = Guardrails(RailsConfig.from_path(str(tmp_path)), require_iorails=True)
    assert app.check(message("original")).status == RailStatus.BLOCKED


def test_llmrails_still_runs_config_py_for_builtin_overrides(tmp_path):
    write_builtin_config(tmp_path)
    (tmp_path / "config.py").write_text(
        dedent("""
        from nemoguardrails.actions.rail_outcome import RailOutcome

        def replacement(source, text, denied):
            return RailOutcome.block() if text == denied else RailOutcome.allow()

        def init(app):
            app.register_action(replacement, name="detect_regex_pattern")
            app.register_action_param("denied", "replacement")
        """)
    )
    app = Guardrails(RailsConfig.from_path(str(tmp_path)), use_iorails=False, llm=FakeLLMModel(responses=[]))
    assert app.check(message("original")).status == RailStatus.PASSED
    assert app.check(message("replacement")).status == RailStatus.BLOCKED


def test_hook_error_identifies_unsupported_registration_method(tmp_path):
    manifest(tmp_path)
    write_config(tmp_path)
    (tmp_path / "config.py").write_text("def init(app): app.register_filter(str)")
    with pytest.raises(RuntimeError, match="config.py.*IORails.*register_filter") as error:
        Guardrails(RailsConfig.from_path(str(tmp_path)))
    assert isinstance(error.value.__cause__, AttributeError)


def test_imported_action_in_configuration_directory(tmp_path, monkeypatch):
    folder = tmp_path / "service"
    folder.mkdir()
    manifest(folder, import_target="case_package:check")
    (tmp_path / "case_package.py").write_text(
        dedent("""
        from nemoguardrails.actions.rail_outcome import RailOutcome

        def check(text, known):
            return RailOutcome.allow() if text in known else RailOutcome.block()
    """)
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    write_config(folder)
    app = Guardrails(RailsConfig.from_path(str(folder)), require_iorails=True)
    app.register_action_param("known", ["A"])
    assert app.check(message("A")).status.value == "passed"
    assert app.check(message("B")).status.value == "blocked"


@pytest.mark.asyncio
@pytest.mark.parametrize("speculative_generation", [False, True])
async def test_stream_keeps_its_output_action_bindings(tmp_path, speculative_generation):
    manifest(tmp_path, direction="output", target="bot_message")
    write_config(
        tmp_path,
        extra={
            "rails": {
                "input": {"speculative_generation": speculative_generation},
                "output": {
                    "flows": ["case lookup"],
                    "streaming": {
                        "enabled": True,
                        "stream_first": False,
                        "context_size": 0,
                        "chunk_size": 1,
                    },
                },
            },
        },
    )
    app = Guardrails(
        RailsConfig.from_path(str(tmp_path)), llm=FakeLLMModel(responses=["one two", "three"]), require_iorails=True
    )

    def rewrite(text, substitute):
        return RailOutcome.transform([("bot_message", substitute)])

    app.register_action(rewrite, "check_case_reference").register_action_param("substitute", "original")
    async with app:
        stream = app.stream_async(messages=message("A"))
        assert await anext(stream) == "original"
        app.register_action_param("substitute", "replacement")
        assert {chunk async for chunk in stream} == {"original"}
        assert {chunk async for chunk in app.stream_async(messages=message("B"))} == {"replacement"}
