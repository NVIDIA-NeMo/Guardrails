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

import inspect
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import nemoguardrails
from nemoguardrails.actions.action_dispatcher import (
    LEGACY_UNMANIFESTED_LIBRARY_PACKAGES,
    ActionDispatcher,
)
from nemoguardrails.manifests import ActionRef, default_rail_catalog


def _lazy_test_action(value: str = "ok") -> str:
    return value


setattr(_lazy_test_action, "action_meta", {"name": "lazy_test_action"})


def _mismatched_lazy_test_action() -> None:
    return None


setattr(_mismatched_lazy_test_action, "action_meta", {"name": "different_lazy_action"})


@pytest.fixture
def temp_module():
    """Temporary module with actions for testing"""

    with tempfile.TemporaryDirectory() as temp_dir:
        module_path = Path(temp_dir) / "actions.py"
        with open(module_path, "w") as f:
            f.write(
                """
import inspect

def action_meta(name):
    def decorator(func):
        func.action_meta = {"name": name}
        return func
    return decorator

@action_meta("test_action")
def test_action():
    return "test"

class TestActionClass:
    action_meta = {"name": "test_action_class"}

    def run(self):
        return "test_class"
"""
            )
        yield module_path


def test_load_actions_from_module(temp_module):
    """Test loading actions from a valid and existing module"""

    dispatcher = ActionDispatcher(load_all_actions=False)
    actions = dispatcher._load_actions_from_module(temp_module)

    assert "test_action" in actions
    assert "test_action_class" in actions
    assert callable(actions["test_action"])
    assert inspect.isclass(actions["test_action_class"])


def test_register_callable_without_name_raises():
    class CallableAction:
        def __call__(self):
            return None

    dispatcher = ActionDispatcher(load_all_actions=False)

    with pytest.raises(ValueError, match="explicit name"):
        dispatcher.register_action(CallableAction())


@pytest.mark.asyncio
async def test_execute_action_with_async_invoke():
    class AsyncInvokeAction:
        async def ainvoke(self, *, input):
            return input["value"]

    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher.register_action(AsyncInvokeAction(), name="async_invoke")

    result = await dispatcher.execute_action("async_invoke", params={"value": "done"})

    assert result == ("done", "success")


def _get_manifest_action_refs(record):
    if record.manifest.actions is None:
        return ()

    return record.manifest.actions.refs


def _get_manifest_action_modules(catalog):
    return {
        action_ref.target.partition(":")[0]
        for record in catalog.records.values()
        for action_ref in _get_manifest_action_refs(record)
    }


def test_load_all_actions_registers_builtin_library_action_refs_lazily():
    catalog = default_rail_catalog()
    action_modules = _get_manifest_action_modules(catalog)

    action_module = "nemoguardrails.library.content_safety.actions"
    sys.modules.pop(action_module, None)
    loaded_modules = set(sys.modules)

    dispatcher = ActionDispatcher(load_all_actions=True)

    assert action_modules.isdisjoint(set(sys.modules) - loaded_modules)
    assert "content_safety_check_input" in dispatcher.get_registered_actions()
    assert dispatcher.is_manifest_action("ContentSafetyCheckInputAction")
    assert action_module not in sys.modules

    registered_actions = dispatcher.registered_actions

    assert "content_safety_check_input" in registered_actions
    assert "unknown_action" not in registered_actions
    assert action_module not in sys.modules
    assert callable(registered_actions["content_safety_check_input"])
    assert action_module in sys.modules


def test_load_all_actions_preserves_unmanifested_library_actions():
    dispatcher = ActionDispatcher(load_all_actions=True)

    assert "GetCurrentDateTimeAction" in dispatcher.get_registered_actions()
    assert "GetAttentionPercentageAction" in dispatcher.get_registered_actions()
    assert not isinstance(dispatcher.registered_actions["GetCurrentDateTimeAction"], ActionRef)
    assert not dispatcher.is_manifest_action("GetCurrentDateTimeAction")


@pytest.fixture
def cwd_with_actions_py(tmp_path, monkeypatch):
    """A working directory whose `actions.py` registers `cwd_action` and touches `imported` when imported."""
    (tmp_path / "actions.py").write_text(
        "from pathlib import Path\n"
        "from nemoguardrails.actions import action\n"
        "Path(__file__).with_name('imported').touch()\n"
        "@action(name='cwd_action')\n"
        "def cwd_action():\n"
        "    return 'cwd'\n"
    )
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_load_all_actions_loads_the_working_directory_by_default(cwd_with_actions_py):
    """`load_all_actions` alone, as the Colang runtimes use it, imports the working directory's `actions.py`."""
    dispatcher = ActionDispatcher(load_all_actions=True)

    assert dispatcher.has_registered("cwd_action")
    assert (cwd_with_actions_py / "imported").exists()


def test_load_all_actions_skips_the_working_directory_when_asked(cwd_with_actions_py):
    """With `load_cwd_actions=False`, the working directory's `actions.py` is never imported."""
    dispatcher = ActionDispatcher(load_all_actions=True, load_cwd_actions=False)

    assert not dispatcher.has_registered("cwd_action")
    assert not (cwd_with_actions_py / "imported").exists()
    assert dispatcher.has_registered("GetCurrentDateTimeAction")


def test_legacy_unmanifested_packages_match_library_layout():
    """Eagerly loaded packages must equal the library packages without a manifest.

    The dispatcher only loads `LEGACY_UNMANIFESTED_LIBRARY_PACKAGES` eagerly; a
    new library action package without a rail.py manifest would otherwise never
    be registered, so this locks the constant to the actual library layout.
    """
    library_root = Path(nemoguardrails.__file__).parent / "library"

    unmanifested_packages = set()
    for path in library_root.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        if "@action(" not in path.read_text(encoding="utf-8"):
            continue
        package_dir = path.parent
        while package_dir != library_root and not (package_dir / "rail.py").exists():
            package_dir = package_dir.parent
        if package_dir == library_root:
            unmanifested_packages.add(path.relative_to(library_root).parts[0])

    assert unmanifested_packages == set(LEGACY_UNMANIFESTED_LIBRARY_PACKAGES)


@pytest.mark.asyncio
async def test_lazy_action_ref_resolves_and_caches():
    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher._register_action_ref(
        ActionRef(
            name="lazy_test_action",
            target="tests.test_action_dispatcher:_lazy_test_action",
        )
    )

    assert dispatcher.has_registered("lazy_test_action")
    assert dispatcher.is_manifest_action("lazy_test_action")
    assert isinstance(dispatcher._lazy_action_refs["lazy_test_action"], ActionRef)
    assert dispatcher.get_action("lazy_test_action") is _lazy_test_action
    assert dispatcher.is_manifest_action("lazy_test_action")
    assert dispatcher.registered_actions["lazy_test_action"] is _lazy_test_action

    result = await dispatcher.execute_action("lazy_test_action", params={"value": "done"})

    assert result == ("done", "success")


def test_registered_action_override_clears_manifest_ownership():
    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher._register_action_ref(
        ActionRef(
            name="lazy_test_action",
            target="tests.test_action_dispatcher:_lazy_test_action",
        )
    )

    dispatcher.register_action(_lazy_test_action)

    assert not dispatcher.is_manifest_action("lazy_test_action")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action_ref",
    [
        ActionRef(
            name="missing_module_action",
            target="tests.missing_lazy_action_module:action",
        ),
        ActionRef(
            name="missing_attribute_action",
            target="tests.test_action_dispatcher:missing_lazy_action",
        ),
        ActionRef(
            name="mismatched_lazy_action",
            target="tests.test_action_dispatcher:_mismatched_lazy_test_action",
        ),
    ],
    ids=("missing-module", "missing-attribute", "name-mismatch"),
)
async def test_lazy_action_resolution_failures_follow_dispatcher_contract(action_ref):
    """Lazy resolution failures remain contained by dispatcher APIs."""
    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher._register_action_ref(action_ref)

    assert dispatcher.get_action(action_ref.name) is None
    with pytest.raises(KeyError, match=action_ref.name):
        dispatcher.registered_actions[action_ref.name]
    assert await dispatcher.execute_action(action_ref.name, params={}) == (None, "failed")


@pytest.mark.asyncio
async def test_lazy_action_resolution_logs_escape_line_breaks(caplog):
    action_name = "unsafe\r\naction"
    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher._register_action_ref(
        ActionRef(
            name=action_name,
            target="tests.missing_lazy_action_module:action",
        )
    )

    assert dispatcher.get_action(action_name) is None
    assert await dispatcher.execute_action(action_name, params={}) == (None, "failed")

    expected = "Failed to resolve action 'unsafe\\r\\naction'."
    assert caplog.messages == [expected, expected]


def test_registered_actions_view_does_not_import_lazy_actions():
    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher._register_action_ref(
        ActionRef(name="lazy_test_action", target="tests.test_action_dispatcher:_lazy_test_action")
    )
    dispatcher._register_action_ref(ActionRef(name="broken_action", target="tests.missing_lazy_action_module:action"))
    view = dispatcher.registered_actions

    # Membership and iteration expose the full declared namespace.
    assert set(view) == {"lazy_test_action", "broken_action"}
    assert "lazy_test_action" in view and "broken_action" in view
    assert len(view) == 2

    # Materializing the view resolves nothing, so an unresolvable ref cannot
    # raise and no module is imported yet.
    assert dict(view.items()) == {}
    assert tuple(view.values()) == ()

    # Subscripting still resolves a single action and caches it.
    assert view["lazy_test_action"] is _lazy_test_action
    assert dict(view.items()) == {"lazy_test_action": _lazy_test_action}

    # The failure contract for direct access is preserved.
    with pytest.raises(KeyError, match="broken_action"):
        view["broken_action"]


def test_load_actions_from_nonexistent_module():
    """Test loading actions from a non-existent module"""

    dispatcher = ActionDispatcher(load_all_actions=False)
    actions = dispatcher._load_actions_from_module("/nonexistent/path/actions.py")

    assert actions == {}


def test_load_actions_from_invalid_module():
    """Test loading actions from a module with invalid code"""

    # before the fix following exception
    # ValueError: '/var/folders/12/mwcn15vx75l5_63v92hfws4r0000gp/T/tmpzfditoq4/invalid_actions.py'
    # is not in the subpath of 'NeMo-Guardrails' OR one path is relative and the other is absolute.

    with tempfile.TemporaryDirectory() as temp_dir:
        module_path = Path(temp_dir) / "invalid_actions.py"
        with open(module_path, "w") as f:
            f.write("invalid python code")

        dispatcher = ActionDispatcher(load_all_actions=False)
        actions = dispatcher._load_actions_from_module(str(module_path))

        assert actions == {}


def test_load_actions_from_module_logs_invalid_syntax(monkeypatch):
    """Test that invalid action module syntax is logged."""

    with tempfile.TemporaryDirectory() as temp_dir:
        filename = "invalid_actions.py"
        module_path = Path(temp_dir) / filename
        with open(module_path, "w") as f:
            f.write("invalid python code")

        dispatcher = ActionDispatcher(load_all_actions=False)

        mock_logger = MagicMock()
        monkeypatch.setattr("nemoguardrails.actions.action_dispatcher.log", mock_logger)

        actions = dispatcher._load_actions_from_module(str(module_path))

        assert actions == {}
        mock_logger.error.assert_called()

        error_message = mock_logger.error.call_args_list[-1][0][0]
        assert f"Failed to register {filename}" in error_message

        assert "invalid syntax" in error_message

        assert "exception:" in error_message


@pytest.mark.asyncio
async def test_execute_missing_action_raises():
    """Create an action with name but no function to call, check it raises an exception"""

    missing_action_name = "missing_test_action"
    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher.register_action(None, name=missing_action_name)

    with pytest.raises(Exception, match="is not registered."):
        _ = await dispatcher.execute_action(missing_action_name, params={})


@pytest.mark.asyncio
async def test_execute_action_not_callable_raises(caplog):
    """Register a function with a "run" attribute that isn't callable"""

    action_name = "uncallable_test_action"
    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher.register_action({"run": "not callable"}, name=action_name)

    # No Exception is raised, it gets caught and logged out as an error instead
    result = await dispatcher.execute_action(action_name, params={})
    assert result == (None, "failed")
    last_log = caplog.records[-1]
    assert last_log.levelname == "ERROR"
    assert action_name in last_log.message
    assert "Exception" in last_log.message


@pytest.mark.parametrize("async_action", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("chained", [False, True], ids=["message", "chained-cause"])
@pytest.mark.asyncio
async def test_action_failure_logs_names_without_sensitive_values(async_action, chained, caplog):
    private_input = "private checked input"
    private_credential = "private credential sentinel"

    def fail(context, api_key):
        if chained:
            try:
                raise ValueError(context["user_message"])
            except ValueError as cause:
                raise RuntimeError("Action failed") from cause
        raise RuntimeError(f"{context['user_message']}: {api_key}")

    async def fail_async(context, api_key):
        fail(context, api_key)

    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher.register_action(fail_async if async_action else fail, name="failing_action")

    result = await dispatcher.execute_action(
        "failing_action", params={"context": {"user_message": private_input}, "api_key": private_credential}
    )

    assert result == (None, "failed")
    assert private_input not in caplog.text
    assert private_credential not in caplog.text
    assert "failing_action" in caplog.text
    assert "RuntimeError" in caplog.text
    assert "context" in caplog.text
    assert "api_key" in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.asyncio
async def test_execute_action_with_signature():
    """Register a function with a "run" attribute that **is** callable"""

    action_name = "callable_test_action"
    action_return = "The callable test action was just called!"

    class test_class:
        def run(self):
            return action_return

    dispatcher = ActionDispatcher(load_all_actions=False)
    dispatcher.register_action(test_class, name=action_name)

    # No Exception is raised, it gets caught and logged out as an error instead
    result = await dispatcher.execute_action(action_name, params={})
    assert result == (action_return, "success")
