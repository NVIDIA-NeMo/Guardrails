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

"""Application-facing declarations for custom Python rails."""

from collections.abc import Mapping
from typing import Literal

from nemoguardrails.actions.rail_outcome import TransformTarget
from nemoguardrails.manifests.manifest import (
    ActionRef,
    Binding,
    RailActions,
    RailDirection,
    RailManifest,
    RailSpec,
    RailSurface,
)
from nemoguardrails.manifests.surface_reference import parse_configured_surface


def _manifest(
    direction: RailDirection,
    name: str,
    action: str | None,
    bindings: Mapping[str, str],
    target: str | None,
    transform_target: str | None = None,
) -> RailManifest:
    surface_name, params = parse_configured_surface(name)
    if params or surface_name != name:
        raise ValueError("A rail name must have no surrounding whitespace or flow parameters.")
    ref = ActionRef(name=name if action is None else action, target=target)
    surface = RailSurface(
        name=name,
        direction=direction,
        action=ref,
        bindings=tuple(Binding.context(param, key) for param, key in bindings.items()),
        transform_target=TransformTarget(transform_target) if transform_target is not None else None,
    )
    return RailManifest(name=name, spec=RailSpec(actions=RailActions(refs=(ref,)), surfaces=(surface,)))


class Rail:
    """Declare a custom rail for a configuration directory or the rail_manifests argument.

    Use name in the guardrails configuration. The action name defaults to the
    exact rail name. Set action when the registered name differs.
    An optional target supplies an importable default in module:function form.
    Explicit bindings replace the default and map action parameters to request variables.
    """

    @staticmethod
    def input(
        name: str,
        *,
        action: str | None = None,
        bindings: Mapping[str, str] | None = None,
        target: str | None = None,
        transform_target: Literal["user_message"] | None = None,
    ) -> RailManifest:
        """Pass the user message as user_message. Set transform_target to allow rewriting it."""
        if bindings is None:
            bindings = {"user_message": "user_message"}
        return _manifest(RailDirection.INPUT, name, action, bindings, target, transform_target)

    @staticmethod
    def output(
        name: str,
        *,
        action: str | None = None,
        bindings: Mapping[str, str] | None = None,
        target: str | None = None,
        transform_target: Literal["bot_message"] | None = None,
    ) -> RailManifest:
        """Pass the assistant response as bot_message. Set transform_target to allow rewriting it."""
        if bindings is None:
            bindings = {"bot_message": "bot_message"}
        return _manifest(RailDirection.OUTPUT, name, action, bindings, target, transform_target)

    @staticmethod
    def tool_call(
        name: str,
        *,
        action: str | None = None,
        bindings: Mapping[str, str] | None = None,
        target: str | None = None,
    ) -> RailManifest:
        """Pass the proposed call as tool_call for a named tool."""
        if bindings is None:
            bindings = {"tool_call": "tool_call"}
        return _manifest(RailDirection.TOOL_CALL, name, action, bindings, target)

    @staticmethod
    def tool_result(
        name: str,
        *,
        action: str | None = None,
        bindings: Mapping[str, str] | None = None,
        target: str | None = None,
    ) -> RailManifest:
        """Pass the returned result as tool_result for a named tool."""
        if bindings is None:
            bindings = {"tool_result": "tool_result"}
        return _manifest(RailDirection.TOOL_RESULT, name, action, bindings, target)
