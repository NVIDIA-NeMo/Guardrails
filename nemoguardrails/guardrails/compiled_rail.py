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

"""Manifest-driven rail execution for IORails.

A ``CompiledRail`` is the executable unit behind one configured flow string. It is built
in two steps. At engine construction, the manifest determines which request data the
rail needs. At startup, the registered action or import target supplies the callable.
Each request uses the actions that were bound when the engine admitted it.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

from nemoguardrails.actions.rail_outcome import RailOutcome, TransformTarget, require_rail_outcome
from nemoguardrails.guardrails.guardrails_types import LLMMessages, current_user_turn_index, last_user_content
from nemoguardrails.guardrails.rail_guard import rail_error_outcome
from nemoguardrails.guardrails.telemetry import action_span
from nemoguardrails.guardrails.tool_schema import Tool, ToolResult
from nemoguardrails.llm.prompts import get_prompt
from nemoguardrails.logging.processing_log import processing_log_var
from nemoguardrails.manifests import (
    Binding,
    BindingResource,
    RailDirection,
    RailSurface,
    default_rail_catalog,
    parse_configured_surface,
    resolve_import_ref,
)
from nemoguardrails.types import ToolCall

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

    from nemoguardrails.decisions.model import DecisionModel
    from nemoguardrails.http import HTTPClient
    from nemoguardrails.logging.explain import LLMCallInfo
    from nemoguardrails.manifests import RailCatalog

log = logging.getLogger(__name__)


class RailCompilationError(Exception):
    """A configured flow cannot be turned into an executable rail.

    Raised while compiling, never while serving a request: a rail that fails mid-request
    produces a blocking outcome through ``rail_guard`` instead. The message is user-facing —
    it is why a config is not servable — so name the flow and what is wrong with it.
    """


@dataclass(frozen=True)
class RailDependencies:
    """Runtime collaborators a rail action may declare as parameters.

    Injection is by parameter *name*, matching how the Colang runtimes supply the same
    values to the same actions. An action receives only what its signature declares.
    """

    llms: Mapping[str, Any]
    llm_task_manager: Any
    config: Any
    model_caches: Optional[Mapping[str, Any]] = None
    http_client: Optional["HTTPClient"] = None
    tracer: Optional["Tracer"] = None
    decision_models: Mapping[str, "DecisionModel"] = field(default_factory=dict)


@dataclass(frozen=True)
class RailExecution:
    """One rail run: its engine-neutral verdict, plus every model call the action made.

    The caller converts ``outcome`` into its own result type; ``CompiledRail`` never does.
    """

    outcome: RailOutcome
    llm_calls: tuple["LLMCallInfo", ...] = ()
    action_name: Optional[str] = None


_USER_MESSAGE_EVENT = "UserMessage"
_BOT_UTTERANCE_EVENT = "StartUtteranceBotAction"
_SYSTEM_MESSAGE_EVENT = "SystemMessage"


def _history_before_current_turn(messages: LLMMessages) -> LLMMessages:
    """The turns preceding the one being checked.

    Actions append the checked turn themselves, from their bound ``user_message``, and always
    at the end. So the history stops short of it: emitting it here would hand the model the
    same turn twice, and emitting what follows it — an assistant reply in a ``check()``
    transcript, say — would place a later turn ahead of it and reorder the conversation.
    With no user turn to check, every message is history.
    """
    index = current_user_turn_index(messages)
    return messages if index is None else messages[:index]


def messages_to_events(messages: LLMMessages) -> list[dict[str, Any]]:
    """Convert IORails messages into the event shapes conversation-history actions read.
    Used by actions which are tightly-coupled with colang event definitions for backwards-compatibility.
    """
    events: list[dict[str, Any]] = []
    for message in _history_before_current_turn(messages):
        content = message.get("content")
        if not content:
            continue
        role = message.get("role")
        if role == "user":
            events.append({"type": _USER_MESSAGE_EVENT, "text": content})
        elif role == "assistant":
            events.append({"type": _BOT_UTTERANCE_EVENT, "script": content})
        elif role == "system":
            events.append({"type": _SYSTEM_MESSAGE_EVENT, "content": content})
    return events


def _llm_calls_from(sink: list[dict[str, Any]]) -> tuple["LLMCallInfo", ...]:
    """Pull the LLMCallInfo records out of a processing-log sink."""
    return tuple(entry["data"] for entry in sink if entry.get("type") == "llm_call_info")


@dataclass(frozen=True)
class _BoundParameter:
    """One action parameter and the value the manifest says fills it."""

    action_param: str
    value: Any
    resource: Optional[BindingResource] = None


@dataclass(frozen=True)
class _ContextParameter:
    """One action parameter and the conversation variable that fills it, per request.

    Unlike a literal or a surface parameter this cannot be frozen at compile time: its value
    is the request's own text, so freezing it would pin every later request to the first one.
    """

    action_param: str
    key: str


_CONTEXT_BY_DIRECTION = {
    RailDirection.INPUT: {"user_message"},
    RailDirection.OUTPUT: {"user_message", "bot_message"},
    RailDirection.TOOL_CALL: {"tool_call", "tool_definition"},
    RailDirection.TOOL_RESULT: {"tool_call", "tool_result"},
}
_CONTEXT_KEYS = frozenset().union(*_CONTEXT_BY_DIRECTION.values())


def _request_context(
    messages: LLMMessages,
    bot_response: Optional[str],
    tool_call: Optional[ToolCall] = None,
    tool_result: Optional[ToolResult] = None,
    tool_definition: Optional[Tool] = None,
) -> dict[str, Any]:
    """Build the conversation variables for one request."""
    return {
        "user_message": last_user_content(messages),
        "bot_message": bot_response or "",
        "tool_call": tool_call,
        "tool_result": tool_result,
        "tool_definition": tool_definition,
    }


class CompiledRail:
    """One configured flow, resolved to a library action and ready to run."""

    def __init__(
        self,
        *,
        flow: str,
        surface: RailSurface,
        action: Callable[..., Any],
        bound: tuple[_BoundParameter, ...],
        context_bound: tuple[_ContextParameter, ...],
        deps: RailDependencies,
        accepted: frozenset[str],
        is_application_action: bool = False,
    ) -> None:
        """Store the frozen execution plan. Build through :func:`compile_rail`.

        *accepted* is passed in rather than recomputed, so the set the bindings were validated
        against is by construction the one injection filters on.
        """
        self.flow = flow
        self.surface = surface
        self._action = action
        self._bound = bound
        self._context_bound = context_bound
        self._deps = deps
        self._accepted = accepted
        self._registration_params = accepted.difference(p.action_param for p in (*bound, *context_bound))
        self._is_application_action = is_application_action

    def with_runtime_dependencies(self, deps: RailDependencies) -> "CompiledRail":
        """Return the same execution plan with its runtime collaborators finalized."""
        return CompiledRail(
            flow=self.flow,
            surface=self.surface,
            action=self._action,
            bound=self._bound,
            context_bound=self._context_bound,
            deps=deps,
            accepted=self._accepted,
            is_application_action=self._is_application_action,
        )

    def _bind_application_params(self, params: Mapping[str, Any]) -> None:
        """Freeze application dependencies and validate the complete keyword call before serving."""
        scoped_model = f"{self.surface.action.name}_llm"
        if scoped_model in params:
            params = {**params, "llm": params[scoped_model]}
        self._bound += tuple(_BoundParameter(k, v) for k, v in params.items() if k in self._registration_params)
        try:
            inspect.signature(self._action).bind(**self._call_kwargs([], None))
        except TypeError as exc:
            raise RailCompilationError(f"{self.flow!r} cannot bind action {self.surface.action.name!r}: {exc}") from exc

    def accepts_registered_param(self, name: str, params: Mapping[str, Any]) -> bool:
        scoped_model = f"{self.surface.action.name}_llm"
        if name == "llm" and scoped_model in params:
            return False
        return name in self._registration_params or (name == scoped_model and "llm" in self._registration_params)

    @property
    def surface_name(self) -> str:
        """The manifest surface name, without any ``$param=`` suffix."""
        return self.surface.name

    @property
    def transform_target(self) -> Optional[TransformTarget]:
        """The variable the manifest says this rail may rewrite, which is how it is scheduled."""
        return self.surface.transform_target

    async def run(self, messages: LLMMessages, bot_response: Optional[str] = None) -> RailOutcome:
        """Execute the rail and return its engine-neutral verdict."""
        return (await self.execute(messages, bot_response)).outcome

    async def execute(
        self,
        messages: LLMMessages,
        bot_response: Optional[str] = None,
        tool_call: Optional[ToolCall] = None,
        tool_result: Optional[ToolResult] = None,
        tool_definition: Optional[Tool] = None,
    ) -> RailExecution:
        """Execute the rail, returning its verdict and the model calls it made.

        A fresh ``processing_log_var`` sink is installed around the action, so ``llm_calls``
        holds this rail's calls and only this rail's — live calls, cache hits and jailbreak's
        NIM call all append there, and a rail that reaches no model appends nothing.

        ``tool_call``/``tool_result``/``tool_definition`` are set only for per-tool dispatch;
        every other caller omits them.
        """
        sink: list[dict[str, Any]] = []
        token = processing_log_var.set(sink)
        try:
            action_name = self.surface.action.name if self._is_application_action else None
            with action_span(self._deps.tracer, action_name or self.surface_name) as span:
                try:
                    outcome = require_rail_outcome(
                        await self._invoke(messages, bot_response, tool_call, tool_result, tool_definition)
                    )
                    if any(spec.target != self.transform_target for spec in outcome.transforms):
                        raise ValueError(f"Action {self.surface.action.name!r} returned an undeclared transform target")
                except Exception as exc:
                    outcome = rail_error_outcome(span, self.surface_name, exc)
        finally:
            processing_log_var.reset(token)

        return RailExecution(outcome=outcome, llm_calls=_llm_calls_from(sink), action_name=action_name)

    async def _invoke(
        self,
        messages: LLMMessages,
        bot_response: Optional[str],
        tool_call: Optional[ToolCall] = None,
        tool_result: Optional[ToolResult] = None,
        tool_definition: Optional[Tool] = None,
    ) -> Any:
        """Call the action, awaiting it only if it is asynchronous.

        Two shipped library actions are plain ``def`` (the guardrails_ai validators), so an
        unconditional await would raise TypeError on every request and the fail-closed
        envelope would report a working rail as a block. ``ActionDispatcher`` has always made
        the same allowance for LLMRails.
        """
        result = self._action(**self._call_kwargs(messages, bot_response, tool_call, tool_result, tool_definition))
        return await result if inspect.isawaitable(result) else result

    def _call_kwargs(
        self,
        messages: LLMMessages,
        bot_response: Optional[str],
        tool_call: Optional[ToolCall] = None,
        tool_result: Optional[ToolResult] = None,
        tool_definition: Optional[Tool] = None,
    ) -> dict[str, Any]:
        """Assemble the action's arguments from its declared parameters and the manifest."""
        context = _request_context(messages, bot_response, tool_call, tool_result, tool_definition)
        if self._is_application_action and tool_call is not None:
            # A check may inspect mutable arguments or result blocks. Its edits must stay local to the action.
            context = deepcopy(context)
        kwargs = {name: value for name, value in self._request_dependencies(messages).items() if name in self._accepted}
        for bound in self._bound:
            kwargs[bound.action_param] = bound.value
        for context_bound in self._context_bound:
            kwargs[context_bound.action_param] = context[context_bound.key]
        return kwargs

    def _request_dependencies(self, messages: LLMMessages) -> dict[str, Any]:
        """Every value injectable by parameter name; the caller filters against the signature."""
        return {
            "llms": self._deps.llms,
            "decision_models": self._deps.decision_models,
            "llm": self._deps.llms.get("main"),
            "llm_task_manager": self._deps.llm_task_manager,
            "config": self._deps.config,
            "http_client": self._deps.http_client,
            "model_caches": self._deps.model_caches,
            "events": messages_to_events(messages),
        }


def _accepted_parameters(action: Callable[..., Any]) -> frozenset[str]:
    """Return the parameter names *action* accepts by name.

    ``**kwargs`` is excluded deliberately: a catch-all would otherwise look like a
    parameter called ``kwargs`` and be handed the wrong value.
    """
    parameters = inspect.signature(action).parameters
    return frozenset(
        name
        for name, parameter in parameters.items()
        if parameter.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
    )


def _resolve_surface(flow: str, direction: RailDirection, catalog: "RailCatalog") -> tuple[RailSurface, dict[str, str]]:
    """Find the manifest surface for *flow*, or explain why there is not one."""
    try:
        surface_name, params = parse_configured_surface(flow)
    except ValueError as exc:
        raise RailCompilationError(f"{flow!r} is not a valid flow reference: {exc}") from exc

    surfaces = catalog.surfaces()
    surface = surfaces.get((direction, surface_name))
    if surface is not None:
        return surface, params

    # A surface configured in the wrong section is a likelier mistake than a misspelled name,
    # and the two are indistinguishable from the message alone, so name the sections it does
    # have. Appended rather than raised separately: one refusal, one place to change it.
    available = sorted({key[0].name for key in surfaces if key[1] == surface_name})
    hint = f"; it is available with direction {', '.join(available)}" if available else ""
    raise RailCompilationError(
        f"{flow!r} has no surface named {surface_name!r} with direction {direction.name} in the rail catalog{hint}"
    )


def _binding_source_key(binding: Binding, flow: str) -> str:
    """Return a non-literal binding's source key, or fail compilation naming the parameter."""
    if binding.key is None:
        raise RailCompilationError(
            f"{flow!r} declares a {binding.kind} binding for {binding.action_param!r} with no source key"
        )
    return binding.key


def _frozen_parameters(surface: RailSurface, params: Mapping[str, str], flow: str) -> tuple[_BoundParameter, ...]:
    """Freeze the bindings whose values are known at compile time: literals and $params."""
    bound: list[_BoundParameter] = []
    for binding in surface.bindings:
        if binding.kind == "literal":
            bound.append(_BoundParameter(binding.action_param, binding.value, binding.resource))
            continue

        key = _binding_source_key(binding, flow)
        if binding.kind == "surface_param":
            if key in params:
                bound.append(_BoundParameter(binding.action_param, params[key], binding.resource))
            elif binding.required:
                raise RailCompilationError(f"{flow!r} is missing required parameter ${key}=")
            continue

        if binding.kind != "context":
            raise RailCompilationError(
                f"{flow!r} declares an unsupported {binding.kind!r} binding for {binding.action_param!r}"
            )
    return tuple(bound)


def _context_parameters(surface: RailSurface, flow: str) -> tuple[_ContextParameter, ...]:
    """Plan the bindings filled from the request's own conversation variables.

    A context binding maps one variable onto a specific action parameter, which is not the
    same as injecting the whole ``context`` dict: ``user_message`` reaches an action that
    calls the parameter ``text`` or ``user_prompt``.
    """
    bound: list[_ContextParameter] = []
    for binding in surface.bindings:
        if binding.kind != "context":
            continue
        key = _binding_source_key(binding, flow)
        if not binding.required and key not in _CONTEXT_KEYS:
            continue
        bound.append(_ContextParameter(binding.action_param, key))
    return tuple(bound)


# The conversation variable a rail may rewrite in each direction; retrieval has no home here.
_REWRITABLE_TARGET: dict[RailDirection, TransformTarget] = {
    RailDirection.INPUT: TransformTarget.USER_MESSAGE,
    RailDirection.OUTPUT: TransformTarget.BOT_MESSAGE,
}


def _unapplicable_transform_reason(surface: RailSurface) -> Optional[str]:
    """Report a surface declaring a rewrite IORails has nowhere to put.

    Refuses nothing today: every shipped surface agrees with its direction, and no schema rule
    makes it.
    """
    if surface.transform_target is None:
        return None
    if surface.transform_target is _REWRITABLE_TARGET.get(surface.direction):
        return None
    return f"rewrites {surface.transform_target.value!r}, which a {surface.direction.value} rail cannot apply here"


def _unsupported_context_reason(surface: RailSurface) -> Optional[str]:
    """Report required request data that the engine cannot supply to this direction."""
    required = {
        binding.key
        for binding in surface.bindings
        if binding.kind == "context" and binding.required and binding.key is not None
    }
    unknown = sorted(required - _CONTEXT_KEYS)
    if unknown:
        return f"needs context variable(s) {', '.join(repr(key) for key in unknown)}, which IORails does not supply"
    unavailable = sorted(required - _CONTEXT_BY_DIRECTION.get(surface.direction, _CONTEXT_KEYS))
    if unavailable:
        return f"cannot bind {unavailable[0]!r} on a rail with direction {surface.direction.value!r}"
    return None


def _unsupported_rail_reason(surface: RailSurface) -> Optional[str]:
    """Manually edited blocklist of unsupported rails with reasons why"""

    blocked = {
        # TODO: Github Issue https://github.com/NVIDIA-NeMo/Guardrails/issues/2285
        (RailDirection.INPUT, "jailbreak detection heuristics"): (
            "Conflates dependencies with 'jailbreak detection model', so IORails "
            "cannot tell whether it needs 'torch' and 'transformers' installed"
        ),
    }
    return blocked.get((surface.direction, surface.name))


# Ordered so the cheapest, most structural check reports first. Each entry goes when the work
# lifting its limitation lands, as the blanket transform refusal did.
_SURFACE_SUPPORT_CHECKS: tuple[Callable[[RailSurface], Optional[str]], ...] = (
    _unapplicable_transform_reason,
    _unsupported_context_reason,
    _unsupported_rail_reason,
)


def unsupported_surface_reason(surface: RailSurface) -> Optional[str]:
    """Why manifest-driven execution cannot run *surface*, or None when it can."""
    for check in _SURFACE_SUPPORT_CHECKS:
        reason = check(surface)
        if reason is not None:
            return reason
    return None


def _accepts_arbitrary_keywords(action: Callable[..., Any]) -> bool:
    """Whether *action* has a ``**kwargs`` catch-all, so any keyword can be passed to it."""
    parameters = inspect.signature(action).parameters
    return any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values())


def _reject_unaccepted_bindings(
    surface: RailSurface,
    action: Callable[..., Any],
    bound_params: Sequence[str],
    accepted: frozenset[str],
    flow: str,
) -> None:
    """Fail compilation when the manifest binds a parameter the action cannot be passed.

    Note the asymmetry with injection, which is easy to get wrong. Injection ignores
    ``**kwargs`` because "should this be *offered*?" must come from declared parameters, or a
    catch-all gets handed every dependency. This asks "can this be *passed*?", which a
    catch-all always can — so reusing the injection set here refuses actions that work.
    """
    if _accepts_arbitrary_keywords(action):
        return

    unaccepted = sorted(param for param in bound_params if param not in accepted)
    if not unaccepted:
        return
    raise RailCompilationError(
        f"{flow!r} binds {', '.join(repr(p) for p in unaccepted)}, which action "
        f"{surface.action.name!r} does not accept; it declares {sorted(accepted)}"
    )


def _reject_unconfigured_models(bound: tuple[_BoundParameter, ...], deps: RailDependencies, flow: str) -> None:
    """Fail compilation when a rail names a model type the configuration does not declare.

    Model bindings identify this dependency explicitly. This covers both a configurable
    ``$model=`` and a model type baked into the manifest without coupling compilation to the
    action parameter's name.
    """
    for param in bound:
        if param.resource == "decision_model" and param.value not in deps.decision_models:
            raise RailCompilationError(f"{flow!r} requires a native decision model named {param.value!r}")
    missing = sorted(
        {str(param.value) for param in bound if param.resource == "model" and param.value not in deps.llms}
    )
    if not missing:
        return
    raise RailCompilationError(
        f"{flow!r} needs model type(s) {', '.join(repr(m) for m in missing)}, "
        f"which the configuration does not define; it declares {sorted(deps.llms)}"
    )


def _owning_manifest(surface: RailSurface, catalog: "RailCatalog") -> Optional[Any]:
    """Return the manifest declaring *surface*, or None if the catalog has no owner for it."""
    for manifest in catalog.manifests.values():
        if surface in manifest.surfaces:
            return manifest
    return None


def _is_installed(distribution: str) -> bool:
    """Whether *distribution* is installed, without importing it."""
    try:
        importlib.metadata.distribution(distribution)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _rail_config_section(config: Any, name: str) -> Any:
    """Return ``rails.config.<name>`` from a RailsConfig, or None when it is not configured."""
    rails = getattr(config, "rails", None)
    section = getattr(rails, "config", None) if rails is not None else None
    return getattr(section, name, None)


def _hf_classifier_runs_locally(config: Any, params: Mapping[str, str]) -> bool:
    """Whether the selected classifier runs in-process, per ``backends.get_backend``."""
    classifiers = _rail_config_section(config, "hf_classifier")
    if not classifiers:
        return True
    selected = classifiers.get(params.get("classifier", ""))
    if selected is None:
        return True
    return getattr(selected, "engine", "local") == "local"


def _jailbreak_detection_runs_locally(config: Any, params: Mapping[str, str]) -> bool:
    """Whether jailbreak detection runs in-process, which it does with no endpoint configured."""
    section = _rail_config_section(config, "jailbreak_detection")
    if section is None:
        return True
    return not (getattr(section, "server_endpoint", None) or getattr(section, "nim_base_url", None))


# TODO: replace with a backend selector declared in the manifest (#2279), which would remove
# the per-rail knowledge this table holds.
_LOCAL_BACKEND_CHECKS: dict[str, Callable[[Any, Mapping[str, str]], bool]] = {
    "hf_classifier": _hf_classifier_runs_locally,
    "jailbreak_detection": _jailbreak_detection_runs_locally,
}


def _reject_unknown_surface_parameter(surface: RailSurface, flow: str, params: Mapping[str, str]) -> None:
    """Fail compilation when a flow sets a `$param=` this surface has no binding for, e.g.
    `$argument=` on "tool safety check tool result" or "regex check tool result", neither of which
    has an argument binding to scope.

    `_frozen_parameters` does not catch this: it only checks that a surface's declared
    bindings have their required params present, never that `params` has no extra,
    undeclared keys.

    TODO: scoped to TOOL_CALL/TOOL_RESULT surfaces for now, to restrict the blast radius;
    extend to every direction once confirmed safe there too.
    """
    if surface.direction not in (RailDirection.TOOL_CALL, RailDirection.TOOL_RESULT):
        return

    declared_keys = {binding.key for binding in surface.bindings if binding.kind == "surface_param"}
    unknown_keys = sorted(set(params) - declared_keys)
    if unknown_keys:
        raise RailCompilationError(
            f"{flow!r} sets unsupported parameter(s) {', '.join(f'${k}=' for k in unknown_keys)}"
        )


def _reject_invalid_tool_safety_check_prompt(
    surface: RailSurface,
    catalog: "RailCatalog",
    flow: str,
    deps: RailDependencies,
    params: Mapping[str, str],
) -> None:
    """tool_safety_check only: fail compilation when its resolved task has no prompt, that
    prompt has no output_parser declared, or its output_parser is not registered.

    Called after `_frozen_parameters`, which already rejects a flow missing `$model=` or
    `$variant=`, so `params["model"]` and `params["variant"]` are guaranteed present here.
    """
    manifest = _owning_manifest(surface, catalog)
    # TODO: this name check is a temporary stand-in for a manifest-declared property; other
    # LLM-judged rails (content_safety, self_check) need the same compile-time prompt
    # validation and will be folded into this check. Task name derivation below is also
    # tool_safety_check-specific and will need to be generalized as part of that.
    if manifest is None or manifest.name != "tool_safety_check":
        return

    direction_suffix = "tool_call" if surface.direction is RailDirection.TOOL_CALL else "tool_result"
    task = f"tool_safety_check_{direction_suffix} $model={params['model']} $variant={params['variant']}"
    try:
        prompt = get_prompt(deps.config, task)
    except ValueError as exc:
        raise RailCompilationError(f"{flow!r} has no prompt for task {task!r}: {exc}") from exc

    if prompt.output_parser is None:
        raise RailCompilationError(f"{flow!r} has no output_parser declared for task {task!r}, which is required")

    if prompt.output_parser not in deps.llm_task_manager.output_parsers:
        raise RailCompilationError(
            f"{flow!r} declares output_parser {prompt.output_parser!r} for task {task!r}, which is "
            "not a registered output parser"
        )


def _reject_missing_dependencies(
    surface: RailSurface,
    catalog: "RailCatalog",
    flow: str,
    config: Any,
    params: Mapping[str, str],
) -> None:
    """Fail compilation when a rail's optional dependency is declared but not installed.

    Library actions import their optional dependency lazily, inside the function, as
    ``nemoguardrails/AGENTS.md`` requires. Nothing therefore fails until a request arrives, and
    the fail-closed envelope turns the ImportError into a *block* -- so a config missing an
    extra is indistinguishable, to the caller, from one whose rail genuinely tripped. Refusing
    at compile time reports it once, as the configuration error it is.

    A manifest offering both an in-process and a remote backend is enforced only when the
    configuration selects the in-process one; see ``_LOCAL_BACKEND_CHECKS``.

    Checked by distribution rather than by import, so it costs no import and needs no mapping
    from a package name to a module name -- ``guardrails-ai`` imports as ``guardrails``.
    """
    manifest = _owning_manifest(surface, catalog)
    if manifest is None:
        return

    runs_locally = _LOCAL_BACKEND_CHECKS.get(manifest.name)
    if runs_locally is not None and not runs_locally(config, params):
        return

    missing = sorted(dep for dep in manifest.requirements.optional_dependencies if not _is_installed(dep))
    if not missing:
        return

    extras = manifest.requirements.extras
    hint = f"; install the {extras[0]!r} extra" if extras else ""
    raise RailCompilationError(f"{flow!r} needs {', '.join(missing)}, which the environment does not have{hint}")


def unservable_reason(flow: str, direction: RailDirection, catalog: Optional["RailCatalog"] = None) -> Optional[str]:
    """Why *flow* cannot run under manifest-driven execution, or None when it can."""
    # Stops at the surface-level checks, so it never imports an action module.
    catalog = catalog if catalog is not None else default_rail_catalog()
    try:
        surface, _ = _resolve_surface(flow, direction, catalog)
    except RailCompilationError as exc:
        return str(exc)
    reason = unsupported_surface_reason(surface)
    return f"{flow!r} {reason}" if reason is not None else None


@dataclass(frozen=True)
class RailPlan:
    """A validated manifest surface, ready to bind once the instance has registered its actions."""

    flow: str
    surface: RailSurface
    bound: tuple[_BoundParameter, ...]
    context_bound: tuple[_ContextParameter, ...]
    from_application_manifest: bool

    @property
    def transform_target(self) -> Optional[TransformTarget]:
        return self.surface.transform_target

    def bind(
        self,
        deps: RailDependencies,
        *,
        actions: Optional[Mapping[str, Callable[..., Any]]] = None,
        action_params: Optional[Mapping[str, Any]] = None,
        is_application_action: bool = False,
    ) -> CompiledRail:
        is_application_action = is_application_action or self.from_application_manifest
        flow, surface = self.flow, self.surface
        ref = surface.action
        if actions is not None and ref.name in actions:
            action = actions[ref.name]
            is_application_action = True
        elif ref.target is None:
            raise RailCompilationError(f"{flow!r} requires registered action {ref.name!r}")
        else:
            try:
                action = resolve_import_ref(ref)
            except (ImportError, AttributeError) as exc:
                raise RailCompilationError(
                    f"{flow!r} declares action {ref.name!r}, which cannot be imported: {exc}"
                ) from exc

        if not callable(action):
            raise RailCompilationError(f"{flow!r} resolved action {surface.action.name!r} to a non-callable")

        try:
            accepted = _accepted_parameters(action)
        except (TypeError, ValueError) as exc:
            raise RailCompilationError(f"{flow!r} cannot inspect action {surface.action.name!r}: {exc}") from exc
        _reject_unaccepted_bindings(
            surface,
            action,
            [param.action_param for param in (*self.bound, *self.context_bound)],
            accepted,
            flow,
        )
        compiled = CompiledRail(
            flow=flow,
            surface=surface,
            action=action,
            bound=self.bound,
            context_bound=self.context_bound,
            deps=deps,
            accepted=accepted,
            is_application_action=is_application_action,
        )
        if is_application_action or action_params:
            compiled._bind_application_params(action_params or {})
        return compiled


def prepare_rail(
    flow: str,
    direction: RailDirection,
    deps: RailDependencies,
    catalog: Optional["RailCatalog"] = None,
) -> RailPlan:
    """Check the rail contract without importing a default that the application can override."""
    catalog = catalog if catalog is not None else default_rail_catalog()
    surface, params = _resolve_surface(flow, direction, catalog)
    unsupported = unsupported_surface_reason(surface)
    if unsupported is not None:
        raise RailCompilationError(f"{flow!r} {unsupported}")
    bound = _frozen_parameters(surface, params, flow)
    _reject_unknown_surface_parameter(surface, flow, params)
    _reject_unconfigured_models(bound, deps, flow)
    _reject_missing_dependencies(surface, catalog, flow, deps.config, params)
    _reject_invalid_tool_safety_check_prompt(surface, catalog, flow, deps, params)
    application = getattr(deps.config, "application_rails", None)
    local = (
        application is not None and catalog is application.catalog and (direction, surface.name) in application.surfaces
    )
    return RailPlan(flow, surface, bound, _context_parameters(surface, flow), from_application_manifest=local)


def compile_rail(
    flow: str,
    direction: RailDirection,
    deps: RailDependencies,
    *,
    catalog: Optional["RailCatalog"] = None,
    actions: Optional[Mapping[str, Callable[..., Any]]] = None,
    action_params: Optional[Mapping[str, Any]] = None,
) -> CompiledRail:
    """Prepare and immediately bind a rail for callers with all dependencies available."""
    return prepare_rail(flow, direction, deps, catalog).bind(
        deps,
        actions=actions,
        action_params=action_params,
        is_application_action=action_params is not None,
    )
