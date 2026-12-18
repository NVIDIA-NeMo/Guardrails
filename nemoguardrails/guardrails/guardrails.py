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

"""Top-level Guardrails interface module.

This module provides a simplified, user-friendly interface for interacting with
NeMo Guardrails. The Guardrails class wraps either IORails or LLMRails (chosen
automatically based on config) and provides a streamlined API for generating
LLM responses with programmable guardrails.
"""

from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, List, Optional, Tuple, Type, Union, cast

from typing_extensions import Self

from nemoguardrails.base_guardrails import BaseGuardrails
from nemoguardrails.colang.v2_x.runtime.flows import State
from nemoguardrails.deprecation import warn_at_caller_outside_package
from nemoguardrails.embeddings.index import EmbeddingsIndex
from nemoguardrails.embeddings.providers.base import EmbeddingModel
from nemoguardrails.guardrails import configure_logging
from nemoguardrails.guardrails.guardrails_types import LLMMessages
from nemoguardrails.guardrails.iorails import REFUSAL_MESSAGE, IORails
from nemoguardrails.logging.explain import ExplainInfo
from nemoguardrails.manifests.local import LocalRailManifests
from nemoguardrails.rails.llm.config import ADDED_BY_LLMRAILS, RailsConfig, _iorails_only_tool_settings
from nemoguardrails.rails.llm.config_hooks import config_py_files
from nemoguardrails.rails.llm.options import GenerationOptions, GenerationResponse, RailsResult, RailType
from nemoguardrails.types import LLMModel, ToolCallChunk, ToolCallDeltaChunk

if TYPE_CHECKING:
    from nemoguardrails.colang.runtime import Runtime
    from nemoguardrails.rails.llm.llmrails import LLMRails


log = logging.getLogger(__name__)

_IGNORED_DIALOG_FLOWS = "Colang flows (define user, define flow)"
_IGNORED_REFUSAL_MESSAGE = "the custom refusal message (define bot refuse to respond)"
_IGNORED_CONFIG_PY = "config.py"


def _warn_about_what_iorails_ignores(config: RailsConfig) -> None:
    """Emit one UserWarning naming the parts of this config that IORails ignores, if there are any."""
    ignored_parts = _parts_iorails_ignores(config)
    if not ignored_parts:
        return
    location = f" ({config.config_path})" if config.config_path else ""
    if ignored_parts == [_IGNORED_CONFIG_PY]:
        guidance = (
            "IORails runs config.py only when a custom rail is selected. "
            "To override a built-in action, call register_action() on the instance."
        )
    else:
        guidance = _how_to_keep_ignored_parts(config)
    warn_at_caller_outside_package(
        f"IORails ignores the following in this config{location}: {', '.join(ignored_parts)}. {guidance}",
        UserWarning,
    )


def _how_to_keep_ignored_parts(config: RailsConfig) -> str:
    # Pointing a config with per-tool rails at LLMRails would trade one silent loss for another.
    if _iorails_only_tool_settings(config):
        return (
            "LLMRails uses all of it but does not run this config's per-tool rails, so no engine runs the whole config."
        )
    if config.selects_local_manifest_rail():
        return "LLMRails requires a Colang flow for each application rail."
    return "Guardrails(config, use_iorails=False) runs the LLMRails engine, which uses all of it."


def _parts_iorails_ignores(config: RailsConfig) -> List[str]:
    ignored_parts = []
    if _has_dialog_flows(config):
        ignored_parts.append(_IGNORED_DIALOG_FLOWS)
    if _has_custom_refusal_message(config):
        ignored_parts.append(_IGNORED_REFUSAL_MESSAGE)
    if not config.iorails_hook_files() and config_py_files(config):
        ignored_parts.append(_IGNORED_CONFIG_PY)
    return ignored_parts


def _has_dialog_flows(config: RailsConfig) -> bool:
    """Whether a Colang 1.0 config has user messages or flows of its own, neither of which IORails runs."""
    # A flow needs no `define user` block to match a user turn; a flow LLMRails appended is not the user's.
    return bool(config.user_messages) or any(not flow.get(ADDED_BY_LLMRAILS) for flow in config.flows)


def _has_custom_refusal_message(config: RailsConfig) -> bool:
    """Whether the config defines its own refusal text, which IORails replaces with REFUSAL_MESSAGE."""
    # LLMRails adds the library's refusal to a config it loads; that one has the same text as REFUSAL_MESSAGE.
    utterances = config.bot_messages.get("refuse to respond")
    return bool(utterances) and utterances != [REFUSAL_MESSAGE]


class Guardrails(BaseGuardrails):
    """Top-level interface for NeMo Guardrails functionality."""

    config: RailsConfig
    verbose: bool
    use_iorails_engine: bool

    def __init__(
        self,
        config: RailsConfig,
        llm: Optional[LLMModel] = None,
        verbose: bool = False,
        *,
        use_iorails: bool = True,  # False -> fall back to LLMRails instead
        require_iorails: bool = False,
    ):
        """Initialize a Guardrails instance.

        When ``use_iorails`` is True, the wrapper attempts to use the IORails engine.
        Caller-supplied models implementing ``LLMModel`` are supported. If the
        config contains flows IORails does not support, the wrapper falls back to
        LLMRails and logs a warning. Set ``require_iorails=True`` to raise a
        ``ValueError`` instead — use this when IORails-only features such as
        OpenTelemetry metrics are required. A config with per-tool rails
        (``rails.tool_call.per_tool`` / ``rails.tool_result.per_tool``) always raises
        instead of falling back, since LLMRails does not run them at all.
        When IORails runs the config, a ``UserWarning`` names the parts of it that IORails ignores:
        Colang flows, a custom refusal message, and unused ``config.py`` hooks.

        ``verbose=True`` also routes this package's logs to stderr through ``configure_logging``;
        without it, handlers, levels and formatting are left to the calling application.
        """

        self.config = config
        self.verbose = verbose

        # configure_logging attaches a handler and stops the package logger propagating, detaching
        # nemoguardrails.guardrails from the handlers the application installed on the root logger.
        if verbose:
            configure_logging(logging.DEBUG)

        if use_iorails:
            selection = IORails._prepare_config(config, llm)
            if not isinstance(selection, str):
                _warn_about_what_iorails_ignores(config)
                self._rails_engine = IORails(config, llm=llm, _plans=selection)
                self.use_iorails_engine = True
            else:
                fallback_reason = selection
                if config.selects_local_manifest_rail():
                    raise ValueError(f"IORails cannot run the configured application rail: {fallback_reason}")
                if config.rails.tool_call.per_tool or config.rails.tool_result.per_tool:
                    raise ValueError(
                        f"IORails cannot be used: {fallback_reason}. Configured per-tool rails "
                        "(rails.tool_call.per_tool / rails.tool_result.per_tool) are IORails-only; "
                        "LLMRails does not run them, so falling back would silently disable them."
                    )
                message = (
                    f"use_iorails=True was requested but IORails cannot be used: {fallback_reason}. "
                    "Falling back to LLMRails; IORails-only features (such as OpenTelemetry "
                    "metrics) will not be available."
                )
                if require_iorails:
                    raise ValueError(message)
                log.warning(message)
                from nemoguardrails.rails.llm.llmrails import LLMRails

                self._rails_engine = LLMRails(config, llm, verbose)
                self.use_iorails_engine = False
        else:
            from nemoguardrails.rails.llm.llmrails import LLMRails

            self._rails_engine = LLMRails(config, llm, verbose)
            self.use_iorails_engine = False

        self._legacy_started = False

    @property
    def rails_engine(self) -> IORails | LLMRails:
        """Get immutable LLMRails object"""
        return self._rails_engine

    @property
    def llm(self) -> Optional[LLMModel]:
        """The configured or caller-supplied main model, before runtime instrumentation."""
        if isinstance(self.rails_engine, IORails):
            return self.rails_engine.engine_registry.main_model

        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails.llm

    @property
    def runtime(self) -> Runtime:
        """The Colang runtime backing the rails engine. Only supported for LLMRails."""
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support runtime attribute access")

        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails.runtime

    @property
    def explain_info(self) -> Optional[ExplainInfo]:
        """Deprecated. Use ``explain()`` instead.

        Direct access can return ``None`` for an uninitialized accumulator;
        ``explain()`` guarantees a non-None ExplainInfo. Only supported for LLMRails.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support explain_info attribute access")

        warnings.warn(
            "Guardrails.explain_info is deprecated and will be removed in the next release. "
            "Use Guardrails.explain() instead, which guarantees a valid ExplainInfo.",
            DeprecationWarning,
            stacklevel=2,
        )
        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails._explain_info

    @explain_info.setter
    def explain_info(self, value: Optional[ExplainInfo]) -> None:
        """Deprecated. Setting ``explain_info`` is no longer supported; use ``explain()`` to read it."""
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support explain_info attribute access")

        warnings.warn(
            "Setting Guardrails.explain_info is deprecated and will be removed in the next release. "
            "explain_info is an internal accumulator; use Guardrails.explain() to read it.",
            DeprecationWarning,
            stacklevel=2,
        )
        llmrails = cast("LLMRails", self.rails_engine)
        llmrails._explain_info = value

    @property
    def passthrough_fn(self) -> Optional[Callable]:
        """The optional passthrough function that bypasses LLM generation.

        Only supported for LLMRails. When set, the rails pipeline calls this
        function instead of the main LLM for generating responses.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support passthrough_fn attribute access")

        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails.passthrough_fn

    @passthrough_fn.setter
    def passthrough_fn(self, fn: Optional[Callable]) -> None:
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support passthrough_fn attribute access")

        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.passthrough_fn = fn

    @property
    def _started(self) -> bool:
        """Read IORails readiness from its owner; retain legacy startup state."""
        if isinstance(self.rails_engine, IORails):
            return self.rails_engine.is_running
        return self._legacy_started

    async def _ensure_started(self) -> None:
        """Lazy initialization: call startup() on first use if not already started."""
        if not self._started:
            await self.startup()

    def generate(
        self,
        prompt: str | None = None,
        messages: LLMMessages | None = None,
        options: Optional[Union[dict, GenerationOptions]] = None,
        **kwargs,
    ) -> Union[str, dict, GenerationResponse, Tuple[dict, dict]]:
        """Generate an LLM response synchronously with guardrails applied.
        Supported in both IORails and LLMRails
        """
        return self.rails_engine.generate(prompt=prompt, messages=messages, options=options, **kwargs)

    async def generate_async(
        self,
        prompt: str | None = None,
        messages: LLMMessages | None = None,
        options: Optional[Union[dict, GenerationOptions]] = None,
        **kwargs,
    ) -> str | dict | GenerationResponse | tuple[dict, dict]:
        """Generate an LLM response asynchronously with guardrails applied.
        Supported by both LLMRails and IORails
        """
        await self._ensure_started()

        return await self.rails_engine.generate_async(prompt=prompt, messages=messages, options=options, **kwargs)

    def stream_async(
        self, prompt: str | None = None, messages: LLMMessages | None = None, **kwargs
    ) -> AsyncIterator[str | dict | ToolCallChunk | ToolCallDeltaChunk]:
        """Generate an LLM response asynchronously with streaming support."""

        # TODO: Move prompt/message normalization into IORails when streaming GenerationOptions added
        stream_messages = IORails._convert_to_messages(prompt, messages)

        async def _with_startup(
            create_iterator: Callable[[], AsyncIterator[str | dict | ToolCallChunk | ToolCallDeltaChunk]],
        ) -> AsyncIterator[str | dict | ToolCallChunk | ToolCallDeltaChunk]:
            iterator = None
            interrupted = False
            try:
                await self._ensure_started()
                iterator = create_iterator()
                async for chunk in iterator:
                    yield chunk
            except BaseException:
                interrupted = True
                raise
            finally:
                close = getattr(iterator, "aclose", None)
                if close is not None:
                    try:
                        await close()
                    except Exception as error:
                        if not interrupted:
                            raise
                        log.warning("Failed to close an interrupted public stream: %s", type(error).__name__)

        if isinstance(self.rails_engine, IORails):
            # IORails.stream_async() only accepts messages, options, include_metadata
            unsupported = set(kwargs) - {"options", "include_metadata"}
            if unsupported:
                log.warning("IORails stream_async: ignoring unsupported kwargs: %s", unsupported)
            iterator = self.rails_engine.stream_async(
                messages=stream_messages,
                options=kwargs.get("options"),
                include_metadata=kwargs.get("include_metadata", False),
            )
            return _with_startup(lambda: iterator)

        llmrails = cast("LLMRails", self.rails_engine)
        return _with_startup(lambda: llmrails.stream_async(messages=stream_messages, **kwargs))

    def explain(self) -> ExplainInfo:
        """Get the latest ExplainInfo object for debugging.
        Only supported for LLMRails
        """

        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support explain()")

        # self.rails_engine must be LLMRails since we raise above if we're using IORails
        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails.explain()

    def update_llm(self, llm: LLMModel) -> None:
        """Replace the main LLM with a new one.
        Only supported for LLMRails; IORails accepts its main model at construction.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support update_llm()")

        # self.rails_engine must be LLMRails since we raise above if we're using IORails
        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.update_llm(llm)

    @property
    def events_history_cache(self) -> dict:
        """Per-session events history cache.

        Used by the server to persist conversation state across requests.
        For LLMRails this is stored by reference; assigning replaces the dict
        object, not its contents.

        IORails is stateless, return empty cache and drop cache-store writes
        """
        if isinstance(self.rails_engine, IORails):
            return {}

        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails.events_history_cache

    @events_history_cache.setter
    def events_history_cache(self, value: dict) -> None:
        if isinstance(self.rails_engine, IORails):
            return

        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.events_history_cache = value

    async def generate_events_async(self, events: List[dict]) -> List[dict]:
        """Generate the next events based on the provided history.
        Only supported for LLMRails.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support generate_events_async()")

        llmrails = cast("LLMRails", self.rails_engine)
        return await llmrails.generate_events_async(events)

    def generate_events(self, events: List[dict]) -> List[dict]:
        """Synchronous version of generate_events_async.
        Only supported for LLMRails.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support generate_events()")

        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails.generate_events(events)

    async def process_events_async(
        self,
        events: List[dict],
        state: Union[Optional[dict], State] = None,
        blocking: bool = False,
    ) -> Tuple[List[dict], Union[dict, State]]:
        """Process a sequence of events in a given state.
        Only supported for LLMRails.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support process_events_async()")

        llmrails = cast("LLMRails", self.rails_engine)
        return await llmrails.process_events_async(events, state, blocking)

    def process_events(
        self,
        events: List[dict],
        state: Union[Optional[dict], State] = None,
        blocking: bool = False,
    ) -> Tuple[List[dict], Union[dict, State]]:
        """Synchronous version of process_events_async.
        Only supported for LLMRails.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support process_events()")

        llmrails = cast("LLMRails", self.rails_engine)
        return llmrails.process_events(events, state, blocking)

    async def check_async(
        self,
        messages: List[dict],
        rail_types: Optional[List[RailType]] = None,
        *,
        tools: Optional[List[dict]] = None,
    ) -> RailsResult:
        """Run rails on messages based on their content (asynchronous).
        Supported by both LLMRails and IORails; tool rail types and ``tools`` by IORails only.
        """
        await self._ensure_started()
        return await self.rails_engine.check_async(messages, rail_types=rail_types, tools=tools)

    def check(
        self,
        messages: List[dict],
        rail_types: Optional[List[RailType]] = None,
        *,
        tools: Optional[List[dict]] = None,
    ) -> RailsResult:
        """Synchronous version of check_async.
        Supported by both LLMRails and IORails; tool rail types and ``tools`` by IORails only.
        """
        return self.rails_engine.check(messages, rail_types=rail_types, tools=tools)

    def register_action(self, action: Callable, name: Optional[str] = None) -> Self:
        """Register a Python action and return the facade for chaining."""
        self.rails_engine.register_action(action, name)
        return self

    def register_action_param(self, name: str, value: Any) -> Self:
        """Register a named action argument and return the facade for chaining."""
        self.rails_engine.register_action_param(name, value)
        return self

    def register_filter(self, filter_fn: Callable, name: Optional[str] = None) -> Self:
        """Register a custom filter for the rails configuration.
        Only supported for LLMRails. Returns self so calls can be chained.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support register_filter()")

        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.register_filter(filter_fn, name)
        return self

    def register_output_parser(self, output_parser: Callable, name: str) -> Self:
        """Register a custom output parser for the rails configuration.
        Only supported for LLMRails. Returns self so calls can be chained.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support register_output_parser()")

        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.register_output_parser(output_parser, name)
        return self

    def register_prompt_context(self, name: str, value_or_fn: Any) -> Self:
        """Register a value to be included in the prompt context.
        Only supported for LLMRails. Returns self so calls can be chained.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support register_prompt_context()")

        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.register_prompt_context(name, value_or_fn)
        return self

    def register_embedding_search_provider(self, name: str, cls: Type[EmbeddingsIndex]) -> Self:
        """Register a new embedding search provider.
        Only supported for LLMRails. Returns self so calls can be chained.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support register_embedding_search_provider()")

        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.register_embedding_search_provider(name, cls)
        return self

    def register_embedding_provider(self, cls: Type[EmbeddingModel], name: Optional[str] = None) -> Self:
        """Register a custom embedding provider.
        Only supported for LLMRails. Returns self so calls can be chained.
        """
        if isinstance(self.rails_engine, IORails):
            raise NotImplementedError("IORails doesn't support register_embedding_provider()")

        llmrails = cast("LLMRails", self.rails_engine)
        llmrails.register_embedding_provider(cls, name)
        return self

    def __getstate__(self):
        """Pickle support: preserve config, verbose, and use_iorails so the rebuilt
        instance lands on the same engine. Purely file-backed application configs are
        reloaded from disk. Embedded registrations and the injected llm are instance-local.
        """
        state = {"verbose": self.verbose, "use_iorails": self.use_iorails_engine}
        if self.config._reload_paths:
            return {**state, "config_paths": self.config._reload_paths}
        local_manifests = self.config.local_rail_manifests
        if local_manifests:
            # Local settings classes are generated from the manifests and cannot be pickled by name.
            config_data = self.config.model_dump(exclude_unset=True, exclude={"flows"})
            config_data["flows"] = self.config.flows
            return {
                **state,
                "config_data": config_data,
                "file_records": local_manifests.file_records,
                "rail_manifests": local_manifests.rail_manifests,
                "config_roots": self.config._config_roots,
            }
        return {**state, "config_snapshot": self.config}

    def __setstate__(self, state):
        """Pickle support: rebuild from config + verbose + use_iorails. Older
        pickles missing these keys default to False/True respectively for
        backwards compatibility.
        """
        if "config_data" in state:
            local_manifests = LocalRailManifests(state["file_records"], state["rail_manifests"])
            config = RailsConfig.parse_object(state["config_data"], local_manifests=local_manifests)
            config._config_roots = state["config_roots"]
        elif "config_paths" in state:
            first, *others = state["config_paths"]
            config = RailsConfig.from_path(first)
            for path in others:
                config += RailsConfig.from_path(path)
        elif "config_snapshot" in state:
            config = state["config_snapshot"]
        elif state["config"].config_path:
            config = RailsConfig.from_path(state["config"].config_path)
        else:
            # Older in-memory pickles contain validated fields but predate the manifest and source metadata.
            saved = state["config"]
            config = RailsConfig.model_construct(_fields_set=saved.model_fields_set, **dict(saved))
        self.__init__(
            config=config,
            verbose=state.get("verbose", False),
            use_iorails=state.get("use_iorails", True),
        )

    async def startup(self) -> None:
        """Lifecycle method to start the rails engine.

        Idempotent: safe to call multiple times.  Also called automatically
        on first ``generate_async()`` if not called explicitly, so callers
        are not required to manage the lifecycle.

        The non-streaming admission queue is owned by ``IORails`` and is
        started/stopped as part of ``IORails.start()`` / ``stop()``.
        """
        if self._started:
            return
        if isinstance(self.rails_engine, IORails):
            await self.rails_engine.start()
        else:
            self._legacy_started = True

    async def shutdown(self) -> None:
        """Lifecycle method to stop the rails engine.

        Idempotent after successful cleanup. Failed or cancelled IORails startup
        and shutdown may retain resources; call again to retry their cleanup.
        """
        if isinstance(self.rails_engine, IORails):
            await self.rails_engine.stop()
        else:
            self._legacy_started = False

    async def __aenter__(self):
        """Async context manager entry."""
        await self.startup()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.shutdown()
