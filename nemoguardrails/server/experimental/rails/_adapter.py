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

"""Adapt Guardrails execution to the proxy content-checking boundary."""

from typing import Any, Protocol

from nemoguardrails import RailsConfig
from nemoguardrails.rails.llm.options import RailsResult, RailStatus, RailType
from nemoguardrails.server.experimental._content_checker import (
    ContentAllowed,
    ContentBlocked,
    ContentCheckDecision,
    ContentCheckFailed,
    InspectionPolicy,
    OutputContextRequirement,
    StreamBufferingPolicy,
    UnsupportedContentCheckerConfiguration,
    validate_output_context,
)
from nemoguardrails.server.experimental.provider.inspection import (
    CheckKind,
    InspectionCheck,
    InspectionMessage,
)

_RAIL_TYPES = {
    CheckKind.INPUT_TEXT: RailType.INPUT,
    CheckKind.OUTPUT_TEXT: RailType.OUTPUT,
}


class _Guardrails(Protocol):
    config: RailsConfig

    async def check_async(
        self,
        messages: list[dict[str, Any]],
        rail_types: list[RailType] | None = None,
    ) -> RailsResult: ...

    async def shutdown(self) -> None: ...


def _rail_is_configured(rails: _Guardrails, rail_type: RailType) -> bool:
    rail_config = getattr(rails.config.rails, rail_type.value, None)
    flows = getattr(rail_config, "flows", None)
    return True if flows is None else bool(flows)


def _decision(result: RailsResult) -> ContentCheckDecision:
    if result.status == RailStatus.BLOCKED:
        return ContentBlocked(message=result.content, rule=result.rail)
    if result.status == RailStatus.MODIFIED:
        return ContentAllowed(replacement=result.content)
    return ContentAllowed()


class GuardrailsChecker:
    """Adapt explicit inspection subjects to library checks."""

    def __init__(self, rails: _Guardrails):
        self._rails = rails

    def inspection_policy(self) -> InspectionPolicy:
        rail_config = self._rails.config.rails
        unsupported = [
            rail_type
            for rail_type in ("retrieval", "tool_call", "tool_result")
            if getattr(getattr(rail_config, rail_type, None), "flows", None)
            or any(getattr(getattr(rail_config, rail_type, None), "per_tool", {}).values())
        ]
        if unsupported:
            raise UnsupportedContentCheckerConfiguration(
                f"These configured rail types are not supported by this reference path: {unsupported}."
            )

        inspect_input = _rail_is_configured(self._rails, RailType.INPUT)
        inspect_output = _rail_is_configured(self._rails, RailType.OUTPUT)
        stream_buffering = None
        if inspect_output:
            streaming = self._rails.config.rails.output.streaming
            if streaming.enabled:
                stream_buffering = StreamBufferingPolicy(
                    chunk_size=streaming.chunk_size,
                    context_size=streaming.context_size,
                    release_before_check=streaming.stream_first,
                )
        checks = set()
        if inspect_input:
            checks.add(CheckKind.INPUT_TEXT)
        if inspect_output:
            checks.add(CheckKind.OUTPUT_TEXT)
        return InspectionPolicy(
            frozenset(checks),
            stream_buffering,
            OutputContextRequirement.USER_TEXT if inspect_output else OutputContextRequirement.NONE,
        )

    async def inspect(self, check: InspectionCheck) -> ContentCheckDecision:
        try:
            if check.kind == CheckKind.OUTPUT_TEXT:
                validate_output_context(OutputContextRequirement.USER_TEXT, check.context)
            context = check.context.messages if check.context is not None else ()
            end = max(check.subject.message_indices) + 1
            messages = [self._inspection_message(message) for message in (*context, *check.view.messages[:end])]
            result = await self._rails.check_async(messages, rail_types=[_RAIL_TYPES[check.kind]])
            return _decision(result)
        except Exception as error:
            return ContentCheckFailed(f"The {check.kind.value} Guardrails check failed.", error)

    @staticmethod
    def _inspection_message(message: InspectionMessage) -> dict[str, Any]:
        return {"role": message.role, "content": message.content}

    async def close(self) -> None:
        await self._rails.shutdown()
