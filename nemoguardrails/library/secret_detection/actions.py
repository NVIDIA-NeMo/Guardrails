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

import json
import logging
from dataclasses import dataclass
from typing import List, Optional

from nemoguardrails import RailsConfig
from nemoguardrails.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome, TransformTarget
from nemoguardrails.guardrails.tool_schema import Tool, ToolResult, scope_arguments, tool_call_validation
from nemoguardrails.library.secret_detection.rail_config import SecretDetectionOptions
from nemoguardrails.types import ToolCall

log = logging.getLogger(__name__)

_TRANSFORM_TARGET_BY_SOURCE = {
    "input": TransformTarget.USER_MESSAGE,
    "output": TransformTarget.BOT_MESSAGE,
    "retrieval": TransformTarget.RELEVANT_CHUNKS,
}


@dataclass(frozen=True)
class _SecretMatch:
    start: int
    end: int
    secret_type: str


def _is_allowlisted(matched_text: str, options: SecretDetectionOptions) -> bool:
    """Return True if *matched_text* matches any configured allowlist pattern."""
    return any(pattern.search(matched_text) for pattern in options.compiled_allowlist)


def _find_secret_matches(text: str, options: SecretDetectionOptions) -> List[_SecretMatch]:
    """Find non-overlapping secret spans in *text*, preserving earlier/more-specific detectors."""
    if not text or not options.compiled_detectors:
        return []

    raw_matches: List[_SecretMatch] = []
    for priority, (secret_type, pattern) in enumerate(options.compiled_detectors):
        del priority
        for match in pattern.finditer(text):
            start, end = match.span()
            if start == end:
                continue
            if _is_allowlisted(match.group(0), options):
                continue
            raw_matches.append(_SecretMatch(start=start, end=end, secret_type=secret_type))

    if not raw_matches:
        return []

    # Sort by start offset, then longer span first so more-specific matches win overlaps.
    raw_matches.sort(key=lambda m: (m.start, -(m.end - m.start)))
    merged: List[_SecretMatch] = []
    for candidate in raw_matches:
        if merged and candidate.start < merged[-1].end:
            continue
        merged.append(candidate)
    return merged


def _redact_matches(text: str, matches: List[_SecretMatch], placeholder_template: str) -> str:
    """Replace matched secret spans in *text* with formatted redaction placeholders."""
    if not matches:
        return text

    parts: List[str] = []
    cursor = 0
    for match in matches:
        parts.append(text[cursor : match.start])
        parts.append(placeholder_template.format(type=match.secret_type))
        cursor = match.end
    parts.append(text[cursor:])
    return "".join(parts)


def _detection_metadata(source: str, matches: List[_SecretMatch]) -> dict:
    """Build CWE-532-safe metadata naming only secret categories and counts, never raw values."""
    detected_types = list(dict.fromkeys(match.secret_type for match in matches))
    return {
        "source": source,
        "detections": detected_types,
        "count": len(matches),
    }


def _options_for_source(config: RailsConfig, source: str) -> SecretDetectionOptions:
    secret_config = config.rails.config.secret_detection
    if secret_config is None:
        return SecretDetectionOptions()
    options = getattr(secret_config, source, None)
    return options if options is not None else SecretDetectionOptions()


def _options_for_tool(config: RailsConfig, source: str, tool_name: str) -> Optional[SecretDetectionOptions]:
    secret_config = config.rails.config.secret_detection
    if secret_config is None:
        return SecretDetectionOptions()
    per_tool: dict[str, SecretDetectionOptions] = getattr(secret_config, source)
    # If the user configured per-tool entries, check only configured tools unless none are listed.
    if not per_tool:
        return SecretDetectionOptions()
    return per_tool.get(tool_name)


@action(is_system_action=True)
async def detect_secrets(
    source: str,
    text: str,
    config: RailsConfig,
    **kwargs,
) -> RailOutcome:
    """Detect credentials, API keys, tokens, and private keys in *text* and block on match.

    Args:
        source: One of ``"input"``, ``"output"``, or ``"retrieval"``.
        text: The text to inspect.
        config: The rails configuration object.

    Returns:
        ``RailOutcome.block`` with secret category metadata if any secret is detected,
        otherwise ``RailOutcome.allow``.
    """
    if source not in _TRANSFORM_TARGET_BY_SOURCE:
        raise ValueError("source must be one of 'input', 'output', or 'retrieval'")

    options = _options_for_source(config, source)
    matches = _find_secret_matches(text, options)
    metadata = _detection_metadata(source, matches)
    if matches:
        log.info("Secret detected on %s: types=%s count=%d", source, metadata["detections"], len(matches))
        return RailOutcome.block(metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


@action(is_system_action=True)
async def mask_secrets(
    source: str,
    text: str,
    config: RailsConfig,
    **kwargs,
) -> RailOutcome:
    """Detect and redact credentials, API keys, tokens, and private keys in *text*.

    Args:
        source: One of ``"input"``, ``"output"``, or ``"retrieval"``.
        text: The text to inspect and redact.
        config: The rails configuration object.

    Returns:
        ``RailOutcome.transform`` with the redacted text if any secret was masked,
        otherwise ``RailOutcome.allow``.
    """
    if source not in _TRANSFORM_TARGET_BY_SOURCE:
        raise ValueError("source must be one of 'input', 'output', or 'retrieval'")

    options = _options_for_source(config, source)
    matches = _find_secret_matches(text, options)
    metadata = _detection_metadata(source, matches)
    if not matches:
        return RailOutcome.allow(metadata=metadata)

    masked_text = _redact_matches(text, matches, options.redact_placeholder)
    if masked_text == text:
        return RailOutcome.allow(metadata=metadata)

    log.info("Masked secrets on %s: types=%s count=%d", source, metadata["detections"], len(matches))
    return RailOutcome.transform([(_TRANSFORM_TARGET_BY_SOURCE[source], masked_text)], metadata=metadata)


@action(is_system_action=True)
@tool_call_validation
async def detect_tool_call_secrets(
    source: str,
    tool_call: ToolCall,
    tool_definition: Optional[Tool],
    config: RailsConfig,
    argument_name: Optional[str] = None,
    **kwargs,
) -> RailOutcome:
    """Detect credentials and API keys in a tool call's arguments.

    Args:
        source: Fixed per surface, always ``"tool_call"``.
        tool_call: The tool call to inspect.
        tool_definition: The declared tool definition (used by ``@tool_call_validation``).
        config: The rails configuration object.
        argument_name: Optional single argument name from ``$argument=`` on the flow.
    """
    if source != "tool_call":
        raise ValueError("source must be 'tool_call'")

    tool_name = tool_call.function.name or tool_call.type
    options = _options_for_tool(config, source, tool_name)
    if options is None:
        return RailOutcome.allow(metadata={"source": source, "detections": [], "count": 0})

    text = json.dumps(scope_arguments(tool_call.function.arguments, argument_name))
    matches = _find_secret_matches(text, options)
    metadata = _detection_metadata(source, matches)
    if matches:
        log.info(
            "Secret detected on %s (%s): types=%s count=%d", source, tool_name, metadata["detections"], len(matches)
        )
        return RailOutcome.block(metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


@action(is_system_action=True)
async def detect_tool_result_secrets(
    source: str,
    tool_call: ToolCall,
    tool_result: ToolResult,
    config: RailsConfig,
    **kwargs,
) -> RailOutcome:
    """Detect credentials and API keys in a tool result's content.

    Args:
        source: Fixed per surface, always ``"tool_result"``.
        tool_call: The prior tool call this result answers.
        tool_result: The tool result to inspect.
        config: The rails configuration object.
    """
    if source != "tool_result":
        raise ValueError("source must be 'tool_result'")

    tool_name = tool_call.function.name or tool_call.type
    options = _options_for_tool(config, source, tool_name)
    if options is None:
        return RailOutcome.allow(metadata={"source": source, "detections": [], "count": 0})

    content = tool_result.content
    text = content if isinstance(content, str) else json.dumps(content)
    matches = _find_secret_matches(text, options)
    metadata = _detection_metadata(source, matches)
    if matches:
        log.info(
            "Secret detected on %s (%s): types=%s count=%d", source, tool_name, metadata["detections"], len(matches)
        )
        return RailOutcome.block(metadata=metadata)
    return RailOutcome.allow(metadata=metadata)
