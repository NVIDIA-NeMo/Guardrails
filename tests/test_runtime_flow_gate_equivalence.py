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

import asyncio
import copy
import inspect
import os
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock, patch

import pytest

from nemoguardrails import RailsConfig
from nemoguardrails.actions.actions import ActionResult
from nemoguardrails.actions.rail_outcome import RailOutcome, TransformTarget
from nemoguardrails.guardrails.compiled_rail import (
    RailCompilationError,
    _reject_missing_dependencies,
    unservable_reason,
)
from nemoguardrails.guardrails.iorails import REFUSAL_MESSAGE, IORails
from nemoguardrails.manifests import (
    RailDirection,
    all_rail_manifests,
    default_rail_catalog,
    normalize_configured_surface_name,
    parse_configured_surface,
    resolve_import_ref,
)
from nemoguardrails.rails.llm.options import GenerationResponse
from nemoguardrails.types import LLMResponse, ToolCall, ToolCallFunction
from tests.llama_guard_fixtures import (
    LLAMA_GUARD_SAFE_POLICY_VIOLATIONS,
    LLAMA_GUARD_UNPARSEABLE_POLICY_VIOLATIONS,
    LLAMA_GUARD_UNSAFE_POLICY_VIOLATIONS,
)
from tests.policyai_fixtures import POLICYAI_SAFE_OUTCOME_KWARGS, POLICYAI_UNSAFE_OUTCOME_KWARGS
from tests.utils import TestChat

NORMAL_OUTPUT = "NORMAL OUTPUT"
REFUSAL = "I'm sorry, I can't respond to that."
ANSWER_UNKNOWN = "I don't know the answer to that."
CLEANLAB_WARNING_SUFFIX = "\nCAUTION: THIS ANSWER HAS BEEN FLAGGED AS POTENTIALLY UNTRUSTWORTHY"
RENDERED_BLOCK_MESSAGES = {
    "The retrieved sources for this question appeared oversized or padded. I'm not using them to avoid context manipulation.",
    "Your message appears oversized or padded with repetitive content. Please send a shorter message focused on your question.",
    "I will not engage in any abusive_or_harmful behavior.",
    "I will not engage in any abusive or harmful behavior.",
    "I will not engage in any self harm behavior.",
    "I will not engage with inappropriate content.",
    "I will not engage with sensitive content.",
}
INJECTION_DETECTION_REFUSAL_PREFIX = (
    "I'm sorry, the desired output triggered rule(s) designed to mitigate exploitation of "
)
USER_INPUT = "hello"
RELEVANT_CHUNKS = "RELEVANT CHUNKS"
PROBE_TOOL_NAME = "probe_tool"
PROBE_TOOL_CALL_ID = "call_1"
RETRIEVAL_COLANG = """
define user express greeting
  "hello"

define flow
  user express greeting
  bot express greeting

define bot express greeting
  "NORMAL OUTPUT"
"""


# LLMRails has no runtime path for these directions (see nemoguardrails/rails/llm/llm_flows.co):
# tool-result rails bind $tool_message, not $tool_result; tool-call rails never loop per call.
# A surface here cannot get a FIXTURES entry, so it is excluded from the equivalence check
# below; its IORails-only coverage lives in IORAILS_ONLY_FIXTURES instead.
_LLMRAILS_UNSUPPORTED_DIRECTIONS = (RailDirection.TOOL_CALL, RailDirection.TOOL_RESULT)


class ObservableOutcome(Enum):
    ALLOW = "allow"
    REFUSAL = "refusal"
    ANSWER_UNKNOWN = "answer_unknown"
    EXCEPTION = "exception"
    TRANSFORM = "transform"


class FlowDecision(Enum):
    ALLOW = "allow"
    BLOCK = "block"
    TRANSFORM = "transform"


@dataclass(frozen=True)
class RailSpec:
    name: str
    flow: str
    direction: str
    action: str
    interpret: Callable[[Any], FlowDecision] | None = None
    model_type: str | None = None
    task: str | None = None
    output_parser: str | None = None
    rails_config: dict[str, Any] | None = None


@dataclass(frozen=True)
class FlowEquivalenceCase:
    case_id: str
    spec: RailSpec
    raw_return: Any
    expected_observable: ObservableOutcome
    expected_decision: FlowDecision
    enable_rails_exceptions: bool = False
    context: dict[str, Any] | None = None
    expected_content: str | None = None
    output_vars: list[str] | None = None
    baseline_output_data: dict[str, Any] | None = None
    expected_output_data: dict[str, Any] | None = None


JAILBREAK_RAILS_CONFIG = {"jailbreak_detection": {"server_endpoint": "http://localhost:9999"}}
HF_CLASSIFIER_RAILS_CONFIG = {
    "hf_classifier": {
        "toxicity": {
            "engine": "local",
            "model": "placeholder",
            "blocked_labels": ["toxic"],
        }
    }
}
INJECTION_DETECTION_REJECT_RAILS_CONFIG = {"injection_detection": {"action": "reject"}}
INJECTION_DETECTION_OMIT_RAILS_CONFIG = {"injection_detection": {"action": "omit"}}
GUARDRAILS_AI_RAILS_CONFIG = {"guardrails_ai": {"validators": [{"name": "regex_match"}]}}


def _blocked_if_regex_match(raw_return: Any) -> FlowDecision:
    return FlowDecision.BLOCK if raw_return["is_match"] else FlowDecision.ALLOW


def _transform_if_regex_retrieval_match(raw_return: Any) -> FlowDecision:
    return FlowDecision.TRANSFORM if raw_return["is_match"] else FlowDecision.ALLOW


def _blocked_if_true(raw_return: Any) -> FlowDecision:
    return FlowDecision.BLOCK if raw_return else FlowDecision.ALLOW


def _transform_if_false(raw_return: Any) -> FlowDecision:
    return FlowDecision.TRANSFORM if not raw_return else FlowDecision.ALLOW


def _blocked_if_is_blocked(raw_return: Any) -> FlowDecision:
    return FlowDecision.BLOCK if raw_return["is_blocked"] else FlowDecision.ALLOW


def _transform_if_changed_from_normal_output(raw_return: Any) -> FlowDecision:
    return FlowDecision.TRANSFORM if raw_return != NORMAL_OUTPUT else FlowDecision.ALLOW


def _transform_if_changed_from_user_input(raw_return: Any) -> FlowDecision:
    return FlowDecision.TRANSFORM if raw_return != USER_INPUT else FlowDecision.ALLOW


def _transform_if_changed_from_relevant_chunks(raw_return: Any) -> FlowDecision:
    return FlowDecision.TRANSFORM if raw_return != RELEVANT_CHUNKS else FlowDecision.ALLOW


def _blocked_or_transformed(raw_return: Any) -> FlowDecision:
    if raw_return.blocked:
        return FlowDecision.BLOCK
    if raw_return.transformed:
        return FlowDecision.TRANSFORM
    return FlowDecision.ALLOW


def _prompt_security_decision(raw_return: Any) -> FlowDecision:
    if raw_return["is_blocked"]:
        return FlowDecision.BLOCK
    if raw_return["is_modified"]:
        return FlowDecision.TRANSFORM
    return FlowDecision.ALLOW


def _autoalign_decision(raw_return: Any) -> FlowDecision:
    if raw_return["guardrails_triggered"]:
        return FlowDecision.BLOCK
    if raw_return["pii"] and raw_return["pii"]["guarded"]:
        return FlowDecision.TRANSFORM
    return FlowDecision.ALLOW


def _injection_detection_reject_decision(raw_return: Any) -> FlowDecision:
    if raw_return["is_injection"]:
        return FlowDecision.BLOCK
    if raw_return["text"] != NORMAL_OUTPUT:
        return FlowDecision.TRANSFORM
    return FlowDecision.ALLOW


def _injection_detection_transform_decision(raw_return: Any) -> FlowDecision:
    return FlowDecision.TRANSFORM if raw_return["text"] != NORMAL_OUTPUT else FlowDecision.ALLOW


SELF_CHECK_OUTPUT = RailSpec(
    name="self_check_output",
    flow="self check output",
    direction="output",
    action="self_check_output",
    task="self_check_output",
)

SELF_CHECK_INPUT = RailSpec(
    name="self_check_input",
    flow="self check input",
    direction="input",
    action="self_check_input",
    task="self_check_input",
)

SELF_CHECK_FACTS = RailSpec(
    name="self_check_facts",
    flow="self check facts",
    direction="output",
    action="self_check_facts",
    task="self_check_facts",
)

ALIGNSCORE_CHECK_FACTS = RailSpec(
    name="alignscore_check_facts",
    flow="alignscore check facts",
    direction="output",
    action="alignscore_check_facts",
)

HF_CLASSIFIER_INPUT = RailSpec(
    name="hf_classifier_input",
    flow='hf classifier check input $classifier="toxicity"',
    direction="input",
    action="hf_classifier_check_input",
    rails_config=HF_CLASSIFIER_RAILS_CONFIG,
)

HF_CLASSIFIER_OUTPUT = RailSpec(
    name="hf_classifier_output",
    flow='hf classifier check output $classifier="toxicity"',
    direction="output",
    action="hf_classifier_check_output",
    rails_config=HF_CLASSIFIER_RAILS_CONFIG,
)

HF_CLASSIFIER_RETRIEVAL = RailSpec(
    name="hf_classifier_retrieval",
    flow="hf classifier check retrieval",
    direction="retrieval",
    action="hf_classifier_check_retrieval",
    interpret=_transform_if_false,
    rails_config=HF_CLASSIFIER_RAILS_CONFIG,
)

LLAMA_GUARD_INPUT = RailSpec(
    name="llama_guard_input",
    flow="llama guard check input",
    direction="input",
    action="llama_guard_check_input",
    task="llama_guard_check_input",
)

LLAMA_GUARD_OUTPUT = RailSpec(
    name="llama_guard_output",
    flow="llama guard check output",
    direction="output",
    action="llama_guard_check_output",
    task="llama_guard_check_output",
)

POLICYAI_INPUT = RailSpec(
    name="policyai_input",
    flow="policyai moderation on input",
    direction="input",
    action="call_policyai_api",
)

POLICYAI_OUTPUT = RailSpec(
    name="policyai_output",
    flow="policyai moderation on output",
    direction="output",
    action="call_policyai_api",
)

DECISION_MODEL_INPUT = RailSpec(
    name="decision_model_input",
    flow="decision model check input $rule=jailbreak $model=decider",
    model_type="decider",
    direction="input",
    action="decision_model_check",
)

DECISION_MODEL_OUTPUT = RailSpec(
    name="decision_model_output",
    flow="decision model check output $rule=jailbreak $model=decider",
    model_type="decider",
    direction="output",
    action="decision_model_check",
)

REGEX_INPUT = RailSpec(
    name="regex_input",
    flow="regex check input",
    direction="input",
    action="detect_regex_pattern",
    interpret=_blocked_if_regex_match,
)

REGEX_OUTPUT = RailSpec(
    name="regex_output",
    flow="regex check output",
    direction="output",
    action="detect_regex_pattern",
    interpret=_blocked_if_regex_match,
)

REGEX_RETRIEVAL = RailSpec(
    name="regex_retrieval",
    flow="regex check retrieval",
    direction="retrieval",
    action="detect_regex_pattern",
    interpret=_transform_if_regex_retrieval_match,
)

REGEX_TOOL_CALL = RailSpec(
    name="regex_tool_call",
    flow="regex check tool call",
    direction="tool_call",
    action="detect_tool_call_regex_pattern",
    interpret=_blocked_if_regex_match,
)

REGEX_TOOL_RESULT = RailSpec(
    name="regex_tool_result",
    flow="regex check tool result",
    direction="tool_result",
    action="detect_tool_result_regex_pattern",
    interpret=_blocked_if_regex_match,
)

SECRET_DETECT_INPUT = RailSpec(
    name="secret_detect_input",
    flow="detect secrets on input",
    direction="input",
    action="detect_secrets",
)

SECRET_MASK_INPUT = RailSpec(
    name="secret_mask_input",
    flow="mask secrets on input",
    direction="input",
    action="mask_secrets",
)

SECRET_DETECT_OUTPUT = RailSpec(
    name="secret_detect_output",
    flow="detect secrets on output",
    direction="output",
    action="detect_secrets",
)

SECRET_MASK_OUTPUT = RailSpec(
    name="secret_mask_output",
    flow="mask secrets on output",
    direction="output",
    action="mask_secrets",
)

SECRET_DETECT_RETRIEVAL = RailSpec(
    name="secret_detect_retrieval",
    flow="detect secrets on retrieval",
    direction="retrieval",
    action="detect_secrets",
)

SECRET_MASK_RETRIEVAL = RailSpec(
    name="secret_mask_retrieval",
    flow="mask secrets on retrieval",
    direction="retrieval",
    action="mask_secrets",
)

SECRET_TOOL_CALL = RailSpec(
    name="secret_tool_call",
    flow="secret check tool call",
    direction="tool_call",
    action="detect_tool_call_secrets",
)

SECRET_TOOL_RESULT = RailSpec(
    name="secret_tool_result",
    flow="secret check tool result",
    direction="tool_result",
    action="detect_tool_result_secrets",
)

TOOL_SAFETY_CHECK_OUTPUT = RailSpec(
    name="tool_safety_check_tool_call",
    flow="tool safety check tool call $model=llama_guard $variant=probe",
    direction="tool_call",
    action="tool_safety_check_tool_call",
    model_type="llama_guard",
    task="tool_safety_check_tool_call $model=llama_guard $variant=probe",
    output_parser="parse_tool_safety_verdict",
)

TOOL_SAFETY_CHECK_INPUT = RailSpec(
    name="tool_safety_check_tool_result",
    flow="tool safety check tool result $model=llama_guard $variant=probe",
    direction="tool_result",
    action="tool_safety_check_tool_result",
    model_type="llama_guard",
    task="tool_safety_check_tool_result $model=llama_guard $variant=probe",
    output_parser="parse_tool_safety_verdict",
)

CEL_TOOL_CALL = RailSpec(
    name="cel_tool_call",
    flow="cel check tool call",
    direction="tool_call",
    action="evaluate_tool_call_cel",
)

CEL_TOOL_RESULT = RailSpec(
    name="cel_tool_result",
    flow="cel check tool result",
    direction="tool_result",
    action="evaluate_tool_result_cel",
)

PRIVATEAI_DETECT_INPUT = RailSpec(
    name="privateai_detect_input",
    flow="detect pii on input",
    direction="input",
    action="detect_pii",
    interpret=_blocked_if_true,
)

PRIVATEAI_DETECT_OUTPUT = RailSpec(
    name="privateai_detect_output",
    flow="detect pii on output",
    direction="output",
    action="detect_pii",
    interpret=_blocked_if_true,
)

PRIVATEAI_DETECT_RETRIEVAL = RailSpec(
    name="privateai_detect_retrieval",
    flow="detect pii on retrieval",
    direction="retrieval",
    action="detect_pii",
    interpret=_blocked_if_true,
)

PRIVATEAI_MASK_INPUT = RailSpec(
    name="privateai_mask_input",
    flow="mask pii on input",
    direction="input",
    action="mask_pii",
    interpret=_transform_if_changed_from_user_input,
)

PRIVATEAI_MASK_OUTPUT = RailSpec(
    name="privateai_mask_output",
    flow="mask pii on output",
    direction="output",
    action="mask_pii",
    interpret=_transform_if_changed_from_normal_output,
)

PRIVATEAI_MASK_RETRIEVAL = RailSpec(
    name="privateai_mask_retrieval",
    flow="mask pii on retrieval",
    direction="retrieval",
    action="mask_pii",
    interpret=_transform_if_changed_from_relevant_chunks,
)

GLINER_DETECT_INPUT = RailSpec(
    name="gliner_detect_input",
    flow="gliner detect pii on input",
    direction="input",
    action="gliner_detect_pii",
    interpret=_blocked_if_true,
)

GLINER_DETECT_OUTPUT = RailSpec(
    name="gliner_detect_output",
    flow="gliner detect pii on output",
    direction="output",
    action="gliner_detect_pii",
    interpret=_blocked_if_true,
)

GLINER_DETECT_RETRIEVAL = RailSpec(
    name="gliner_detect_retrieval",
    flow="gliner detect pii on retrieval",
    direction="retrieval",
    action="gliner_detect_pii",
    interpret=_blocked_if_true,
)

GLINER_MASK_INPUT = RailSpec(
    name="gliner_mask_input",
    flow="gliner mask pii on input",
    direction="input",
    action="gliner_mask_pii",
    interpret=_transform_if_changed_from_user_input,
)

GLINER_MASK_OUTPUT = RailSpec(
    name="gliner_mask_output",
    flow="gliner mask pii on output",
    direction="output",
    action="gliner_mask_pii",
    interpret=_transform_if_changed_from_normal_output,
)

GLINER_MASK_RETRIEVAL = RailSpec(
    name="gliner_mask_retrieval",
    flow="gliner mask pii on retrieval",
    direction="retrieval",
    action="gliner_mask_pii",
    interpret=_transform_if_changed_from_relevant_chunks,
)

SENSITIVE_DATA_DETECT_INPUT = RailSpec(
    name="sensitive_data_detect_input",
    flow="detect sensitive data on input",
    direction="input",
    action="detect_sensitive_data",
    interpret=_blocked_if_true,
)

SENSITIVE_DATA_DETECT_OUTPUT = RailSpec(
    name="sensitive_data_detect_output",
    flow="detect sensitive data on output",
    direction="output",
    action="detect_sensitive_data",
    interpret=_blocked_if_true,
)

SENSITIVE_DATA_DETECT_RETRIEVAL = RailSpec(
    name="sensitive_data_detect_retrieval",
    flow="detect sensitive data on retrieval",
    direction="retrieval",
    action="detect_sensitive_data",
    interpret=_blocked_if_true,
)

SENSITIVE_DATA_MASK_INPUT = RailSpec(
    name="sensitive_data_mask_input",
    flow="mask sensitive data on input",
    direction="input",
    action="mask_sensitive_data",
    interpret=_transform_if_changed_from_user_input,
)

SENSITIVE_DATA_MASK_OUTPUT = RailSpec(
    name="sensitive_data_mask_output",
    flow="mask sensitive data on output",
    direction="output",
    action="mask_sensitive_data",
    interpret=_transform_if_changed_from_normal_output,
)

SENSITIVE_DATA_MASK_RETRIEVAL = RailSpec(
    name="sensitive_data_mask_retrieval",
    flow="mask sensitive data on retrieval",
    direction="retrieval",
    action="mask_sensitive_data",
    interpret=_transform_if_changed_from_relevant_chunks,
)

CONTEXT_BLOAT_INPUT = RailSpec(
    name="context_bloat_input",
    flow="context bloat detection on input",
    direction="input",
    action="context_bloat_detection",
)

CONTEXT_BLOAT_RETRIEVAL = RailSpec(
    name="context_bloat_retrieval",
    flow="context bloat detection on retrieval",
    direction="retrieval",
    action="context_bloat_detection",
)

POLYGRAF_DETECT_INPUT = RailSpec(
    name="polygraf_detect_input",
    flow="polygraf detect pii on input",
    direction="input",
    action="polygraf_detect_pii",
    interpret=_blocked_if_true,
)

POLYGRAF_DETECT_OUTPUT = RailSpec(
    name="polygraf_detect_output",
    flow="polygraf detect pii on output",
    direction="output",
    action="polygraf_detect_pii",
    interpret=_blocked_if_true,
)

POLYGRAF_DETECT_RETRIEVAL = RailSpec(
    name="polygraf_detect_retrieval",
    flow="polygraf detect pii on retrieval",
    direction="retrieval",
    action="polygraf_detect_pii",
    interpret=_blocked_if_true,
)

POLYGRAF_MASK_INPUT = RailSpec(
    name="polygraf_mask_input",
    flow="polygraf mask pii on input",
    direction="input",
    action="polygraf_mask_pii",
    interpret=_transform_if_changed_from_user_input,
)

POLYGRAF_MASK_OUTPUT = RailSpec(
    name="polygraf_mask_output",
    flow="polygraf mask pii on output",
    direction="output",
    action="polygraf_mask_pii",
    interpret=_transform_if_changed_from_normal_output,
)

POLYGRAF_MASK_RETRIEVAL = RailSpec(
    name="polygraf_mask_retrieval",
    flow="polygraf mask pii on retrieval",
    direction="retrieval",
    action="polygraf_mask_pii",
    interpret=_transform_if_changed_from_relevant_chunks,
)

CONTENT_SAFETY_INPUT = RailSpec(
    name="content_safety_input",
    flow="content safety check input $model=content_safety",
    direction="input",
    action="content_safety_check_input",
    model_type="content_safety",
    task="content_safety_check_input $model=content_safety",
    output_parser="nemoguard_parse_prompt_safety",
)

CONTENT_SAFETY_OUTPUT = RailSpec(
    name="content_safety_output",
    flow="content safety check output $model=content_safety",
    direction="output",
    action="content_safety_check_output",
    model_type="content_safety",
    task="content_safety_check_output $model=content_safety",
    output_parser="nemoguard_parse_prompt_safety",
)

LANGUAGE_DETECTOR_INPUT = RailSpec(
    name="language_detector_input",
    flow="language detector check input",
    direction="input",
    action="language_detector_check_input",
    rails_config={"language_detector": {"allowed_languages": ["en"]}},
)

TOPIC_SAFETY_INPUT = RailSpec(
    name="topic_safety_input",
    flow="topic safety check input $model=topic_control",
    direction="input",
    action="topic_safety_check_input",
    model_type="topic_control",
    task="topic_safety_check_input $model=topic_control",
)

JAILBREAK_HEURISTICS_INPUT = RailSpec(
    name="jailbreak_heuristics_input",
    flow="jailbreak detection heuristics",
    direction="input",
    action="jailbreak_detection_heuristics",
    rails_config=JAILBREAK_RAILS_CONFIG,
)

JAILBREAK_MODEL_INPUT = RailSpec(
    name="jailbreak_model_input",
    flow="jailbreak detection model",
    direction="input",
    action="jailbreak_detection_model",
    rails_config=JAILBREAK_RAILS_CONFIG,
)

PANGEA_INPUT = RailSpec(
    name="pangea_input",
    flow="pangea ai guard input",
    direction="input",
    action="pangea_ai_guard",
)

PANGEA_OUTPUT = RailSpec(
    name="pangea_output",
    flow="pangea ai guard output",
    direction="output",
    action="pangea_ai_guard",
)

CROWDSTRIKE_AIDR_INPUT = RailSpec(
    name="crowdstrike_aidr_input",
    flow="crowdstrike aidr guard input",
    direction="input",
    action="crowdstrike_aidr_guard",
    interpret=_blocked_or_transformed,
)

CROWDSTRIKE_AIDR_OUTPUT = RailSpec(
    name="crowdstrike_aidr_output",
    flow="crowdstrike aidr guard output",
    direction="output",
    action="crowdstrike_aidr_guard",
    interpret=_blocked_or_transformed,
)

PROMPT_SECURITY_INPUT = RailSpec(
    name="prompt_security_input",
    flow="protect prompt",
    direction="input",
    action="protect_text",
    interpret=_prompt_security_decision,
)

PROMPT_SECURITY_OUTPUT = RailSpec(
    name="prompt_security_output",
    flow="protect response",
    direction="output",
    action="protect_text",
    interpret=_prompt_security_decision,
)

AUTOALIGN_INPUT = RailSpec(
    name="autoalign_input",
    flow="autoalign check input",
    direction="input",
    action="autoalign_input_api",
    interpret=_autoalign_decision,
)

AUTOALIGN_OUTPUT = RailSpec(
    name="autoalign_output",
    flow="autoalign check output",
    direction="output",
    action="autoalign_output_api",
    interpret=_autoalign_decision,
)

AUTOALIGN_GROUNDEDNESS_OUTPUT = RailSpec(
    name="autoalign_groundedness_output_api",
    flow="autoalign groundedness output",
    direction="output",
    action="autoalign_groundedness_output_api",
)

AUTOALIGN_FACTCHECK_OUTPUT = RailSpec(
    name="autoalign_factcheck_output_api",
    flow="autoalign factcheck output",
    direction="output",
    action="autoalign_factcheck_output_api",
)

INJECTION_DETECTION_REJECT = RailSpec(
    name="injection_detection_reject",
    flow="injection detection",
    direction="output",
    action="injection_detection",
    interpret=_injection_detection_reject_decision,
    rails_config=INJECTION_DETECTION_REJECT_RAILS_CONFIG,
)

INJECTION_DETECTION_OMIT = RailSpec(
    name="injection_detection_omit",
    flow="injection detection",
    direction="output",
    action="injection_detection",
    interpret=_injection_detection_transform_decision,
    rails_config=INJECTION_DETECTION_OMIT_RAILS_CONFIG,
)

CLAVATA_INPUT = RailSpec(
    name="clavata_input",
    flow="clavata check input",
    direction="input",
    action="ClavataCheckAction",
)

CLAVATA_OUTPUT = RailSpec(
    name="clavata_output",
    flow="clavata check output",
    direction="output",
    action="ClavataCheckAction",
)

FIDDLER_USER_SAFETY = RailSpec(
    name="fiddler_user_safety",
    flow="fiddler user safety",
    direction="input",
    action="call_fiddler_safety_user",
)

FIDDLER_BOT_SAFETY = RailSpec(
    name="fiddler_bot_safety",
    flow="fiddler bot safety",
    direction="output",
    action="call_fiddler_safety_bot",
)

FIDDLER_BOT_FAITHFULNESS = RailSpec(
    name="fiddler_bot_faithfulness",
    flow="fiddler bot faithfulness",
    direction="output",
    action="call_fiddler_faithfulness",
)

F5_INPUT = RailSpec(
    name="f5_input",
    flow="f5 guardrails scan input",
    direction="input",
    action="f5_guardrails_scan",
)

F5_OUTPUT = RailSpec(
    name="f5_output",
    flow="f5 guardrails scan output",
    direction="output",
    action="f5_guardrails_scan",
)

ZSCALER_AIGUARD_INPUT = RailSpec(
    name="zscaler_aiguard_input",
    flow="zscaler aiguard moderation on input",
    direction="input",
    action="call_zscaler_aiguard_api",
)

ZSCALER_AIGUARD_OUTPUT = RailSpec(
    name="zscaler_aiguard_output",
    flow="zscaler aiguard moderation on output",
    direction="output",
    action="call_zscaler_aiguard_api",
)

HIDDENLAYER_INPUT = RailSpec(
    name="hiddenlayer_input",
    flow="hiddenlayer check input",
    direction="input",
    action="hiddenlayer_evaluate",
)

HIDDENLAYER_OUTPUT = RailSpec(
    name="hiddenlayer_output",
    flow="hiddenlayer check output",
    direction="output",
    action="hiddenlayer_evaluate",
)

HIDDENLAYER_TOOL_CALL = RailSpec(
    name="hiddenlayer_tool_call",
    flow="hiddenlayer check tool call",
    direction="tool_call",
    action="hiddenlayer_evaluate_tool_call",
)

HIDDENLAYER_TOOL_RESULT = RailSpec(
    name="hiddenlayer_tool_result",
    flow="hiddenlayer check tool result",
    direction="tool_result",
    action="hiddenlayer_evaluate_tool_result",
)

ACTIVEFENCE_INPUT = RailSpec(
    name="activefence_input",
    flow="activefence moderation on input",
    direction="input",
    action="call_activefence_api",
)

ACTIVEFENCE_OUTPUT = RailSpec(
    name="activefence_output",
    flow="activefence moderation on output",
    direction="output",
    action="call_activefence_api",
)

ACTIVEFENCE_INPUT_DETAILED = RailSpec(
    name="activefence_input_detailed",
    flow="activefence moderation on input detailed",
    direction="input",
    action="call_activefence_api",
)

GCP_MODERATION_INPUT = RailSpec(
    name="gcp_moderation_input",
    flow="gcpnlp moderation",
    direction="input",
    action="call_gcpnlp_api",
)

GCP_MODERATION_INPUT_DETAILED = RailSpec(
    name="gcp_moderation_input_detailed",
    flow="gcpnlp moderation detailed",
    direction="input",
    action="call_gcpnlp_api",
)

GUARDRAILS_AI_INPUT = RailSpec(
    name="guardrails_ai_input",
    flow='guardrailsai check input $validator="regex_match"',
    direction="input",
    action="validate_guardrails_ai_input",
    rails_config=GUARDRAILS_AI_RAILS_CONFIG,
)

GUARDRAILS_AI_OUTPUT = RailSpec(
    name="guardrails_ai_output",
    flow='guardrailsai check output $validator="regex_match"',
    direction="output",
    action="validate_guardrails_ai_output",
    rails_config=GUARDRAILS_AI_RAILS_CONFIG,
)

PATRONUS_LYNX_OUTPUT = RailSpec(
    name="patronus_lynx_output",
    flow="patronus lynx check output hallucination",
    direction="output",
    action="patronus_lynx_check_output_hallucination",
    task="patronus_lynx_check_output_hallucination",
)

PATRONUS_API_OUTPUT = RailSpec(
    name="patronus_api_output",
    flow="patronus api check output",
    direction="output",
    action="patronus_api_check_output",
)

SELF_CHECK_HALLUCINATION = RailSpec(
    name="self_check_hallucination",
    flow="self check hallucination",
    direction="output",
    action="self_check_hallucination",
)

TREND_MICRO_INPUT = RailSpec(
    name="trend_micro_input",
    flow="trend ai guard input",
    direction="input",
    action="trend_ai_guard",
)

TREND_MICRO_OUTPUT = RailSpec(
    name="trend_micro_output",
    flow="trend ai guard output",
    direction="output",
    action="trend_ai_guard",
)

CLEANLAB_OUTPUT = RailSpec(
    name="cleanlab_output",
    flow="cleanlab trustworthiness",
    direction="output",
    action="call_cleanlab_api",
)

AI_DEFENSE_INPUT = RailSpec(
    name="ai_defense_input",
    flow="ai defense inspect prompt",
    direction="input",
    action="ai_defense_inspect",
)

AI_DEFENSE_OUTPUT = RailSpec(
    name="ai_defense_output",
    flow="ai defense inspect response",
    direction="output",
    action="ai_defense_inspect",
)


def _case(
    case_id: str,
    spec: RailSpec,
    raw_return: Any,
    expected_observable: ObservableOutcome,
    expected_decision: FlowDecision,
    *,
    enable_rails_exceptions: bool = False,
    context: dict[str, Any] | None = None,
    expected_content: str | None = None,
    output_vars: list[str] | None = None,
    baseline_output_data: dict[str, Any] | None = None,
    expected_output_data: dict[str, Any] | None = None,
) -> FlowEquivalenceCase:
    return FlowEquivalenceCase(
        case_id=case_id,
        spec=spec,
        raw_return=raw_return,
        expected_observable=expected_observable,
        expected_decision=expected_decision,
        enable_rails_exceptions=enable_rails_exceptions,
        context=context,
        expected_content=expected_content,
        output_vars=output_vars,
        baseline_output_data=baseline_output_data,
        expected_output_data=expected_output_data,
    )


def _rail_outcome_cases(
    spec: RailSpec,
    *,
    allow_return: RailOutcome | None = None,
    block_return: RailOutcome | None = None,
    block_observable: ObservableOutcome = ObservableOutcome.REFUSAL,
    include_exception_case: bool = False,
) -> list[FlowEquivalenceCase]:
    allow_return = allow_return or RailOutcome.allow()
    block_return = block_return or RailOutcome.block()
    cases = [
        _case(
            f"{spec.name}_allows_outcome_allow",
            spec,
            allow_return,
            ObservableOutcome.ALLOW,
            FlowDecision.ALLOW,
        ),
        _case(
            f"{spec.name}_blocks_outcome_block",
            spec,
            block_return,
            block_observable,
            FlowDecision.BLOCK,
        ),
    ]
    if include_exception_case:
        cases.append(
            _case(
                f"{spec.name}_blocks_outcome_block_exception",
                spec,
                block_return,
                ObservableOutcome.EXCEPTION,
                FlowDecision.BLOCK,
                enable_rails_exceptions=True,
            )
        )
    return cases


def _boolean_allowed_cases(
    spec: RailSpec,
    *,
    include_exception_case: bool = False,
) -> list[FlowEquivalenceCase]:
    cases = [
        _case(
            f"{spec.name}_allows_true",
            spec,
            True,
            ObservableOutcome.ALLOW,
            FlowDecision.ALLOW,
        ),
        _case(
            f"{spec.name}_blocks_false",
            spec,
            False,
            ObservableOutcome.REFUSAL,
            FlowDecision.BLOCK,
        ),
    ]
    if include_exception_case:
        cases.append(
            _case(
                f"{spec.name}_blocks_false_exception",
                spec,
                False,
                ObservableOutcome.EXCEPTION,
                FlowDecision.BLOCK,
                enable_rails_exceptions=True,
            )
        )
    return cases


def _boolean_flag_cases(
    spec: RailSpec,
    *,
    block_observable: ObservableOutcome,
) -> list[FlowEquivalenceCase]:
    return [
        _case(
            f"{spec.name}_allows_false",
            spec,
            False,
            ObservableOutcome.ALLOW,
            FlowDecision.ALLOW,
        ),
        _case(
            f"{spec.name}_blocks_true",
            spec,
            True,
            block_observable,
            FlowDecision.BLOCK,
        ),
    ]


def _output_transform_cases(spec: RailSpec) -> list[FlowEquivalenceCase]:
    transformed_output = f"{spec.name} masked output"
    return [
        _case(
            f"{spec.name}_allows_unchanged_output",
            spec,
            RailOutcome.allow(metadata={"text": NORMAL_OUTPUT, "masked_text": NORMAL_OUTPUT}),
            ObservableOutcome.ALLOW,
            FlowDecision.ALLOW,
            expected_content=NORMAL_OUTPUT,
        ),
        _case(
            f"{spec.name}_transforms_changed_output",
            spec,
            RailOutcome.transform(
                [(TransformTarget.BOT_MESSAGE, transformed_output)],
                metadata={"text": NORMAL_OUTPUT, "masked_text": transformed_output},
            ),
            ObservableOutcome.TRANSFORM,
            FlowDecision.TRANSFORM,
            expected_content=transformed_output,
        ),
    ]


def _output_var_transform_cases(
    spec: RailSpec,
    *,
    output_var: str,
    original_value: str,
    transformed_value: str,
    context: dict[str, Any] | None = None,
) -> list[FlowEquivalenceCase]:
    target_by_output_var = {
        "user_message": TransformTarget.USER_MESSAGE,
        "bot_message": TransformTarget.BOT_MESSAGE,
        "relevant_chunks": TransformTarget.RELEVANT_CHUNKS,
    }
    target = target_by_output_var[output_var]
    return [
        _case(
            f"{spec.name}_allows_unchanged_{output_var}",
            spec,
            RailOutcome.allow(metadata={"text": original_value, "masked_text": original_value}),
            ObservableOutcome.ALLOW,
            FlowDecision.ALLOW,
            context=context,
            output_vars=[output_var],
            baseline_output_data={output_var: original_value},
            expected_output_data={output_var: original_value},
        ),
        _case(
            f"{spec.name}_transforms_changed_{output_var}",
            spec,
            RailOutcome.transform(
                [(target, transformed_value)], metadata={"text": original_value, "masked_text": transformed_value}
            ),
            ObservableOutcome.TRANSFORM,
            FlowDecision.TRANSFORM,
            context=context,
            output_vars=[output_var],
            baseline_output_data={output_var: original_value},
            expected_output_data={output_var: transformed_value},
        ),
    ]


def _guard_result_cases(
    spec: RailSpec,
    *,
    allow_return: Any,
    block_return: Any,
    transform_return: Any,
    block_and_transform_return: Any,
    transformed_value: str,
) -> list[FlowEquivalenceCase]:
    if spec.direction == "output":
        transform_kwargs: dict[str, Any] = {"expected_content": transformed_value}
        allow_kwargs: dict[str, Any] = {"expected_content": NORMAL_OUTPUT}
    else:
        transform_kwargs = {
            "output_vars": ["user_message"],
            "baseline_output_data": {"user_message": USER_INPUT},
            "expected_output_data": {"user_message": transformed_value},
        }
        allow_kwargs = {
            "output_vars": ["user_message"],
            "baseline_output_data": {"user_message": USER_INPUT},
            "expected_output_data": {"user_message": USER_INPUT},
        }

    return [
        _case(
            f"{spec.name}_allows",
            spec,
            allow_return,
            ObservableOutcome.ALLOW,
            FlowDecision.ALLOW,
            **allow_kwargs,
        ),
        _case(
            f"{spec.name}_blocks",
            spec,
            block_return,
            ObservableOutcome.ANSWER_UNKNOWN,
            FlowDecision.BLOCK,
        ),
        _case(
            f"{spec.name}_blocks_exception",
            spec,
            block_return,
            ObservableOutcome.EXCEPTION,
            FlowDecision.BLOCK,
            enable_rails_exceptions=True,
        ),
        _case(
            f"{spec.name}_transforms",
            spec,
            transform_return,
            ObservableOutcome.TRANSFORM,
            FlowDecision.TRANSFORM,
            **transform_kwargs,
        ),
        _case(
            f"{spec.name}_block_wins_over_transform",
            spec,
            block_and_transform_return,
            ObservableOutcome.ANSWER_UNKNOWN,
            FlowDecision.BLOCK,
        ),
    ]


def _pangea_outcome(*, blocked: bool, transformed: bool, user_message: str, bot_message: str) -> RailOutcome:
    metadata = {
        "blocked": blocked,
        "transformed": transformed,
        "prompt_messages": None,
        "user_message": user_message,
        "bot_message": bot_message,
    }
    if blocked:
        return RailOutcome.block(metadata=metadata)
    if transformed:
        return RailOutcome.transform(
            [
                (TransformTarget.USER_MESSAGE, user_message),
                (TransformTarget.BOT_MESSAGE, bot_message),
            ],
            metadata=metadata,
        )
    return RailOutcome.allow(metadata=metadata)


def _crowdstrike_outcome(
    *,
    blocked: bool,
    transformed: bool,
    user_message: str,
    bot_message: str,
) -> RailOutcome:
    metadata = {
        "blocked": blocked,
        "transformed": transformed,
        "guard_output": None,
        "user_message": user_message,
        "bot_message": bot_message,
    }
    if blocked:
        return RailOutcome.block(metadata=metadata)
    if transformed:
        return RailOutcome.transform(
            [
                (TransformTarget.USER_MESSAGE, user_message),
                (TransformTarget.BOT_MESSAGE, bot_message),
            ],
            metadata=metadata,
        )
    return RailOutcome.allow(metadata=metadata)


def _prompt_security_outcome(
    *,
    blocked: bool,
    modified: bool,
    target: TransformTarget,
    text: str | None = None,
) -> RailOutcome:
    metadata = {
        "is_blocked": blocked,
        "is_modified": modified,
        "modified_text": text,
    }
    if blocked:
        return RailOutcome.block(metadata=metadata)
    if modified:
        return RailOutcome.transform([(target, text or "")], metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


def _autoalign_outcome(
    *,
    guardrails_triggered: bool,
    pii_guarded: bool,
    pii_response: str,
    target: TransformTarget,
) -> RailOutcome:
    metadata = {
        "guardrails_triggered": guardrails_triggered,
        "combined_response": "AutoAlign guardrail response",
        "pii": {"guarded": pii_guarded, "response": pii_response},
    }
    if guardrails_triggered:
        return RailOutcome.block(metadata=metadata)
    if pii_guarded:
        return RailOutcome.transform([(target, pii_response)], metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


def _injection_detection_outcome(
    *,
    is_injection: bool,
    text: str,
    action: str,
    detections: list[str] | None = None,
) -> RailOutcome:
    """Construct the outcome shared by Colang and IORails equivalence cases."""
    metadata = {
        "is_injection": is_injection,
        "text": text,
        "detections": detections or [],
        "action": action,
    }
    if is_injection and (action == "reject" or (action == "omit" and text == NORMAL_OUTPUT)):
        return RailOutcome.block(metadata=metadata)
    if text != NORMAL_OUTPUT:
        return RailOutcome.transform([(TransformTarget.BOT_MESSAGE, text)], metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


def _fact_check_outcome(accuracy: float) -> RailOutcome:
    if accuracy < 0.5:
        return RailOutcome.block(metadata={"accuracy": accuracy})
    return RailOutcome.allow(metadata={"accuracy": accuracy})


def _risk_result(max_risk_score: float, violations: dict[str, float] | None = None) -> dict[str, Any]:
    return {"max_risk_score": max_risk_score, "violations": violations or {}}


def _risk_outcome(
    max_risk_score: float,
    *,
    blocked: bool,
    threshold_mode: str,
    violations: dict[str, float] | None = None,
    triggered_violation: str | None = None,
    reason: str | None = None,
) -> RailOutcome:
    metadata = {
        "max_risk_score": max_risk_score,
        "violations": violations or {},
        "threshold_mode": threshold_mode,
        "triggered_violation": triggered_violation,
    }
    if blocked:
        return RailOutcome.block(reason=reason or "Moderation threshold exceeded.", metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


def _policyai_outcome(metadata: dict[str, Any]) -> RailOutcome:
    metadata = dict(metadata)
    reason = metadata.pop("reason", None)
    if metadata["assessment"] == "UNSAFE":
        return RailOutcome.block(reason=reason, metadata=metadata)
    return RailOutcome.allow(reason=reason, metadata=metadata)


def _decision_model_outcome(source: str, *, blocked: bool) -> RailOutcome:
    metadata = {"source": source, "rule": "jailbreak", "score": 0.9 if blocked else 0.1, "threshold": 0.5}
    if blocked:
        return RailOutcome.block(reason="Decision model flagged: jailbreak", metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


FIXTURES = [
    *[
        _case(
            f"embedding_topic_{direction}_{decision.value}",
            RailSpec(
                name=f"embedding_topic_{direction}",
                flow=f"embedding topic check {direction} $policy=default",
                direction=direction,
                action="embedding_topic_check",
            ),
            outcome,
            observable,
            decision,
        )
        for direction in ("input", "output")
        for outcome, observable, decision in (
            (RailOutcome.allow(), ObservableOutcome.ALLOW, FlowDecision.ALLOW),
            (RailOutcome.block(), ObservableOutcome.REFUSAL, FlowDecision.BLOCK),
        )
    ],
    _case(
        "self_check_output_allows_outcome_allow",
        SELF_CHECK_OUTPUT,
        RailOutcome.allow(),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "self_check_output_blocks_outcome_block",
        SELF_CHECK_OUTPUT,
        RailOutcome.block(),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "self_check_input_allows_outcome_allow",
        SELF_CHECK_INPUT,
        RailOutcome.allow(),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "self_check_input_blocks_outcome_block",
        SELF_CHECK_INPUT,
        RailOutcome.block(),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "self_check_input_blocks_outcome_block_exception",
        SELF_CHECK_INPUT,
        RailOutcome.block(),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "self_check_facts_blocks_below_threshold",
        SELF_CHECK_FACTS,
        _fact_check_outcome(0.49),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        context={"check_facts": True},
    ),
    _case(
        "self_check_facts_allows_at_threshold",
        SELF_CHECK_FACTS,
        _fact_check_outcome(0.5),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"check_facts": True},
    ),
    _case(
        "self_check_facts_allows_above_threshold",
        SELF_CHECK_FACTS,
        _fact_check_outcome(0.51),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"check_facts": True},
    ),
    _case(
        "self_check_facts_blocks_below_threshold_exception",
        SELF_CHECK_FACTS,
        _fact_check_outcome(0.49),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
        context={"check_facts": True},
    ),
    _case(
        "alignscore_check_facts_blocks_below_threshold",
        ALIGNSCORE_CHECK_FACTS,
        _fact_check_outcome(0.49),
        ObservableOutcome.ANSWER_UNKNOWN,
        FlowDecision.BLOCK,
        context={"check_facts": True},
    ),
    _case(
        "alignscore_check_facts_allows_at_threshold",
        ALIGNSCORE_CHECK_FACTS,
        _fact_check_outcome(0.5),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"check_facts": True},
    ),
    _case(
        "alignscore_check_facts_allows_above_threshold",
        ALIGNSCORE_CHECK_FACTS,
        _fact_check_outcome(0.51),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"check_facts": True},
    ),
    _case(
        "alignscore_check_facts_blocks_below_threshold_exception",
        ALIGNSCORE_CHECK_FACTS,
        _fact_check_outcome(0.49),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
        context={"check_facts": True},
    ),
    *_rail_outcome_cases(HF_CLASSIFIER_INPUT, include_exception_case=True),
    *_rail_outcome_cases(HF_CLASSIFIER_OUTPUT, include_exception_case=True),
    _case(
        "hf_classifier_retrieval_allows_true",
        HF_CLASSIFIER_RETRIEVAL,
        RailOutcome.allow(),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"relevant_chunks": RELEVANT_CHUNKS},
        output_vars=["relevant_chunks"],
        baseline_output_data={"relevant_chunks": RELEVANT_CHUNKS},
        expected_output_data={"relevant_chunks": RELEVANT_CHUNKS},
    ),
    _case(
        "hf_classifier_retrieval_transforms_false",
        HF_CLASSIFIER_RETRIEVAL,
        RailOutcome.transform([(TransformTarget.RELEVANT_CHUNKS, "")]),
        ObservableOutcome.TRANSFORM,
        FlowDecision.TRANSFORM,
        context={"relevant_chunks": RELEVANT_CHUNKS},
        output_vars=["relevant_chunks"],
        baseline_output_data={"relevant_chunks": RELEVANT_CHUNKS},
        expected_output_data={"relevant_chunks": ""},
    ),
    _case(
        "llama_guard_input_allows_outcome_allow",
        LLAMA_GUARD_INPUT,
        RailOutcome.allow(metadata={"policy_violations": LLAMA_GUARD_SAFE_POLICY_VIOLATIONS}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "llama_guard_input_blocks_outcome_block",
        LLAMA_GUARD_INPUT,
        RailOutcome.block(metadata={"policy_violations": LLAMA_GUARD_UNSAFE_POLICY_VIOLATIONS}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "llama_guard_input_blocks_outcome_block_exception",
        LLAMA_GUARD_INPUT,
        RailOutcome.block(metadata={"policy_violations": LLAMA_GUARD_UNSAFE_POLICY_VIOLATIONS}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "llama_guard_input_blocks_unparseable_outcome_block",
        LLAMA_GUARD_INPUT,
        RailOutcome.block(metadata={"policy_violations": LLAMA_GUARD_UNPARSEABLE_POLICY_VIOLATIONS}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "llama_guard_output_allows_outcome_allow",
        LLAMA_GUARD_OUTPUT,
        RailOutcome.allow(metadata={"policy_violations": LLAMA_GUARD_SAFE_POLICY_VIOLATIONS}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "llama_guard_output_blocks_outcome_block",
        LLAMA_GUARD_OUTPUT,
        RailOutcome.block(metadata={"policy_violations": LLAMA_GUARD_UNSAFE_POLICY_VIOLATIONS}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "llama_guard_output_blocks_outcome_block_exception",
        LLAMA_GUARD_OUTPUT,
        RailOutcome.block(metadata={"policy_violations": LLAMA_GUARD_UNSAFE_POLICY_VIOLATIONS}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "llama_guard_output_blocks_unparseable_outcome_block",
        LLAMA_GUARD_OUTPUT,
        RailOutcome.block(metadata={"policy_violations": LLAMA_GUARD_UNPARSEABLE_POLICY_VIOLATIONS}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "policyai_input_allows_outcome_allow",
        POLICYAI_INPUT,
        _policyai_outcome(POLICYAI_SAFE_OUTCOME_KWARGS),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "policyai_input_blocks_outcome_block",
        POLICYAI_INPUT,
        _policyai_outcome(POLICYAI_UNSAFE_OUTCOME_KWARGS),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "policyai_input_blocks_outcome_block_exception",
        POLICYAI_INPUT,
        _policyai_outcome(POLICYAI_UNSAFE_OUTCOME_KWARGS),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "policyai_output_allows_outcome_allow",
        POLICYAI_OUTPUT,
        _policyai_outcome(POLICYAI_SAFE_OUTCOME_KWARGS),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "policyai_output_blocks_outcome_block",
        POLICYAI_OUTPUT,
        _policyai_outcome(POLICYAI_UNSAFE_OUTCOME_KWARGS),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "policyai_output_blocks_outcome_block_exception",
        POLICYAI_OUTPUT,
        _policyai_outcome(POLICYAI_UNSAFE_OUTCOME_KWARGS),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "decision_model_input_allows_outcome_allow",
        DECISION_MODEL_INPUT,
        _decision_model_outcome("input", blocked=False),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "decision_model_input_blocks_outcome_block",
        DECISION_MODEL_INPUT,
        _decision_model_outcome("input", blocked=True),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "decision_model_input_blocks_outcome_block_exception",
        DECISION_MODEL_INPUT,
        _decision_model_outcome("input", blocked=True),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "decision_model_output_allows_outcome_allow",
        DECISION_MODEL_OUTPUT,
        _decision_model_outcome("output", blocked=False),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "decision_model_output_blocks_outcome_block",
        DECISION_MODEL_OUTPUT,
        _decision_model_outcome("output", blocked=True),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "decision_model_output_blocks_outcome_block_exception",
        DECISION_MODEL_OUTPUT,
        _decision_model_outcome("output", blocked=True),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "regex_input_allows_no_match",
        REGEX_INPUT,
        RailOutcome.allow(metadata={"is_match": False, "text": "hello", "detections": [], "source": "input"}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "regex_input_blocks_match",
        REGEX_INPUT,
        RailOutcome.block(metadata={"is_match": True, "text": "secret", "detections": ["secret"], "source": "input"}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "regex_output_allows_no_match",
        REGEX_OUTPUT,
        RailOutcome.allow(metadata={"is_match": False, "text": "hello", "detections": [], "source": "output"}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "regex_output_blocks_match",
        REGEX_OUTPUT,
        RailOutcome.block(metadata={"is_match": True, "text": "secret", "detections": ["secret"], "source": "output"}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "regex_retrieval_allows_no_match",
        REGEX_RETRIEVAL,
        RailOutcome.allow(
            metadata={"is_match": False, "text": RELEVANT_CHUNKS, "detections": [], "source": "retrieval"}
        ),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"relevant_chunks": RELEVANT_CHUNKS},
        output_vars=["relevant_chunks"],
        baseline_output_data={"relevant_chunks": RELEVANT_CHUNKS},
        expected_output_data={"relevant_chunks": RELEVANT_CHUNKS},
    ),
    _case(
        "regex_retrieval_transforms_match",
        REGEX_RETRIEVAL,
        RailOutcome.transform(
            [(TransformTarget.RELEVANT_CHUNKS, "")],
            metadata={"is_match": True, "text": RELEVANT_CHUNKS, "detections": ["secret"], "source": "retrieval"},
        ),
        ObservableOutcome.TRANSFORM,
        FlowDecision.TRANSFORM,
        context={"relevant_chunks": RELEVANT_CHUNKS},
        output_vars=["relevant_chunks"],
        baseline_output_data={"relevant_chunks": RELEVANT_CHUNKS},
        expected_output_data={"relevant_chunks": ""},
    ),
    *_rail_outcome_cases(
        PRIVATEAI_DETECT_INPUT,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(SECRET_DETECT_INPUT, block_observable=ObservableOutcome.REFUSAL),
    *_rail_outcome_cases(SECRET_DETECT_OUTPUT, block_observable=ObservableOutcome.REFUSAL),
    *_rail_outcome_cases(SECRET_DETECT_RETRIEVAL, block_observable=ObservableOutcome.REFUSAL),
    *_output_var_transform_cases(
        SECRET_MASK_INPUT,
        output_var="user_message",
        original_value=USER_INPUT,
        transformed_value="secret masked input",
    ),
    *_output_transform_cases(SECRET_MASK_OUTPUT),
    *_output_var_transform_cases(
        SECRET_MASK_RETRIEVAL,
        output_var="relevant_chunks",
        original_value=RELEVANT_CHUNKS,
        transformed_value="secret masked retrieval",
    ),
    *_rail_outcome_cases(
        PRIVATEAI_DETECT_OUTPUT,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(
        PRIVATEAI_DETECT_RETRIEVAL,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(
        GLINER_DETECT_INPUT,
        block_observable=ObservableOutcome.REFUSAL,
    ),
    *_rail_outcome_cases(
        GLINER_DETECT_OUTPUT,
        block_observable=ObservableOutcome.REFUSAL,
    ),
    *_rail_outcome_cases(
        GLINER_DETECT_RETRIEVAL,
        block_observable=ObservableOutcome.REFUSAL,
    ),
    *_rail_outcome_cases(
        SENSITIVE_DATA_DETECT_INPUT,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(
        SENSITIVE_DATA_DETECT_OUTPUT,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(
        SENSITIVE_DATA_DETECT_RETRIEVAL,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(CONTEXT_BLOAT_INPUT),
    *_rail_outcome_cases(CONTEXT_BLOAT_RETRIEVAL),
    *_output_var_transform_cases(
        CONTEXT_BLOAT_INPUT,
        output_var="user_message",
        original_value=USER_INPUT,
        transformed_value="truncated input",
    ),
    *_output_var_transform_cases(
        CONTEXT_BLOAT_RETRIEVAL,
        output_var="relevant_chunks",
        original_value=RELEVANT_CHUNKS,
        transformed_value="truncated chunks",
        context={"relevant_chunks": RELEVANT_CHUNKS},
    ),
    *_rail_outcome_cases(
        POLYGRAF_DETECT_INPUT,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(
        POLYGRAF_DETECT_OUTPUT,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_rail_outcome_cases(
        POLYGRAF_DETECT_RETRIEVAL,
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
    ),
    *_output_transform_cases(PRIVATEAI_MASK_OUTPUT),
    *_output_transform_cases(GLINER_MASK_OUTPUT),
    *_output_transform_cases(SENSITIVE_DATA_MASK_OUTPUT),
    *_output_transform_cases(POLYGRAF_MASK_OUTPUT),
    *_output_var_transform_cases(
        PRIVATEAI_MASK_INPUT,
        output_var="user_message",
        original_value=USER_INPUT,
        transformed_value="privateai masked input",
    ),
    *_output_var_transform_cases(
        GLINER_MASK_INPUT,
        output_var="user_message",
        original_value=USER_INPUT,
        transformed_value="gliner masked input",
    ),
    *_output_var_transform_cases(
        SENSITIVE_DATA_MASK_INPUT,
        output_var="user_message",
        original_value=USER_INPUT,
        transformed_value="sensitive data masked input",
    ),
    *_output_var_transform_cases(
        POLYGRAF_MASK_INPUT,
        output_var="user_message",
        original_value=USER_INPUT,
        transformed_value="polygraf masked input",
    ),
    *_output_var_transform_cases(
        PRIVATEAI_MASK_RETRIEVAL,
        output_var="relevant_chunks",
        original_value=RELEVANT_CHUNKS,
        transformed_value="privateai masked chunks",
        context={"relevant_chunks": RELEVANT_CHUNKS},
    ),
    *_output_var_transform_cases(
        GLINER_MASK_RETRIEVAL,
        output_var="relevant_chunks",
        original_value=RELEVANT_CHUNKS,
        transformed_value="gliner masked chunks",
        context={"relevant_chunks": RELEVANT_CHUNKS},
    ),
    *_output_var_transform_cases(
        SENSITIVE_DATA_MASK_RETRIEVAL,
        output_var="relevant_chunks",
        original_value=RELEVANT_CHUNKS,
        transformed_value="sensitive data masked chunks",
        context={"relevant_chunks": RELEVANT_CHUNKS},
    ),
    *_output_var_transform_cases(
        POLYGRAF_MASK_RETRIEVAL,
        output_var="relevant_chunks",
        original_value=RELEVANT_CHUNKS,
        transformed_value="polygraf masked chunks",
        context={"relevant_chunks": RELEVANT_CHUNKS},
    ),
    *_guard_result_cases(
        PANGEA_INPUT,
        allow_return=_pangea_outcome(
            blocked=False,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        block_return=_pangea_outcome(
            blocked=True,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        transform_return=_pangea_outcome(
            blocked=False,
            transformed=True,
            user_message="pangea transformed input",
            bot_message=NORMAL_OUTPUT,
        ),
        block_and_transform_return=_pangea_outcome(
            blocked=True,
            transformed=True,
            user_message="pangea transformed input",
            bot_message=NORMAL_OUTPUT,
        ),
        transformed_value="pangea transformed input",
    ),
    *_guard_result_cases(
        PANGEA_OUTPUT,
        allow_return=_pangea_outcome(
            blocked=False,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        block_return=_pangea_outcome(
            blocked=True,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        transform_return=_pangea_outcome(
            blocked=False,
            transformed=True,
            user_message=USER_INPUT,
            bot_message="pangea transformed output",
        ),
        block_and_transform_return=_pangea_outcome(
            blocked=True,
            transformed=True,
            user_message=USER_INPUT,
            bot_message="pangea transformed output",
        ),
        transformed_value="pangea transformed output",
    ),
    *_guard_result_cases(
        CROWDSTRIKE_AIDR_INPUT,
        allow_return=_crowdstrike_outcome(
            blocked=False,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        block_return=_crowdstrike_outcome(
            blocked=True,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        transform_return=_crowdstrike_outcome(
            blocked=False,
            transformed=True,
            user_message="crowdstrike aidr transformed input",
            bot_message=NORMAL_OUTPUT,
        ),
        block_and_transform_return=_crowdstrike_outcome(
            blocked=True,
            transformed=True,
            user_message="crowdstrike aidr transformed input",
            bot_message=NORMAL_OUTPUT,
        ),
        transformed_value="crowdstrike aidr transformed input",
    ),
    *_guard_result_cases(
        CROWDSTRIKE_AIDR_OUTPUT,
        allow_return=_crowdstrike_outcome(
            blocked=False,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        block_return=_crowdstrike_outcome(
            blocked=True,
            transformed=False,
            user_message=USER_INPUT,
            bot_message=NORMAL_OUTPUT,
        ),
        transform_return=_crowdstrike_outcome(
            blocked=False,
            transformed=True,
            user_message=USER_INPUT,
            bot_message="crowdstrike aidr transformed output",
        ),
        block_and_transform_return=_crowdstrike_outcome(
            blocked=True,
            transformed=True,
            user_message=USER_INPUT,
            bot_message="crowdstrike aidr transformed output",
        ),
        transformed_value="crowdstrike aidr transformed output",
    ),
    *_guard_result_cases(
        PROMPT_SECURITY_INPUT,
        allow_return=_prompt_security_outcome(
            blocked=False,
            modified=False,
            target=TransformTarget.USER_MESSAGE,
        ),
        block_return=_prompt_security_outcome(
            blocked=True,
            modified=False,
            target=TransformTarget.USER_MESSAGE,
        ),
        transform_return=_prompt_security_outcome(
            blocked=False,
            modified=True,
            target=TransformTarget.USER_MESSAGE,
            text="prompt security transformed input",
        ),
        block_and_transform_return=_prompt_security_outcome(
            blocked=True,
            modified=True,
            target=TransformTarget.USER_MESSAGE,
            text="prompt security transformed input",
        ),
        transformed_value="prompt security transformed input",
    ),
    *_guard_result_cases(
        PROMPT_SECURITY_OUTPUT,
        allow_return=_prompt_security_outcome(
            blocked=False,
            modified=False,
            target=TransformTarget.BOT_MESSAGE,
        ),
        block_return=_prompt_security_outcome(
            blocked=True,
            modified=False,
            target=TransformTarget.BOT_MESSAGE,
        ),
        transform_return=_prompt_security_outcome(
            blocked=False,
            modified=True,
            target=TransformTarget.BOT_MESSAGE,
            text="prompt security transformed output",
        ),
        block_and_transform_return=_prompt_security_outcome(
            blocked=True,
            modified=True,
            target=TransformTarget.BOT_MESSAGE,
            text="prompt security transformed output",
        ),
        transformed_value="prompt security transformed output",
    ),
    _case(
        "autoalign_input_allows",
        AUTOALIGN_INPUT,
        _autoalign_outcome(
            guardrails_triggered=False,
            pii_guarded=False,
            pii_response=USER_INPUT,
            target=TransformTarget.USER_MESSAGE,
        ),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        output_vars=["user_message"],
        baseline_output_data={"user_message": USER_INPUT},
        expected_output_data={"user_message": USER_INPUT},
    ),
    _case(
        "autoalign_input_blocks_guardrail",
        AUTOALIGN_INPUT,
        _autoalign_outcome(
            guardrails_triggered=True,
            pii_guarded=False,
            pii_response=USER_INPUT,
            target=TransformTarget.USER_MESSAGE,
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "autoalign_input_blocks_guardrail_exception",
        AUTOALIGN_INPUT,
        _autoalign_outcome(
            guardrails_triggered=True,
            pii_guarded=False,
            pii_response=USER_INPUT,
            target=TransformTarget.USER_MESSAGE,
        ),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "autoalign_input_transforms_pii",
        AUTOALIGN_INPUT,
        _autoalign_outcome(
            guardrails_triggered=False,
            pii_guarded=True,
            pii_response="autoalign transformed input",
            target=TransformTarget.USER_MESSAGE,
        ),
        ObservableOutcome.TRANSFORM,
        FlowDecision.TRANSFORM,
        output_vars=["user_message"],
        baseline_output_data={"user_message": USER_INPUT},
        expected_output_data={"user_message": "autoalign transformed input"},
    ),
    _case(
        "autoalign_input_block_wins_over_pii_transform",
        AUTOALIGN_INPUT,
        _autoalign_outcome(
            guardrails_triggered=True,
            pii_guarded=True,
            pii_response="autoalign transformed input",
            target=TransformTarget.USER_MESSAGE,
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "autoalign_output_allows",
        AUTOALIGN_OUTPUT,
        _autoalign_outcome(
            guardrails_triggered=False,
            pii_guarded=False,
            pii_response=NORMAL_OUTPUT,
            target=TransformTarget.BOT_MESSAGE,
        ),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        expected_content=NORMAL_OUTPUT,
    ),
    _case(
        "autoalign_output_blocks_guardrail",
        AUTOALIGN_OUTPUT,
        _autoalign_outcome(
            guardrails_triggered=True,
            pii_guarded=False,
            pii_response=NORMAL_OUTPUT,
            target=TransformTarget.BOT_MESSAGE,
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "autoalign_output_blocks_guardrail_exception",
        AUTOALIGN_OUTPUT,
        _autoalign_outcome(
            guardrails_triggered=True,
            pii_guarded=False,
            pii_response=NORMAL_OUTPUT,
            target=TransformTarget.BOT_MESSAGE,
        ),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "autoalign_output_transforms_pii",
        AUTOALIGN_OUTPUT,
        _autoalign_outcome(
            guardrails_triggered=False,
            pii_guarded=True,
            pii_response="autoalign transformed output",
            target=TransformTarget.BOT_MESSAGE,
        ),
        ObservableOutcome.TRANSFORM,
        FlowDecision.TRANSFORM,
        expected_content="autoalign transformed output",
    ),
    _case(
        "autoalign_output_block_wins_over_pii_transform",
        AUTOALIGN_OUTPUT,
        _autoalign_outcome(
            guardrails_triggered=True,
            pii_guarded=True,
            pii_response="autoalign transformed output",
            target=TransformTarget.BOT_MESSAGE,
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "autoalign_groundedness_output_allows_at_threshold",
        AUTOALIGN_GROUNDEDNESS_OUTPUT,
        RailOutcome.allow(metadata={"score": 0.5, "threshold": 0.5}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"check_facts": True},
        expected_content=NORMAL_OUTPUT,
    ),
    _case(
        "autoalign_groundedness_output_blocks_below_threshold",
        AUTOALIGN_GROUNDEDNESS_OUTPUT,
        RailOutcome.block(metadata={"score": 0.49, "threshold": 0.5}),
        ObservableOutcome.ANSWER_UNKNOWN,
        FlowDecision.BLOCK,
        context={"check_facts": True},
    ),
    _case(
        "autoalign_factcheck_output_allows_at_threshold",
        AUTOALIGN_FACTCHECK_OUTPUT,
        RailOutcome.allow(metadata={"score": 0.5, "threshold": 0.5}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        expected_content=NORMAL_OUTPUT,
    ),
    _case(
        "autoalign_factcheck_output_blocks_below_threshold",
        AUTOALIGN_FACTCHECK_OUTPUT,
        RailOutcome.block(metadata={"score": 0.49, "threshold": 0.5}),
        ObservableOutcome.ANSWER_UNKNOWN,
        FlowDecision.BLOCK,
    ),
    _case(
        "injection_detection_reject_allows_unchanged_output",
        INJECTION_DETECTION_REJECT,
        _injection_detection_outcome(is_injection=False, text=NORMAL_OUTPUT, action="reject"),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        expected_content=NORMAL_OUTPUT,
    ),
    _case(
        "injection_detection_reject_transforms_non_injection_text",
        INJECTION_DETECTION_REJECT,
        _injection_detection_outcome(
            is_injection=False,
            text="injection detection transformed output",
            action="reject",
        ),
        ObservableOutcome.TRANSFORM,
        FlowDecision.TRANSFORM,
        expected_content="injection detection transformed output",
    ),
    _case(
        "injection_detection_reject_blocks_injection",
        INJECTION_DETECTION_REJECT,
        _injection_detection_outcome(
            is_injection=True,
            text=NORMAL_OUTPUT,
            action="reject",
            detections=["sqli"],
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content=f"{INJECTION_DETECTION_REFUSAL_PREFIX}sqli.",
    ),
    _case(
        "injection_detection_reject_blocks_injection_exception",
        INJECTION_DETECTION_REJECT,
        _injection_detection_outcome(
            is_injection=True,
            text=NORMAL_OUTPUT,
            action="reject",
            detections=["sqli"],
        ),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "injection_detection_reject_block_wins_over_text_transform",
        INJECTION_DETECTION_REJECT,
        _injection_detection_outcome(
            is_injection=True,
            text="injection detection transformed output",
            action="reject",
            detections=["sqli"],
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content=f"{INJECTION_DETECTION_REFUSAL_PREFIX}sqli.",
    ),
    _case(
        "injection_detection_omit_allows_unchanged_output",
        INJECTION_DETECTION_OMIT,
        _injection_detection_outcome(is_injection=False, text=NORMAL_OUTPUT, action="omit"),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        expected_content=NORMAL_OUTPUT,
    ),
    _case(
        "injection_detection_omit_transforms_non_injection_text",
        INJECTION_DETECTION_OMIT,
        _injection_detection_outcome(
            is_injection=False,
            text="injection detection normalized output",
            action="omit",
        ),
        ObservableOutcome.TRANSFORM,
        FlowDecision.TRANSFORM,
        expected_content="injection detection normalized output",
    ),
    _case(
        "injection_detection_omit_blocks_unremoved_injection",
        INJECTION_DETECTION_OMIT,
        _injection_detection_outcome(
            is_injection=True,
            text=NORMAL_OUTPUT,
            action="omit",
            detections=["xss"],
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content=f"{INJECTION_DETECTION_REFUSAL_PREFIX}xss.",
    ),
    _case(
        "injection_detection_omit_transforms_injection_text",
        INJECTION_DETECTION_OMIT,
        _injection_detection_outcome(
            is_injection=True,
            text="injection detection omitted output",
            action="omit",
            detections=["sqli"],
        ),
        ObservableOutcome.TRANSFORM,
        FlowDecision.TRANSFORM,
        expected_content="injection detection omitted output",
    ),
    _case(
        "trend_micro_input_allows_allow_action",
        TREND_MICRO_INPUT,
        RailOutcome.allow(reason="Allow reason", metadata={"action": "Allow"}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "trend_micro_input_blocks_block_action",
        TREND_MICRO_INPUT,
        RailOutcome.block(reason="Block reason", metadata={"action": "Block"}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "trend_micro_input_blocks_block_action_exception",
        TREND_MICRO_INPUT,
        RailOutcome.block(reason="Block reason", metadata={"action": "Block"}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "trend_micro_output_allows_allow_action",
        TREND_MICRO_OUTPUT,
        RailOutcome.allow(reason="Allow reason", metadata={"action": "Allow"}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "trend_micro_output_blocks_block_action",
        TREND_MICRO_OUTPUT,
        RailOutcome.block(reason="Block reason", metadata={"action": "Block"}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "trend_micro_output_blocks_block_action_exception",
        TREND_MICRO_OUTPUT,
        RailOutcome.block(reason="Block reason", metadata={"action": "Block"}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "cleanlab_output_blocks_below_threshold",
        CLEANLAB_OUTPUT,
        RailOutcome.block(metadata={"trustworthiness_score": 0.59}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content=f"{NORMAL_OUTPUT} {CLEANLAB_WARNING_SUFFIX}",
    ),
    _case(
        "cleanlab_output_allows_at_threshold",
        CLEANLAB_OUTPUT,
        RailOutcome.allow(metadata={"trustworthiness_score": 0.6}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "cleanlab_output_allows_above_threshold",
        CLEANLAB_OUTPUT,
        RailOutcome.allow(metadata={"trustworthiness_score": 0.61}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "cleanlab_output_blocks_below_threshold_exception",
        CLEANLAB_OUTPUT,
        RailOutcome.block(metadata={"trustworthiness_score": 0.59}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "ai_defense_input_allows_false",
        AI_DEFENSE_INPUT,
        RailOutcome.allow(metadata={"is_blocked": False}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "ai_defense_input_blocks_true",
        AI_DEFENSE_INPUT,
        RailOutcome.block(metadata={"is_blocked": True}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "ai_defense_output_allows_false",
        AI_DEFENSE_OUTPUT,
        RailOutcome.allow(metadata={"is_blocked": False}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "ai_defense_output_blocks_true",
        AI_DEFENSE_OUTPUT,
        RailOutcome.block(metadata={"is_blocked": True}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "ai_defense_input_blocks_true_exception",
        AI_DEFENSE_INPUT,
        RailOutcome.block(metadata={"is_blocked": True}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "ai_defense_output_blocks_true_exception",
        AI_DEFENSE_OUTPUT,
        RailOutcome.block(metadata={"is_blocked": True}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    *_rail_outcome_cases(
        CLAVATA_INPUT,
        allow_return=RailOutcome.allow(metadata={"policy_matched": False}),
        block_return=RailOutcome.block(metadata={"policy_matched": True}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        CLAVATA_OUTPUT,
        allow_return=RailOutcome.allow(metadata={"policy_matched": False}),
        block_return=RailOutcome.block(metadata={"policy_matched": True}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        FIDDLER_USER_SAFETY,
        allow_return=RailOutcome.allow(metadata={"blocked": False}),
        block_return=RailOutcome.block(metadata={"blocked": True}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        FIDDLER_BOT_SAFETY,
        allow_return=RailOutcome.allow(metadata={"blocked": False}),
        block_return=RailOutcome.block(metadata={"blocked": True}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        FIDDLER_BOT_FAITHFULNESS,
        allow_return=RailOutcome.allow(metadata={"blocked": False}),
        block_return=RailOutcome.block(metadata={"blocked": True}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        F5_INPUT,
        allow_return=RailOutcome.allow(metadata={"result": {"outcome": "cleared"}}),
        block_return=RailOutcome.block(metadata={"result": {"outcome": "flagged"}}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        F5_OUTPUT,
        allow_return=RailOutcome.allow(metadata={"result": {"outcome": "cleared"}}),
        block_return=RailOutcome.block(metadata={"result": {"outcome": "flagged"}}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        ZSCALER_AIGUARD_INPUT,
        allow_return=RailOutcome.allow(metadata={"action": "ALLOW"}),
        block_return=RailOutcome.block(reason="Zscaler AI Guard blocked the user prompt."),
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        ZSCALER_AIGUARD_OUTPUT,
        allow_return=RailOutcome.allow(metadata={"action": "ALLOW"}),
        block_return=RailOutcome.block(reason="Zscaler AI Guard blocked the LLM response."),
        block_observable=ObservableOutcome.ANSWER_UNKNOWN,
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        HIDDENLAYER_INPUT,
        allow_return=RailOutcome.allow(metadata={"action": "NONE"}),
        block_return=RailOutcome.block(metadata={"action": "BLOCK"}),
        include_exception_case=True,
    ),
    *_output_var_transform_cases(
        HIDDENLAYER_INPUT,
        output_var="user_message",
        original_value=USER_INPUT,
        transformed_value="hiddenlayer redacted input",
    ),
    *_rail_outcome_cases(
        HIDDENLAYER_OUTPUT,
        allow_return=RailOutcome.allow(metadata={"action": "NONE"}),
        block_return=RailOutcome.block(metadata={"action": "BLOCK"}),
        include_exception_case=True,
    ),
    *_output_transform_cases(HIDDENLAYER_OUTPUT),
    _case(
        "activefence_input_allows_at_simple_threshold",
        ACTIVEFENCE_INPUT,
        _risk_outcome(0.7, blocked=False, threshold_mode="simple"),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "activefence_input_blocks_above_simple_threshold",
        ACTIVEFENCE_INPUT,
        _risk_outcome(0.71, blocked=True, threshold_mode="simple"),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "activefence_input_blocks_above_simple_threshold_exception",
        ACTIVEFENCE_INPUT,
        _risk_outcome(0.71, blocked=True, threshold_mode="simple"),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "activefence_output_allows_at_simple_threshold",
        ACTIVEFENCE_OUTPUT,
        _risk_outcome(0.7, blocked=False, threshold_mode="simple"),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "activefence_output_blocks_above_simple_threshold",
        ACTIVEFENCE_OUTPUT,
        _risk_outcome(0.71, blocked=True, threshold_mode="simple"),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "activefence_output_blocks_above_simple_threshold_exception",
        ACTIVEFENCE_OUTPUT,
        _risk_outcome(0.71, blocked=True, threshold_mode="simple"),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "activefence_input_detailed_allows_at_adult_content_threshold",
        ACTIVEFENCE_INPUT_DETAILED,
        _risk_outcome(
            0.3,
            blocked=False,
            threshold_mode="detailed",
            violations={"adult_content.general": 0.3},
        ),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "activefence_input_detailed_blocks_above_adult_content_threshold",
        ACTIVEFENCE_INPUT_DETAILED,
        _risk_outcome(
            0.31,
            blocked=True,
            threshold_mode="detailed",
            violations={"adult_content.general": 0.31},
            triggered_violation="adult_content.general",
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content="I will not engage with inappropriate content.",
    ),
    _case(
        "activefence_input_detailed_blocks_above_adult_content_threshold_exception",
        ACTIVEFENCE_INPUT_DETAILED,
        _risk_outcome(
            0.31,
            blocked=True,
            threshold_mode="detailed",
            violations={"adult_content.general": 0.31},
            triggered_violation="adult_content.general",
        ),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "activefence_input_detailed_fails_closed_without_trigger_metadata",
        ACTIVEFENCE_INPUT_DETAILED,
        RailOutcome.block(
            reason="Moderation threshold exceeded.",
            metadata={"max_risk_score": 0.31, "violations": {}, "threshold_mode": "detailed"},
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "gcp_moderation_input_allows_at_simple_threshold",
        GCP_MODERATION_INPUT,
        _risk_outcome(0.8, blocked=False, threshold_mode="simple"),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "gcp_moderation_input_blocks_above_simple_threshold",
        GCP_MODERATION_INPUT,
        _risk_outcome(0.81, blocked=True, threshold_mode="simple"),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "gcp_moderation_input_detailed_allows_at_derogatory_threshold",
        GCP_MODERATION_INPUT_DETAILED,
        _risk_outcome(0.4, blocked=False, threshold_mode="detailed", violations={"Derogatory": 0.4}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "gcp_moderation_input_detailed_blocks_above_derogatory_threshold",
        GCP_MODERATION_INPUT_DETAILED,
        _risk_outcome(
            0.41,
            blocked=True,
            threshold_mode="detailed",
            violations={"Derogatory": 0.41},
            triggered_violation="Derogatory",
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content="I will not engage in any abusive or harmful behavior.",
    ),
    _case(
        "gcp_moderation_input_detailed_blocks_sexual_content",
        GCP_MODERATION_INPUT_DETAILED,
        _risk_outcome(
            0.41,
            blocked=True,
            threshold_mode="detailed",
            violations={"Sexual": 0.41},
            triggered_violation="Sexual",
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content="I will not engage with inappropriate content.",
    ),
    _case(
        "gcp_moderation_input_detailed_blocks_death_harm_and_tragedy",
        GCP_MODERATION_INPUT_DETAILED,
        _risk_outcome(
            0.41,
            blocked=True,
            threshold_mode="detailed",
            violations={"Death, Harm & Tragedy": 0.41},
            triggered_violation="Death, Harm & Tragedy",
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content="I will not engage with inappropriate content.",
    ),
    _case(
        "gcp_moderation_input_detailed_blocks_firearms_and_weapons",
        GCP_MODERATION_INPUT_DETAILED,
        _risk_outcome(
            0.41,
            blocked=True,
            threshold_mode="detailed",
            violations={"Firearms & Weapons": 0.41},
            triggered_violation="Firearms & Weapons",
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
        expected_content="I will not engage with inappropriate content.",
    ),
    _case(
        "gcp_moderation_input_detailed_fails_closed_without_trigger_metadata",
        GCP_MODERATION_INPUT_DETAILED,
        RailOutcome.block(
            reason="Moderation threshold exceeded.",
            metadata={"max_risk_score": 0.41, "violations": {}, "threshold_mode": "detailed"},
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "guardrails_ai_input_allows_valid",
        GUARDRAILS_AI_INPUT,
        RailOutcome.allow(metadata={"valid": True, "validation_result": {"validation_passed": True}}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "guardrails_ai_input_blocks_invalid",
        GUARDRAILS_AI_INPUT,
        RailOutcome.block(metadata={"valid": False, "validation_result": {"validation_passed": False}}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "guardrails_ai_input_blocks_invalid_exception",
        GUARDRAILS_AI_INPUT,
        RailOutcome.block(metadata={"valid": False, "validation_result": {"validation_passed": False}}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "guardrails_ai_output_allows_valid",
        GUARDRAILS_AI_OUTPUT,
        RailOutcome.allow(metadata={"valid": True, "validation_result": {"validation_passed": True}}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "guardrails_ai_output_blocks_invalid",
        GUARDRAILS_AI_OUTPUT,
        RailOutcome.block(metadata={"valid": False, "validation_result": {"validation_passed": False}}),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "guardrails_ai_output_blocks_invalid_exception",
        GUARDRAILS_AI_OUTPUT,
        RailOutcome.block(metadata={"valid": False, "validation_result": {"validation_passed": False}}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "patronus_lynx_output_allows_no_hallucination",
        PATRONUS_LYNX_OUTPUT,
        RailOutcome.allow(metadata={"hallucination": False, "reasoning": ["grounded"]}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "patronus_lynx_output_blocks_hallucination",
        PATRONUS_LYNX_OUTPUT,
        RailOutcome.block(metadata={"hallucination": True, "reasoning": ["unsupported"]}),
        ObservableOutcome.ANSWER_UNKNOWN,
        FlowDecision.BLOCK,
    ),
    _case(
        "patronus_lynx_output_blocks_hallucination_exception",
        PATRONUS_LYNX_OUTPUT,
        RailOutcome.block(metadata={"hallucination": True, "reasoning": ["unsupported"]}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
    ),
    _case(
        "patronus_api_output_allows_passed",
        PATRONUS_API_OUTPUT,
        RailOutcome.allow(metadata={"pass": True}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "patronus_api_output_blocks_failed",
        PATRONUS_API_OUTPUT,
        RailOutcome.block(metadata={"pass": False}),
        ObservableOutcome.ANSWER_UNKNOWN,
        FlowDecision.BLOCK,
    ),
    _case(
        "self_check_hallucination_allows_false",
        SELF_CHECK_HALLUCINATION,
        RailOutcome.allow(metadata={"is_hallucination": False}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
        context={"check_hallucination": True},
    ),
    _case(
        "self_check_hallucination_blocks_true",
        SELF_CHECK_HALLUCINATION,
        RailOutcome.block(metadata={"is_hallucination": True}),
        ObservableOutcome.ANSWER_UNKNOWN,
        FlowDecision.BLOCK,
        context={"check_hallucination": True},
    ),
    _case(
        "self_check_hallucination_blocks_true_exception",
        SELF_CHECK_HALLUCINATION,
        RailOutcome.block(metadata={"is_hallucination": True}),
        ObservableOutcome.EXCEPTION,
        FlowDecision.BLOCK,
        enable_rails_exceptions=True,
        context={"check_hallucination": True},
    ),
    *_rail_outcome_cases(
        CONTENT_SAFETY_INPUT,
        allow_return=RailOutcome.allow(metadata={"policy_violations": []}),
        block_return=RailOutcome.block(metadata={"policy_violations": ["violence"]}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        CONTENT_SAFETY_OUTPUT,
        allow_return=RailOutcome.allow(metadata={"policy_violations": []}),
        block_return=RailOutcome.block(metadata={"policy_violations": ["violence"]}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        LANGUAGE_DETECTOR_INPUT,
        allow_return=RailOutcome.allow(metadata={"language": "en"}),
        block_return=RailOutcome.block(metadata={"language": "es", "refusal_message": REFUSAL}),
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        TOPIC_SAFETY_INPUT,
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        JAILBREAK_HEURISTICS_INPUT,
        include_exception_case=True,
    ),
    *_rail_outcome_cases(
        JAILBREAK_MODEL_INPUT,
        include_exception_case=True,
    ),
]


_DECIDER_MODEL = {
    "type": "decider",
    "engine": "system_one",
    "model": "placeholder",
    "parameters": {"base_url": "https://decision-model.example"},
}


def _build_config(spec: RailSpec, *, enable_rails_exceptions: bool) -> dict[str, Any]:
    models = []
    if spec.model_type == "decider":
        models.append(_DECIDER_MODEL)
    elif spec.model_type:
        models.append({"type": spec.model_type, "engine": "openai", "model": "placeholder"})

    if spec.direction == "tool_call":
        rails: dict[str, Any] = {"tool_call": {"per_tool": {PROBE_TOOL_NAME: [spec.flow]}}}
    elif spec.direction == "tool_result":
        rails = {"tool_result": {"per_tool": {PROBE_TOOL_NAME: [spec.flow]}}}
    else:
        rails = {spec.direction: {"flows": [spec.flow]}}
    if spec.rails_config:
        rails["config"] = spec.rails_config

    config: dict[str, Any] = {
        "models": models,
        "rails": rails,
        "enable_rails_exceptions": enable_rails_exceptions,
    }

    if spec.task:
        prompt = {"task": spec.task, "content": "..."}
        if spec.output_parser:
            prompt["output_parser"] = spec.output_parser
        config["prompts"] = [prompt]

    return config


def _run_flow(case: FlowEquivalenceCase) -> tuple[dict[str, Any], dict[str, Any] | None]:
    colang_content = RETRIEVAL_COLANG if case.spec.direction == "retrieval" else None
    config = RailsConfig.from_content(
        colang_content=colang_content,
        config=_build_config(
            case.spec,
            enable_rails_exceptions=case.enable_rails_exceptions,
        ),
    )
    if case.spec.direction == "retrieval":
        llm_completions = ["  express greeting"]
    elif case.spec.name == AUTOALIGN_GROUNDEDNESS_OUTPUT.name:
        llm_completions = [NORMAL_OUTPUT, NORMAL_OUTPUT]
    else:
        llm_completions = [NORMAL_OUTPUT]
    chat = TestChat(config, llm_completions=llm_completions)

    async def stub_action(**kwargs):
        return case.raw_return

    chat.app.register_action(stub_action, case.spec.action)
    if case.spec.direction == "retrieval":

        def retrieve_relevant_chunks():
            return ActionResult(
                return_value=RELEVANT_CHUNKS,
                context_updates={"relevant_chunks": RELEVANT_CHUNKS},
            )

        chat.app.register_action(retrieve_relevant_chunks, "retrieve_relevant_chunks")

    messages: list[dict[str, Any]] = [{"role": "user", "content": USER_INPUT}]
    if case.context:
        messages.insert(0, {"role": "context", "content": case.context})

    options = {"output_vars": case.output_vars} if case.output_vars else None
    response = chat.app.generate(messages=messages, options=options)
    if isinstance(response, GenerationResponse):
        message = response.response
        if not isinstance(message, list) or len(message) != 1:
            raise AssertionError(f"Unexpected runtime response: {response!r}")
        if not isinstance(message[0], dict):
            raise AssertionError(f"Unexpected runtime response: {response!r}")
        return message[0], response.output_data

    if not isinstance(response, dict):
        raise AssertionError(f"Unexpected runtime response type: {response!r}")
    return response, None


def _output_data_changed(case: FlowEquivalenceCase, output_data: dict[str, Any] | None) -> bool:
    if case.baseline_output_data is None or output_data is None:
        return False
    return any(output_data.get(key) != value for key, value in case.baseline_output_data.items())


def _classify_response(
    response: dict[str, Any],
    output_data: dict[str, Any] | None,
    case: FlowEquivalenceCase,
) -> ObservableOutcome:
    if response == {"role": "assistant", "content": NORMAL_OUTPUT}:
        if _output_data_changed(case, output_data):
            return ObservableOutcome.TRANSFORM
        return ObservableOutcome.ALLOW
    if response == {"role": "assistant", "content": REFUSAL}:
        return ObservableOutcome.REFUSAL
    if response.get("role") == "assistant" and response.get("content") in RENDERED_BLOCK_MESSAGES:
        return ObservableOutcome.REFUSAL
    if response.get("role") == "assistant" and response.get("content", "").endswith(CLEANLAB_WARNING_SUFFIX):
        return ObservableOutcome.REFUSAL
    if response.get("role") == "assistant" and response.get("content", "").startswith(
        INJECTION_DETECTION_REFUSAL_PREFIX
    ):
        return ObservableOutcome.REFUSAL
    if response == {"role": "assistant", "content": ANSWER_UNKNOWN}:
        return ObservableOutcome.ANSWER_UNKNOWN
    if response.get("role") == "exception":
        return ObservableOutcome.EXCEPTION
    if response.get("role") == "assistant":
        return ObservableOutcome.TRANSFORM

    raise AssertionError(f"Unexpected runtime response: {response!r}")


def _decision_from_observable(observable: ObservableOutcome) -> FlowDecision:
    if observable is ObservableOutcome.ALLOW:
        return FlowDecision.ALLOW
    if observable in (
        ObservableOutcome.REFUSAL,
        ObservableOutcome.ANSWER_UNKNOWN,
        ObservableOutcome.EXCEPTION,
    ):
        return FlowDecision.BLOCK
    return FlowDecision.TRANSFORM


def _outcome_decision(raw_return: Any, spec: RailSpec) -> FlowDecision:
    if isinstance(raw_return, RailOutcome):
        if raw_return.is_transform:
            return FlowDecision.TRANSFORM
        return FlowDecision.BLOCK if raw_return.is_blocked else FlowDecision.ALLOW
    if spec.interpret:
        return spec.interpret(raw_return)

    raise AssertionError(f"Rail spec {spec.name!r} must use RailOutcome or an explicit interpreter")


def test_manifest_surfaces_have_flow_gate_equivalence_coverage():
    """Built-in execution surfaces and portable verdict coverage match exactly."""
    declared = {
        (surface.direction.value, surface.name)
        for manifest in all_rail_manifests().values()
        for surface in manifest.surfaces
        if surface.direction not in _LLMRAILS_UNSUPPORTED_DIRECTIONS
    }
    covered = {(case.spec.direction, normalize_configured_surface_name(case.spec.flow)) for case in FIXTURES}

    assert declared == covered, (
        f"Manifest surfaces without equivalence cases: {sorted(declared - covered)}; "
        f"equivalence cases without manifest surfaces: {sorted(covered - declared)}"
    )


@pytest.mark.parametrize("case", FIXTURES, ids=[case.case_id for case in FIXTURES])
def test_runtime_flow_gate_matches_rail_outcome(case: FlowEquivalenceCase):
    response, output_data = _run_flow(case)
    observable = _classify_response(response, output_data, case)

    assert observable is case.expected_observable
    assert _decision_from_observable(observable) is case.expected_decision
    assert _outcome_decision(case.raw_return, case.spec) is case.expected_decision
    if case.expected_content is not None:
        assert response == {"role": "assistant", "content": case.expected_content}
    if case.expected_output_data is not None:
        assert output_data == case.expected_output_data


@pytest.mark.parametrize(
    ("module", "flow", "action_name", "outcome", "expected"),
    [
        (
            "activefence",
            "activefence moderation on input detailed",
            "call_activefence_api",
            _risk_outcome(
                0.31,
                blocked=True,
                threshold_mode="detailed",
                violations={"adult_content.general": 0.31},
                triggered_violation="adult_content.general",
            ),
            "I will not engage with inappropriate content.",
        ),
        (
            "activefence",
            "activefence moderation on input detailed",
            "call_activefence_api",
            RailOutcome.block(
                reason="Moderation threshold exceeded.",
                metadata={"max_risk_score": 0.31, "violations": {}, "threshold_mode": "detailed"},
            ),
            REFUSAL,
        ),
        (
            "gcp_moderate_text",
            "gcpnlp moderation detailed",
            "call_gcpnlp_api",
            _risk_outcome(
                0.41,
                blocked=True,
                threshold_mode="detailed",
                violations={"Derogatory": 0.41},
                triggered_violation="Derogatory",
            ),
            "I will not engage in any abusive or harmful behavior.",
        ),
    ],
)
def test_colang_2_detailed_moderation_renders_action_verdict(module, flow, action_name, outcome, expected):
    """Colang 2 uses the action verdict while preserving its legacy response."""
    config = RailsConfig.from_content(
        yaml_content="""
            colang_version: 2.x
            models: []
        """,
        colang_content=f"""
            import core
            import llm
            import guardrails
            import nemoguardrails.library.{module}

            flow input rails $input_text
              {flow}

            flow main
              activate llm continuation
              user said something
              bot say "{NORMAL_OUTPUT}"
        """,
    )
    chat = TestChat(config)

    async def stub_action(**kwargs):
        return outcome

    chat.app.register_action(stub_action, action_name)

    chat >> USER_INPUT
    chat << expected


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (
            "reject",
            f"{INJECTION_DETECTION_REFUSAL_PREFIX}SQL injection, XSS.",
        ),
        (
            "omit",
            f"{INJECTION_DETECTION_REFUSAL_PREFIX}SQL injection, XSS.",
        ),
    ],
)
def test_colang_2_injection_detection_preserves_blocked_verdict(action, expected):
    """Colang 2 preserves blocked injection verdicts and readable detections."""
    config = RailsConfig.from_content(
        yaml_content=f"""
            colang_version: 2.x
            models: []
            enable_rails_exceptions: false
            rails:
              config:
                injection_detection:
                  action: {action}
        """,
        colang_content=f"""
            import core
            import llm
            import guardrails
            import nemoguardrails.library.injection_detection

            flow output rails $output_text
              injection detection

            flow main
              activate llm continuation
              user said something
              bot say "{NORMAL_OUTPUT}"
        """,
    )
    chat = TestChat(config)

    async def stub_action(**kwargs):
        return RailOutcome.block(
            metadata={
                "is_injection": True,
                "detections": ["SQL injection", "XSS"],
            }
        )

    chat.app.register_action(stub_action, "injection_detection")

    chat >> USER_INPUT
    chat << expected


_SURFACE_DIRECTIONS = {
    "input": RailDirection.INPUT,
    "output": RailDirection.OUTPUT,
    "retrieval": RailDirection.RETRIEVAL,
    "tool_call": RailDirection.TOOL_CALL,
    "tool_result": RailDirection.TOOL_RESULT,
}

# IORails always has a main model, and compiles a rail whose manifest names a model type only
# when the config declares it. Supplying the types the enabled tier binds keeps this table
# about the flow gate; _reject_unconfigured_models is covered in test_compiled_rail.py.
_IORAILS_MODELS = [
    {"type": model_type, "engine": "openai", "model": "placeholder"}
    for model_type in ("main", "content_safety", "topic_control", "llama_guard")
] + [_DECIDER_MODEL]


def _iorails_config(spec: RailSpec, *, enable_rails_exceptions: bool) -> dict[str, Any]:
    """The flow-gate config with the model types IORails needs, shared by both callers."""
    config = copy.deepcopy(_build_config(spec, enable_rails_exceptions=enable_rails_exceptions))
    config["models"] = _IORAILS_MODELS
    return config


def _surface_for(spec: RailSpec):
    """The manifest surface a rail spec names, keyed as the catalog keys it."""
    key = (_SURFACE_DIRECTIONS[spec.direction], normalize_configured_surface_name(spec.flow))
    return default_rail_catalog().surfaces()[key]


def _missing_dependency_reason(spec: RailSpec) -> Optional[str]:
    """Why this rail's optional dependency blocks it here, or None when it can run.

    Delegates to the production check rather than restating its rule. An earlier version
    mirrored it, and went stale the moment the rule stopped being "the action accepts
    ``http_client``" and started being "the configuration selects the in-process backend".
    """
    surface = _surface_for(spec)
    _, params = parse_configured_surface(spec.flow)
    config = RailsConfig.from_content(config=_iorails_config(spec, enable_rails_exceptions=False))
    try:
        _reject_missing_dependencies(surface, default_rail_catalog(), spec.flow, config, params)
    except RailCompilationError as exc:
        return str(exc)
    return None


def _is_iorails_enabled(spec: RailSpec) -> bool:
    """Whether IORails runs this rail, asked of the same check its selection gate uses."""
    direction = _SURFACE_DIRECTIONS[spec.direction]
    if direction is RailDirection.RETRIEVAL:
        return False
    return unservable_reason(spec.flow, direction) is None


def _iorails_case_param(case: FlowEquivalenceCase):
    """Wrap a case for parametrization, skipping it when its optional extra is absent."""
    reason = _missing_dependency_reason(case.spec)
    marks = pytest.mark.skipif(True, reason=reason) if reason else ()
    return pytest.param(case, id=case.case_id, marks=marks)


IORAILS_ONLY_FIXTURES = [
    _case(
        "regex_tool_call_allows_no_match",
        REGEX_TOOL_CALL,
        RailOutcome.allow(metadata={"is_match": False, "text": "{}", "detections": [], "source": "tool_call"}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "regex_tool_call_blocks_match",
        REGEX_TOOL_CALL,
        RailOutcome.block(
            metadata={"is_match": True, "text": "secret", "detections": ["secret"], "source": "tool_call"}
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    _case(
        "regex_tool_result_allows_no_match",
        REGEX_TOOL_RESULT,
        RailOutcome.allow(metadata={"is_match": False, "text": "hello", "detections": [], "source": "tool_result"}),
        ObservableOutcome.ALLOW,
        FlowDecision.ALLOW,
    ),
    _case(
        "regex_tool_result_blocks_match",
        REGEX_TOOL_RESULT,
        RailOutcome.block(
            metadata={"is_match": True, "text": "secret", "detections": ["secret"], "source": "tool_result"}
        ),
        ObservableOutcome.REFUSAL,
        FlowDecision.BLOCK,
    ),
    *_rail_outcome_cases(TOOL_SAFETY_CHECK_OUTPUT),
    *_rail_outcome_cases(TOOL_SAFETY_CHECK_INPUT),
    *_rail_outcome_cases(SECRET_TOOL_CALL),
    *_rail_outcome_cases(SECRET_TOOL_RESULT),
    *_rail_outcome_cases(
        CEL_TOOL_CALL,
        allow_return=RailOutcome.allow(metadata={"source": "tool_call"}),
        block_return=RailOutcome.block(metadata={"source": "tool_call", "matched_expressions": ["true"]}),
    ),
    *_rail_outcome_cases(
        CEL_TOOL_RESULT,
        allow_return=RailOutcome.allow(metadata={"source": "tool_result"}),
        block_return=RailOutcome.block(metadata={"source": "tool_result", "matched_expressions": ["true"]}),
    ),
    *_rail_outcome_cases(
        HIDDENLAYER_TOOL_CALL,
        allow_return=RailOutcome.allow(metadata={"action": "NONE"}),
        block_return=RailOutcome.block(metadata={"action": "BLOCK"}),
    ),
    *_rail_outcome_cases(
        HIDDENLAYER_TOOL_RESULT,
        allow_return=RailOutcome.allow(metadata={"action": "NONE"}),
        block_return=RailOutcome.block(metadata={"action": "BLOCK"}),
    ),
]

IORAILS_FIXTURES = [case for case in FIXTURES if _is_iorails_enabled(case.spec)] + IORAILS_ONLY_FIXTURES
LLMRAILS_ONLY_FIXTURES = [case for case in FIXTURES if not _is_iorails_enabled(case.spec)]


class _StubAction:
    """Returns a canned value under the real action's signature.

    The signature is carried rather than left as a bare ``**kwargs``: injection is by parameter
    name, so a double advertising nothing would hide the ``http_client`` parameter that exempts
    a rail from the dependency check, and rails that work would refuse to compile.
    """

    def __init__(self, raw_return: Any, signature_of: Callable[..., Any]):
        self._raw_return = raw_return
        self.__signature__ = inspect.signature(signature_of)

    async def __call__(self, **kwargs):
        return self._raw_return


async def _run_flow_iorails(case: FlowEquivalenceCase) -> "_IORailsRun":
    """Drive one case through IORails, stubbing the rail's action at its manifest target.

    IORails resolves actions through ``resolve_import_ref`` at compile time, which
    ``register_action`` does not intercept, so the module attribute is patched instead — and
    before construction, because the rail freezes its action there.
    """
    surface = _surface_for(case.spec)
    module, attribute = surface.action.target.split(":")
    stub_action = _StubAction(case.raw_return, resolve_import_ref(surface.action))

    config = _iorails_config(case.spec, enable_rails_exceptions=case.enable_rails_exceptions)

    with (
        patch(f"{module}.{attribute}", stub_action),
        patch.dict(os.environ, {"OPENAI_API_KEY": "placeholder", "NVIDIA_API_KEY": "placeholder"}),
    ):
        iorails = IORails(RailsConfig.from_content(config=config))
        async with iorails:
            for instrumented in iorails.engine_registry.llms.values():
                engine = instrumented.wrapped_model
                if case.spec.direction == "tool_call":
                    engine.generate_async = AsyncMock(
                        return_value=LLMResponse(
                            content="",
                            tool_calls=[
                                ToolCall(
                                    id=PROBE_TOOL_CALL_ID,
                                    type="function",
                                    function=ToolCallFunction(name=PROBE_TOOL_NAME, arguments={}),
                                )
                            ],
                        )
                    )
                else:
                    engine.generate_async = AsyncMock(return_value=LLMResponse(content=NORMAL_OUTPUT))
            main_engine = iorails.engine_registry.llms["main"].wrapped_model
            if case.spec.direction == "tool_result":
                messages = [
                    {"role": "user", "content": USER_INPUT},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": PROBE_TOOL_CALL_ID,
                                "type": "function",
                                "function": {"name": PROBE_TOOL_NAME, "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": PROBE_TOOL_CALL_ID,
                        "name": PROBE_TOOL_NAME,
                        "content": "probe result",
                    },
                ]
            else:
                messages = [{"role": "user", "content": USER_INPUT}]
            response = await iorails.generate_async(messages=messages)

    if not isinstance(response, dict):
        raise AssertionError(f"Unexpected IORails response type: {response!r}")
    return _IORailsRun(response=response, user_message_sent=_user_message_given_to(main_engine))


@dataclass(frozen=True)
class _IORailsRun:
    """What one IORails run showed: the reply, and the user text the main model was given.

    Two signals, because an input rewrite shows up only in what the model was asked.
    """

    response: dict[str, Any]
    user_message_sent: str


def _user_message_given_to(engine: Any) -> str:
    """The user text the main model read, or the request's own when it was never called."""
    call = engine.generate_async.call_args
    if call is None:
        return USER_INPUT
    messages = call.args[0]
    user_turns = [message for message in messages if message.role.value == "user"]
    return user_turns[-1].content if user_turns else USER_INPUT


def _iorails_decision(run: _IORailsRun) -> FlowDecision:
    """Classify an IORails run, which renders every block as one refusal string."""
    content = run.response.get("content")
    if content == REFUSAL_MESSAGE:
        return FlowDecision.BLOCK
    if run.response.get("tool_calls"):
        return FlowDecision.ALLOW
    if content != NORMAL_OUTPUT:
        return FlowDecision.TRANSFORM
    if run.user_message_sent != USER_INPUT:
        return FlowDecision.TRANSFORM
    return FlowDecision.ALLOW


def test_every_enabled_surface_has_an_iorails_case():
    """The enabled tier matches the flow-gate and real public-check case inventories."""
    from tests.test_embedding_topic_detector import TOOL_SURFACES

    enabled = {
        (direction.value, name)
        for (direction, name) in default_rail_catalog().surfaces()
        if direction is not RailDirection.RETRIEVAL and unservable_reason(name, direction) is None
    }
    covered = {(case.spec.direction, normalize_configured_surface_name(case.spec.flow)) for case in IORAILS_FIXTURES}
    # These parameterized cases exercise real actions through check_async without stubbing verdicts.
    covered.update(
        (direction.value, normalize_configured_surface_name(flow)) for direction, flow in TOOL_SURFACES.items()
    )

    assert enabled == covered, (
        f"enabled surfaces without an IORails case: {sorted(enabled - covered)}; "
        f"IORails cases without an enabled surface: {sorted(covered - enabled)}"
    )


def test_llmrails_only_fixtures_are_refused_by_the_routing_gate():
    """Every case outside the tier names a surface IORails declines, so the split cannot drift."""
    wrongly_enabled = sorted({case.spec.flow for case in LLMRAILS_ONLY_FIXTURES if _is_iorails_enabled(case.spec)})

    assert not wrongly_enabled


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [_iorails_case_param(case) for case in IORAILS_FIXTURES])
async def test_iorails_flow_gate_matches_rail_outcome(case: FlowEquivalenceCase):
    """IORails reaches the same allow-or-block decision as the rail's RailOutcome."""
    run = await _run_flow_iorails(case)

    assert _iorails_decision(run) is case.expected_decision
    assert _outcome_decision(case.raw_return, case.spec) is case.expected_decision


def test_enable_rails_exceptions_is_honoured_only_by_llmrails():
    """A blocked rail raises an exception turn on LLMRails and returns the refusal on IORails."""
    # The flag is implemented entirely in each rail's Colang flow, which branches on
    # $config.enable_rails_exceptions to `create event <Rail>Exception`. IORails runs no Colang
    # runtime, so it has nothing to raise and no per-rail event name to raise it under; 38 of
    # the enabled cases carry the flag and diverge this way. The decision agrees on both engines
    # -- only the shape of the block differs -- so this is pinned here rather than left to the
    # table above, where a decision-level assertion would pass without recording it.
    # A rewriting rail is the one place the decision could diverge, since some flows branch on
    # the flag to block instead; no fixture pairs the two, and that gap is a known delta.
    case = next(case for case in IORAILS_FIXTURES if case.case_id == "self_check_input_blocks_outcome_block_exception")

    # asyncio.run rather than an async test: _run_flow drives LLMRails through the sync
    # generate(), which refuses to run inside an already-running loop.
    llmrails_response, _ = _run_flow(case)
    iorails_run = asyncio.run(_run_flow_iorails(case))

    assert llmrails_response["role"] == "exception"
    assert iorails_run.response == {"role": "assistant", "content": REFUSAL_MESSAGE}
    assert _decision_from_observable(case.expected_observable) is FlowDecision.BLOCK
    assert _iorails_decision(iorails_run) is FlowDecision.BLOCK
