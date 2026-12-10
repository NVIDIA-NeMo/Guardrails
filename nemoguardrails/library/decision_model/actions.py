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

"""Apply one named decision rule to input or output text."""

import logging
from collections.abc import Mapping
from typing import Any

from nemoguardrails import RailsConfig
from nemoguardrails.actions.actions import action
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.decisions.model import DecisionModel, DecisionModelConfigurationError
from nemoguardrails.decisions.request import DecisionModelAuthError, DecisionModelError
from nemoguardrails.decisions.types import Answer, ChoiceAnswer, ChoiceQuestion, NoulAnswer, NoulQuestion
from nemoguardrails.http import HTTPClient
from nemoguardrails.library.decision_model.rail_config import (
    ChoiceBlockCondition,
    ChoiceQuestionConfig,
    ProbabilityBlockCondition,
)

log = logging.getLogger(__name__)


def _failure_outcome(source: str, rule: str, fail_open: bool, reason: str) -> RailOutcome:
    metadata = {"source": source, "rule": rule, "error": reason, "fail_open": fail_open}
    if fail_open:
        return RailOutcome.allow(metadata=metadata)
    return RailOutcome.block(reason=reason, metadata=metadata)


def _apply_block_condition(
    source: str,
    rule: str,
    condition: ProbabilityBlockCondition | ChoiceBlockCondition,
    answer: Answer,
) -> RailOutcome:
    metadata: dict[str, Any] = {"source": source, "rule": rule}
    if isinstance(condition, ProbabilityBlockCondition) and isinstance(answer, NoulAnswer):
        threshold = condition.probability_at_least
        blocked = answer.probability >= threshold
        metadata.update(score=answer.probability, threshold=threshold)
    elif isinstance(condition, ChoiceBlockCondition) and isinstance(answer, ChoiceAnswer):
        blocked = answer.choice in condition.choice_in
        metadata["choice"] = answer.choice
        if answer.probabilities is not None:
            metadata["probabilities"] = answer.probabilities
    else:
        expected = NoulAnswer if isinstance(condition, ProbabilityBlockCondition) else ChoiceAnswer
        raise ValueError(f"Decision rule {rule!r} expected {expected.__name__}, got {type(answer).__name__}.")
    if answer.model is not None:
        metadata["model"] = answer.model
    if blocked:
        return RailOutcome.block(reason=f"Decision model flagged: {rule}", metadata=metadata)
    return RailOutcome.allow(metadata=metadata)


@action(is_system_action=True)
async def decision_model_check(
    source: str,
    text: str,
    rule: str,
    model_name: str,
    config: RailsConfig,
    decision_models: Mapping[str, DecisionModel],
    http_client: HTTPClient | None = None,
    **kwargs,
) -> RailOutcome:
    """Evaluate one named rule against the input or output text and apply its block condition.

    With ``fail_open`` disabled, HTTP 401/403 raises and other provider failures
    block the text. With it enabled, either failure allows the text.
    Configuration errors, including a missing configured credential, always raise.
    """
    if source not in ("input", "output"):
        raise ValueError("Decision model source must be input or output.")
    settings = config.rails.config.decision_model
    if settings is None or rule not in settings.rules:
        raise DecisionModelConfigurationError("The selected decision model rule is not configured.")
    model = decision_models.get(model_name)
    if model is None:
        raise DecisionModelConfigurationError(f"No decision model is configured with the name {model_name!r}.")
    selected_rule = settings.rules[rule]
    # Tool-call-only and empty turns have no text to screen or send to a provider.
    if not (text or "").strip():
        return RailOutcome.allow(metadata={"source": source, "rule": rule})
    spec = selected_rule.question
    if isinstance(spec, ChoiceQuestionConfig):
        question = ChoiceQuestion(spec.instructions, spec.choices)
    else:
        question = NoulQuestion(spec.instructions)
    try:
        answer = await model.decide(
            name=rule,
            question=question,
            state={"user_message" if source == "input" else "bot_message": text},
            http_client=http_client,
        )
    except DecisionModelAuthError:
        log.error("Decision model authentication failed.")
        if not settings.fail_open:
            raise
        log.warning("fail_open is enabled; allowing text despite the authentication failure.")
        return _failure_outcome(source, rule, True, "Decision model authentication failed.")
    except DecisionModelError:
        # Adapter exceptions can carry provider content; use a fixed public error.
        reason = "Decision model assessment failed."
        log.warning("%s %s text.", reason, "Allowing" if settings.fail_open else "Blocking")
        return _failure_outcome(source, rule, settings.fail_open, reason)

    return _apply_block_condition(source, rule, selected_rule.block_if, answer)
