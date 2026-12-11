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

"""Configured adapters for System One and OpenAI Decisions endpoints."""

import json
import logging
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from nemoguardrails.decisions.request import DecisionModelError, post_decision
from nemoguardrails.decisions.types import Answer, ChoiceAnswer, ChoiceQuestion, NoulAnswer, Question
from nemoguardrails.exceptions import InvalidModelConfigurationError
from nemoguardrails.http import HTTPClient

if TYPE_CHECKING:
    from nemoguardrails.rails.llm.config import Model

log = logging.getLogger(__name__)


class DecisionModelConfigurationError(InvalidModelConfigurationError):
    """Invalid model selection or missing credentials; never covered by fail_open."""


class DecisionParameters(BaseModel):
    """Connection settings for one deployment. Extra provider options go in the request body."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    base_url: str = Field(min_length=1)
    timeout: float = Field(default=10.0, gt=0, allow_inf_nan=False)
    verify_ssl: bool = True
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        try:
            parsed = urlsplit(value)
            valid = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.username is None
                and parsed.password is None
                and "?" not in value
                and "#" not in value
                and not any(char.isspace() for char in value)
            )
            parsed.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("base_url must be an absolute http(s) URL without credentials, query, or fragment")
        return value

    @field_validator("extra_body")
    @classmethod
    def _validate_extra_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = {
            "api_key",
            "api_key_env_var",
            "base_url",
            "timeout",
            "verify_ssl",
            "extra_body",
            "model",
            "model_name",
            "state",
            "questions",
            "input",
            "default_headers",
            "default_query",
            "max_attempts",
            "timeout_connect",
            "input_format",
        }
        if reserved.intersection(value):
            raise ValueError("Decision model parameters contain a reserved request or transport option.")
        return value


class OpenAIDecisionParameters(DecisionParameters):
    input_format: Literal["input_json", "text"] = "input_json"


class DecisionModel(ABC):
    """Adapter for one configured decision model deployment.

    Subclasses build the provider payload in ``_payload`` and decode its
    response in ``_answer``. The base class handles credentials and transport.
    """

    engine: ClassVar[str]
    parameter_type: ClassVar[type[DecisionParameters]] = DecisionParameters

    def __init__(self, *, model: str, parameters: dict[str, Any], api_key_env_var: str | None = None) -> None:
        self.parameters = self.parameter_type.model_validate(parameters)
        self.url = self._endpoint(self.parameters.base_url)
        self.model = model
        self.api_key_env_var = api_key_env_var
        if self.api_key_env_var is not None and not self.api_key_env_var.strip():
            raise DecisionModelConfigurationError("api_key_env_var must not be blank.")
        if self.api_key_env_var and urlsplit(self.url).scheme != "https":
            raise DecisionModelConfigurationError("base_url must use HTTPS when api_key_env_var is configured.")
        if not self.parameters.verify_ssl:
            log.warning("Decision model: TLS verification is disabled (verify_ssl is false).")

    async def decide(
        self, name: str, question: Question, state: dict[str, str], *, http_client: HTTPClient | None = None
    ) -> Answer:
        """Evaluate one named question against the supplied state.

        The rail passes its rule name as ``name`` and the text to assess in
        ``state`` under ``user_message`` for input or ``bot_message`` for output.
        A yes/no question returns a NoulAnswer. A choice question returns a
        ChoiceAnswer. The caller applies its blocking policy to that answer.

        A missing configured credential raises DecisionModelConfigurationError.
        Provider failures and invalid answers raise DecisionModelError.
        """
        api_key = None
        if self.api_key_env_var:
            api_key = os.environ.get(self.api_key_env_var)
            if not api_key:
                raise DecisionModelConfigurationError(
                    "The configured decision model API-key environment variable is unset."
                )
        payload = {**self.parameters.extra_body, "model": self.model, **self._payload(name, question, state)}
        body = await post_decision(
            self.url, payload, api_key, http_client, self.parameters.timeout, self.parameters.verify_ssl
        )
        return self._answer(body, name, question)

    @staticmethod
    @abstractmethod
    def _endpoint(base_url: str) -> str: ...

    @abstractmethod
    def _payload(self, name: str, question: Question, state: dict[str, str]) -> dict[str, Any]: ...

    @abstractmethod
    def _answer(self, body: dict, name: str, question: Question) -> Answer: ...


def resolved_model(body: dict) -> str | None:
    value = body.get("model")
    return value if isinstance(value, str) and value.strip() else None


def probability(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise DecisionModelError("Decision answer must contain a probability between zero and one.")
    return float(value)


def _choice_answer(question: ChoiceQuestion, answer: dict, distribution: Any, model: str | None) -> ChoiceAnswer:
    label = answer.get("choice")
    if not isinstance(label, str) or label not in question.choices:
        raise DecisionModelError("Decision model returned an undeclared choice.")
    if distribution is None:
        return ChoiceAnswer(label, model=model)
    if not isinstance(distribution, dict) or distribution.keys() != question.choices.keys():
        raise DecisionModelError("Decision probabilities must match the declared choices.")
    return ChoiceAnswer(label, {label: probability(score) for label, score in distribution.items()}, model)


def _v1_base_url(base_url: str) -> str:
    return base_url if urlsplit(base_url).path.endswith("/v1") else f"{base_url}/v1"


class SystemOneModel(DecisionModel):
    engine = "system_one"

    @staticmethod
    def _endpoint(base_url: str) -> str:
        return f"{_v1_base_url(base_url)}/systemone"

    def _payload(self, name: str, question: Question, state: dict[str, str]) -> dict[str, Any]:
        wire_question: dict[str, Any] = {"type": question.type, "instructions": question.instructions}
        if question.type == "choice":
            wire_question["criteria"] = question.choices
        return {"state": state, "questions": {name: wire_question}}

    def _answer(self, body: dict, name: str, question: Question) -> Answer:
        answers = body.get("answers")
        if not isinstance(answers, dict):
            raise DecisionModelError("Invalid decision model response: missing answers object.")
        answer = answers.get(name)
        if not isinstance(answer, dict):
            raise DecisionModelError(f"Missing decision answer for question '{name}'.")
        if question.type == "noul":
            if answer.get("type", "noul") != "noul":
                raise DecisionModelError("Unexpected decision answer type.")
            try:
                score = probability(answer.get("noul"))
            except DecisionModelError as err:
                raise DecisionModelError(f"Invalid noul answer for question '{name}'.") from err
            return NoulAnswer(score, resolved_model(body))
        if answer.get("type") != "choice":
            raise DecisionModelError("Expected a choice answer.")
        return _choice_answer(question, answer, answer.get("probabilities"), resolved_model(body))


class OpenAIDecisionsModel(DecisionModel):
    engine = "openai_decisions"
    parameter_type = OpenAIDecisionParameters

    @staticmethod
    def _endpoint(base_url: str) -> str:
        return f"{_v1_base_url(base_url)}/decisions"

    def _payload(self, name: str, question: Question, state: dict[str, str]) -> dict[str, Any]:
        evidence = (
            json.dumps(state, ensure_ascii=False)
            if isinstance(self.parameters, OpenAIDecisionParameters) and self.parameters.input_format == "text"
            else [{"role": "user", "content": [{"type": "input_json", "data": state}]}]
        )
        wire_question: dict[str, Any] = {"type": "predicate", "name": name, "instructions": question.instructions}
        if question.type == "choice":
            wire_question.update(
                type="choice",
                choices=[
                    {"value": label, "description": description} for label, description in question.choices.items()
                ],
            )
        return {"input": evidence, "questions": [wire_question]}

    def _answer(self, body: dict, name: str, question: Question) -> Answer:
        answers = body.get("answers")
        if body.get("status") not in (None, "completed") or not isinstance(answers, list) or len(answers) != 1:
            raise DecisionModelError("Expected a completed decision with one answer.")
        answer = answers[0]
        if not isinstance(answer, dict) or answer.get("name") != name:
            raise DecisionModelError("Unexpected decision answer name or type.")
        if question.type == "noul" and answer.get("type") == "predicate":
            return NoulAnswer(probability(answer.get("probability")), resolved_model(body))
        if question.type != "choice" or answer.get("type") != "choice":
            raise DecisionModelError("Unexpected decision answer type.")
        items = answer.get("probabilities")
        distribution = None
        if items is not None:
            if not isinstance(items, list):
                raise DecisionModelError("Expected a list of choice probabilities.")
            distribution = {}
            for item in items:
                if (
                    not isinstance(item, dict)
                    or not isinstance(label := item.get("value"), str)
                    or label in distribution
                ):
                    raise DecisionModelError("Invalid or duplicate choice probability.")
                distribution[label] = item.get("probability")
        return _choice_answer(question, answer, distribution, resolved_model(body))


DECISION_ADAPTERS: dict[str, type[DecisionModel]] = {
    adapter.engine: adapter for adapter in (SystemOneModel, OpenAIDecisionsModel)
}


def create_decision_model(config: "Model") -> DecisionModel:
    """Build an adapter for a configured native decision deployment."""
    adapter = DECISION_ADAPTERS[config.engine]
    if config.type in {"main", "embeddings", "jailbreak_detection"}:
        raise DecisionModelConfigurationError(f"{config.engine} requires a dedicated decision model type.")
    if config.mode != "chat" or (config.cache and config.cache.enabled):
        raise DecisionModelConfigurationError(
            f"{config.engine} does not support text-completion mode or model caching."
        )
    if not config.model or not config.model.strip():
        raise DecisionModelConfigurationError(f"A model name is required for decision deployment {config.type!r}.")
    return adapter(model=config.model, parameters=config.parameters, api_key_env_var=config.api_key_env_var)
