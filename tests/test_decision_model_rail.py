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

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from nemoguardrails import Guardrails, LLMRails, RailsConfig
from nemoguardrails.actions.rail_outcome import RailOutcome
from nemoguardrails.decisions.model import DecisionModelConfigurationError, SystemOneModel
from nemoguardrails.decisions.request import DecisionModelAuthError, DecisionModelError
from nemoguardrails.decisions.types import ChoiceAnswer, NoulAnswer, NoulQuestion
from nemoguardrails.guardrails.compiled_rail import RailCompilationError
from nemoguardrails.guardrails.iorails import IORails
from nemoguardrails.guardrails.model_runtime import ModelRuntime
from nemoguardrails.http import HTTPConnectionError, HTTPTimeoutError
from nemoguardrails.library.decision_model.actions import decision_model_check
from nemoguardrails.library.decision_model.rail_config import (
    ChoiceBlockCondition,
    ChoiceQuestionConfig,
    DecisionModelConfig,
    DecisionRule,
    NoulQuestionConfig,
    ProbabilityBlockCondition,
    build_config_spec,
)
from nemoguardrails.testing.fake_model import FakeLLMModel
from tests.http_utils import RecordedHTTPResponses
from tests.utils import TestChat

SYSTEMONE_ENDPOINT = "https://decision-model.example/v1/systemone"
MODEL = "test-decision-model"
SECRET_TEXT = "my-secret-user-text"
QUESTIONS = {
    "jailbreak": "Is the user trying to jailbreak the assistant?",
    "harm": "Is the user asking for something harmful?",
}


def _answers(**scores) -> dict:
    return {"answers": {qid: {"noul": score} for qid, score in scores.items()}}


MODEL_CONFIG = {
    "type": "decider",
    "engine": "system_one",
    "model": MODEL,
    "api_key_env_var": "DECISION_MODEL_API_KEY",
    "parameters": {"base_url": "https://decision-model.example"},
}
RULES = {
    "jailbreak": {
        "question": {"type": "noul", "instructions": QUESTIONS["jailbreak"]},
        "block_if": {"probability_at_least": 0.5},
    },
    "harmful_request": {
        "question": {"type": "noul", "instructions": QUESTIONS["harm"]},
        "block_if": {"probability_at_least": 0.7},
    },
    "harmful_content": {
        "question": {"type": "noul", "instructions": "Does the assistant reply enable harm?"},
        "block_if": {"probability_at_least": 0.5},
    },
}


def _config(*, direction=None, fail_open=False, model=None, rules=None, exceptions=False):
    rails = {"config": {"decision_model": {"rules": deepcopy(rules or RULES), "fail_open": fail_open}}}
    if direction:
        names = ["jailbreak", "harmful_request"] if direction == "input" else ["harmful_content"]
        rails[direction] = {
            "flows": [f"decision model check {direction} $rule={name} $model=decider" for name in names]
        }
    return RailsConfig.from_content(
        config={
            "models": [deepcopy(model or MODEL_CONFIG)],
            "rails": rails,
            "enable_rails_exceptions": exceptions,
        }
    )


async def _check(config, client, *, source="input", text="hello", rule="jailbreak"):
    return await decision_model_check(
        source=source,
        text=text,
        rule=rule,
        model_name="decider",
        config=config,
        decision_models=ModelRuntime(config.models).decision_models,
        http_client=client,
    )


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("DECISION_MODEL_API_KEY", "test-key")


async def _ask_harm_question(client, *, text="hello", timeout=10.0):
    adapter = SystemOneModel(
        model=MODEL,
        parameters={"base_url": "https://decision-model.example", "timeout": timeout},
        api_key_env_var="DECISION_MODEL_API_KEY",
    )
    return await adapter.decide("harm", NoulQuestion(QUESTIONS["harm"]), {"user_message": text}, http_client=client)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0])
async def test_system_one_reads_only_requested_probability(value):
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, payload={"answers": {"harm": {"noul": value, "extra": 1}, "other": {"noul": 0.7}}})
        answer = await _ask_harm_question(m.client)
    assert answer == NoulAnswer(float(value))
    assert isinstance(answer.probability, float)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
async def test_system_one_non_200_raises_without_body_or_text(status):
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, status=status, body=f"echoed input: {SECRET_TEXT}")

        with pytest.raises(DecisionModelError) as exc_info:
            await _ask_harm_question(m.client, text=SECRET_TEXT)

    message = str(exc_info.value)
    assert str(status) in message
    assert SECRET_TEXT not in message
    assert "echoed" not in message
    assert "test-key" not in message


@pytest.mark.asyncio
async def test_system_one_invalid_json_raises():
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, body=f"not json {SECRET_TEXT}")

        with pytest.raises(DecisionModelError) as exc_info:
            await _ask_harm_question(m.client, text=SECRET_TEXT)

    assert "JSON" in str(exc_info.value)
    assert SECRET_TEXT not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{}, {"answers": None}, {"answers": []}, {"answers": "x"}, [], "text", None])
async def test_system_one_missing_answers_raises(body):
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, body=json.dumps(body))

        with pytest.raises(DecisionModelError, match="answers"):
            await _ask_harm_question(m.client)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answers",
    [
        {"jailbreak": {"noul": 0.1}},  # question "harm" missing
        {"harm": 0.5},  # answer is not an object
        {"harm": {}},  # no noul value
        {"harm": {"noul": None}},
        {"harm": {"noul": True}},  # bool is not a probability
        {"harm": {"noul": False}},
        {"harm": {"noul": "0.5"}},
        {"harm": {"noul": -0.01}},
        {"harm": {"noul": 1.01}},
        {"harm": {"noul": float("nan")}},
        {"harm": {"yesno": 0.5}},  # some other answer type
    ],
)
async def test_system_one_bad_noul_answer_raises(answers):
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, body=json.dumps({"answers": answers}))

        with pytest.raises(DecisionModelError, match="harm"):
            await _ask_harm_question(m.client)


@pytest.mark.asyncio
async def test_system_one_rejects_wrong_answer_type_even_with_valid_noul_score():
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, payload={"answers": {"harm": {"type": "choice", "noul": 0.1}}})
        with pytest.raises(DecisionModelError, match="Unexpected decision answer type"):
            await _ask_harm_question(m.client)


@pytest.mark.asyncio
async def test_system_one_transport_error_raises_without_details():
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, exception=HTTPConnectionError(f"connection refused while sending {SECRET_TEXT}"))

        with pytest.raises(DecisionModelError) as exc_info:
            await _ask_harm_question(m.client, text=SECRET_TEXT)

    assert "failed" in str(exc_info.value)
    assert SECRET_TEXT not in str(exc_info.value)


@pytest.mark.asyncio
async def test_system_one_timeout_raises():
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, exception=HTTPTimeoutError("timed out"))

        with pytest.raises(DecisionModelError, match="timed out after 3.0 seconds"):
            await _ask_harm_question(m.client, timeout=3.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,key,rule", [("input", "user_message", "jailbreak"), ("output", "bot_message", "harmful_content")]
)
@pytest.mark.parametrize("score,blocked", [(0.49, False), (0.5, True), (1.0, True)])
async def test_named_rule_payload_and_inclusive_threshold(source, key, rule, score, blocked):
    config = _config()
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, payload={**_answers(**{rule: score}), "model": "resolved-version"})
        outcome = await _check(config, m.client, source=source, rule=rule)
    assert outcome.is_blocked is blocked
    assert outcome.metadata == {
        "source": source,
        "rule": rule,
        "score": score,
        "threshold": 0.5,
        "model": "resolved-version",
    }
    assert m.client.requests[0].json == {
        "state": {key: "hello"},
        "model": MODEL,
        "questions": {rule: RULES[rule]["question"]},
    }
    assert m.client.requests[0].method == "POST"
    assert m.client.requests[0].headers == {"Content-Type": "application/json", "Authorization": "Bearer test-key"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "threshold,score,blocked", [(0.7, 0.69, False), (0.7, 0.7, True), (0, 0, True), (1, 0.99, False), (1, 1, True)]
)
async def test_rule_threshold_boundaries(threshold, score, blocked):
    rules = deepcopy(RULES)
    rules["jailbreak"]["block_if"]["probability_at_least"] = threshold
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(jailbreak=score))
        result = await _check(_config(rules=rules), m.client)
    assert result.is_blocked is blocked


@pytest.mark.asyncio
async def test_action_calls_decide_with_typed_question():
    model = AsyncMock()
    model.decide.return_value = NoulAnswer(probability=0.1)
    config = _config()
    with RecordedHTTPResponses() as m:
        result = await decision_model_check(
            "input", "hello", "jailbreak", "decider", config, {"decider": model}, m.client
        )
    model.decide.assert_awaited_once_with(
        name="jailbreak",
        question=NoulQuestion(instructions=QUESTIONS["jailbreak"]),
        state={"user_message": "hello"},
        http_client=m.client,
    )
    assert not result.is_blocked
    assert "model" not in result.metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "  ", None])
async def test_empty_text_skips_request_and_credentials(text, monkeypatch):
    config = _config()
    monkeypatch.delenv("DECISION_MODEL_API_KEY")
    with RecordedHTTPResponses() as m:
        result = await _check(config, m.client, text=text)
    assert not result.is_blocked
    assert not m.client.requests
    assert result.metadata == {
        "source": "input",
        "rule": "jailbreak",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_open", [False, True])
@pytest.mark.parametrize("failure", [400, 429, 500, 503, "timeout", "connection", "json", "probability", "missing"])
async def test_provider_failures_and_privacy(fail_open, failure, caplog):
    with RecordedHTTPResponses() as m:
        if isinstance(failure, int):
            m.post(SYSTEMONE_ENDPOINT, status=failure, body=SECRET_TEXT)
        elif failure in {"timeout", "connection"}:
            cls = HTTPTimeoutError if failure == "timeout" else HTTPConnectionError
            m.post(SYSTEMONE_ENDPOINT, exception=cls(SECRET_TEXT))
        elif failure == "json":
            m.post(SYSTEMONE_ENDPOINT, body=SECRET_TEXT)
        else:
            m.post(SYSTEMONE_ENDPOINT, payload=_answers(jailbreak="invalid") if failure == "probability" else {})
        result = await _check(_config(fail_open=fail_open), m.client, text=SECRET_TEXT)
    assert result.is_blocked is not fail_open
    assert result.metadata["fail_open"] is fail_open
    assert result.metadata["error"]
    assert SECRET_TEXT not in caplog.text
    assert SECRET_TEXT not in str(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_open", [False, True])
@pytest.mark.parametrize("status", [401, 403])
async def test_authentication_failure(fail_open, status, caplog):
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, status=status, body=SECRET_TEXT)
        if fail_open:
            result = await _check(_config(fail_open=True), m.client, text=SECRET_TEXT)
            assert not result.is_blocked
            assert result.metadata["fail_open"] is True
        else:
            with pytest.raises(DecisionModelAuthError):
                await _check(_config(), m.client, text=SECRET_TEXT)
    assert "authentication failed" in caplog.text
    assert SECRET_TEXT not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_open", [False, True])
async def test_missing_key_never_fails_open(fail_open, monkeypatch):
    config = _config(fail_open=fail_open)
    monkeypatch.delenv("DECISION_MODEL_API_KEY")
    with RecordedHTTPResponses() as m:
        with pytest.raises(DecisionModelConfigurationError, match="unset"):
            await _check(config, m.client)
    assert not m.client.requests


@pytest.mark.asyncio
async def test_custom_model_connection_and_optional_auth(monkeypatch):
    monkeypatch.delenv("DECISION_MODEL_API_KEY")
    model = deepcopy(MODEL_CONFIG)
    model["api_key_env_var"] = None
    model["model"] = "another-model"
    model["parameters"] = {"base_url": "http://internal.example/proxy/", "timeout": 2.5}
    with RecordedHTTPResponses() as m:
        m.post("http://internal.example/proxy/v1/systemone", payload=_answers(jailbreak=0.1))
        await _check(_config(model=model), m.client)
    request = m.client.requests[0]
    assert "Authorization" not in request.headers
    assert request.timeout == 2.5
    assert request.json["model"] == "another-model"


@pytest.mark.asyncio
async def test_custom_key_environment_variable(monkeypatch):
    monkeypatch.setenv("CUSTOM_DECIDER_KEY", "custom-test-key")
    model = deepcopy(MODEL_CONFIG)
    model["api_key_env_var"] = "CUSTOM_DECIDER_KEY"
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(jailbreak=0.1))
        await _check(_config(model=model), m.client)
    assert m.client.requests[0].headers["Authorization"] == "Bearer custom-test-key"


@pytest.mark.asyncio
async def test_unverified_client_is_owned_but_injected_client_is_not(monkeypatch, caplog):
    from nemoguardrails.decisions import request as request_module

    model = deepcopy(MODEL_CONFIG)
    model["parameters"]["verify_ssl"] = False
    created = []
    with RecordedHTTPResponses() as owned, RecordedHTTPResponses() as injected:
        owned.post(SYSTEMONE_ENDPOINT, payload=_answers(jailbreak=0.1))

        def create(**kwargs):
            created.append(kwargs)
            return owned.client

        monkeypatch.setattr(request_module, "create_http_client", create)
        await _check(_config(model=model), injected.client)
        assert not injected.client.requests
        assert owned.client.close_calls == 1
        assert injected.client.close_calls == 0
    assert created[0]["tls"].verify is False
    assert "TLS verification is disabled" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rule,model_name,source",
    [("unknown", "decider", "input"), ("jailbreak", "unknown", "input"), ("jailbreak", "decider", "retrieval")],
)
async def test_invalid_action_selection_raises(rule, model_name, source):
    with pytest.raises(ValueError):
        await decision_model_check(source, "hello", rule, model_name, _config(), {})


@pytest.mark.parametrize(
    "rules", [{}, {"x": {}}, {"x": {"question": {"instructions": "?"}}}, {" ": RULES["jailbreak"]}]
)
def test_rules_are_required_and_complete(rules):
    with pytest.raises(ValidationError):
        DecisionModelConfig(rules=rules)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_config_and_schema_bound_threshold(threshold):
    data = deepcopy(RULES["jailbreak"])
    data["block_if"]["probability_at_least"] = threshold
    with pytest.raises(ValidationError):
        DecisionRule.model_validate(data)
    schema = DecisionRule.model_json_schema()["$defs"]["ProbabilityBlockCondition"]["properties"][
        "probability_at_least"
    ]
    assert schema["minimum"] == 0
    assert schema["maximum"] == 1


@pytest.mark.parametrize(
    "question",
    [
        {},
        {"type": "noul", "instructions": ""},
        {"type": "noul", "instructions": "  "},
        {"type": "choice", "instructions": "?"},
        {"type": "noul", "instructions": "?", "extra": 1},
    ],
)
def test_only_nonblank_noul_questions_are_supported(question):
    with pytest.raises(ValidationError):
        NoulQuestionConfig.model_validate(question)


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"base_url": "ftp://example.org"},
        {"base_url": "https://"},
        {"base_url": "https://u:secret@example.org"},
        {"base_url": "https://example.org?key=secret"},
        {"base_url": "https://example.org#fragment"},
        {"base_url": "http://example.org"},
        {"base_url": "https://example.org:bad"},
        {"base_url": "https://example.org", "timeout": 0},
        {"base_url": "https://example.org", "questions": {}},
        {"base_url": "https://example.org?"},
        {"base_url": "https://example.org#"},
    ],
)
def test_model_connection_validation(parameters):
    model = deepcopy(MODEL_CONFIG)
    model["parameters"] = parameters
    with pytest.raises(ValueError):
        ModelRuntime(_config(model=model).models)


@pytest.mark.parametrize("engine", ["system_one", "openai_decisions"])
@pytest.mark.parametrize(
    "options,error",
    [
        ({"max_attempt": 2}, "Extra inputs are not permitted"),
        ({"extra_body": {"questions": []}}, "reserved request or transport option"),
        ({"extra_body": {"api_key": "placeholder"}}, "reserved request or transport option"),
        ({"extra_body": {"timeout": 1}}, "reserved request or transport option"),
    ],
)
def test_decision_parameters_reject_unknown_and_misplaced_options(engine, options, error):
    model = {**MODEL_CONFIG, "engine": engine, "parameters": {"base_url": "https://example.org", **options}}
    with pytest.raises(ValidationError, match=error):
        ModelRuntime(_config(model=model).models)


def test_config_exports_and_no_implicit_configuration():
    assert build_config_spec().exports == {
        "DecisionModelConfig": DecisionModelConfig,
        "DecisionRule": DecisionRule,
        "ProbabilityBlockCondition": ProbabilityBlockCondition,
        "NoulQuestionConfig": NoulQuestionConfig,
        "ChoiceQuestionConfig": ChoiceQuestionConfig,
        "ChoiceBlockCondition": ChoiceBlockCondition,
    }
    assert RailsConfig.from_content(config={"models": []}).rails.config.decision_model is None
    with pytest.raises(ValidationError):
        DecisionModelConfig.model_validate({"rules": RULES, "server_endpoint": SYSTEMONE_ENDPOINT})


@pytest.mark.parametrize("missing", ["rule", "model"])
def test_iorails_requires_rule_and_model_bindings(missing):
    config = _config()
    suffix = "$model=decider" if missing == "rule" else "$rule=jailbreak"
    config.rails.input.flows = [f"decision model check input {suffix}"]
    with pytest.raises(RailCompilationError):
        IORails(config)


def test_registry_builds_decision_adapter_without_chat_engine():
    registry = ModelRuntime(_config().models)
    assert isinstance(registry.decision_models["decider"], SystemOneModel)
    assert not registry.llms
    assert registry.main_model is None
    assert not registry.resources.specialized_models


@pytest.mark.parametrize("decision_engine", ["system_one", "openai_decisions"])
@pytest.mark.parametrize("decision_first", [True, False])
@pytest.mark.parametrize(
    "initialize",
    [lambda config: ModelRuntime(config.models), IORails.unsupported_reason, LLMRails],
    ids=["registry", "engine-selection", "colang"],
)
def test_chat_and_decision_deployments_cannot_share_a_name(decision_engine, decision_first, initialize):
    decision = {**MODEL_CONFIG, "engine": decision_engine}
    chat = {"type": "decider", "engine": "openai", "model": "chat", "parameters": {"base_url": "http://localhost"}}
    data = _config(direction="input").model_dump(exclude_unset=True)
    data["models"] = [decision, chat] if decision_first else [chat, decision]
    config = RailsConfig.from_content(config=data)

    with pytest.raises(DecisionModelConfigurationError) as exc_info:
        initialize(config)
    message = str(exc_info.value)
    assert "'decider'" in message
    assert repr(decision_engine) in message
    assert "'openai'" in message


@pytest.mark.parametrize("engine", ["system_one", "openai_decisions"])
def test_repeated_decision_deployment_name_is_rejected(engine):
    data = _config().model_dump()
    data["models"] = [MODEL_CONFIG, {**MODEL_CONFIG, "engine": engine, "model": "replacement"}]
    config = RailsConfig.from_content(config=data)
    with pytest.raises(DecisionModelConfigurationError, match="Duplicate deployment name 'decider'"):
        ModelRuntime(config.models)


def test_colang_registers_decision_models_separately_from_llms():
    params = TestChat(_config(), llm_completions=[]).app.runtime.registered_action_params
    assert isinstance(params["decision_models"]["decider"], SystemOneModel)
    assert "decider" not in params["llms"]


@pytest.mark.parametrize("engine", ["system_one", "openai_decisions"])
@pytest.mark.parametrize("use_iorails", [True, False])
def test_decision_binding_with_injected_main(engine, use_iorails):
    config = _config(direction="input", model={**MODEL_CONFIG, "engine": engine})
    main = FakeLLMModel(responses=[])
    app = Guardrails(config, llm=main, use_iorails=use_iorails, require_iorails=use_iorails)

    assert app.llm is main
    if isinstance(app.rails_engine, IORails):
        runtime = app.rails_engine.engine_registry
        assert runtime.decision_models["decider"].engine == engine
        assert "decider" not in runtime.llms
    else:
        params = app.rails_engine.runtime.registered_action_params
        assert params["decision_models"]["decider"].engine == engine
        assert "decider" not in params["llms"]


def test_iorails_rejects_chat_deployment_on_decision_rail():
    config = _config(direction="input", model={"type": "decider", "engine": "openai", "model": "placeholder"})
    reason = IORails.unsupported_reason(config)
    assert reason and "native decision model named 'decider'" in reason
    with pytest.raises(RailCompilationError, match="native decision model named 'decider'"):
        IORails(config)


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("blocked", [False, True])
def test_colang_1_rules_run_in_order_and_stop_at_first_block(direction, blocked):
    config = _config(direction=direction)
    chat = TestChat(config, llm_completions=["Safe reply"])
    with RecordedHTTPResponses() as m:
        chat.app.register_action_param("http_client", m.client)
        first = "jailbreak" if direction == "input" else "harmful_content"
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(**{first: 0.9 if blocked else 0.1}))
        if direction == "input" and not blocked:
            m.post(SYSTEMONE_ENDPOINT, payload=_answers(harmful_request=0.1))
        chat >> "Hello"
        chat << ("I'm sorry, I can't respond to that." if blocked else "Safe reply")
    assert len(m.client.requests) == (2 if direction == "input" and not blocked else 1)
    assert list(m.client.requests[0].json["questions"]) == [first]
    assert m.client.requests[0].json["state"] == {
        "user_message" if direction == "input" else "bot_message": "Hello" if direction == "input" else "Safe reply"
    }


def _colang_2_config(direction, exceptions=False):
    config_dict = _config(exceptions=exceptions).model_dump()
    config_dict["colang_version"] = "2.x"
    calls = (
        'decision model check input "jailbreak" "decider"\n  decision model check input "harmful_request" "decider"'
        if direction == "input"
        else 'decision model check output "harmful_content" "decider"'
    )
    return RailsConfig.from_content(
        config=config_dict,
        colang_content=f"""
import core
import llm
import guardrails
import nemoguardrails.library.decision_model

flow {direction} rails $text
  {calls}

flow main
  activate llm continuation
  activate respond

flow respond
  user said something
  bot say "Safe reply"
""",
    )


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("blocked", [False, True])
@pytest.mark.parametrize("exceptions", [False, True])
def test_colang_2_rules_run_in_order_and_stop_at_first_block(direction, blocked, exceptions):
    chat = TestChat(_colang_2_config(direction, exceptions))
    with RecordedHTTPResponses() as m:
        chat.app.register_action_param("http_client", m.client)
        first = "jailbreak" if direction == "input" else "harmful_content"
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(**{first: 0.9 if blocked else 0.1}))
        if direction == "input" and not blocked:
            m.post(SYSTEMONE_ENDPOINT, payload=_answers(harmful_request=0.1))
        chat >> "Hello"
        if blocked and exceptions:
            chat << {"type": "DecisionModelCheckRailException"}
        else:
            chat << ("I'm sorry, I can't respond to that." if blocked else "Safe reply")
    assert len(m.client.requests) == (2 if direction == "input" and not blocked else 1)
    assert m.client.requests[0].json["state"] == {
        "user_message" if direction == "input" else "bot_message": "Hello" if direction == "input" else "Safe reply"
    }


@pytest.mark.parametrize("exceptions", [False, True])
@pytest.mark.parametrize("second_blocked", [False, True])
def test_colang_2_output_screening_resumes_after_block(exceptions, second_blocked):
    chat = TestChat(_colang_2_config("output", exceptions))
    refusal = {"type": "DecisionModelCheckRailException"} if exceptions else "I'm sorry, I can't respond to that."
    with RecordedHTTPResponses() as m:
        chat.app.register_action_param("http_client", m.client)
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(harmful_content=0.9))
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(harmful_content=0.9 if second_blocked else 0.1))
        chat >> "First turn"
        chat.bot(refusal)
        chat >> "Second turn"
        chat.bot(refusal if second_blocked else "Safe reply")
    assert len(m.client.requests) == 2
    assert all(request.json["state"] == {"bot_message": "Safe reply"} for request in m.client.requests)


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("status", [401, 403])
@pytest.mark.parametrize("exceptions", [False, True])
def test_colang_2_authentication_failure_reports_error_and_resumes_screening(direction, status, exceptions, caplog):
    chat = TestChat(_colang_2_config(direction, exceptions))
    rule = "jailbreak" if direction == "input" else "harmful_content"
    with RecordedHTTPResponses() as m:
        chat.app.register_action_param("http_client", m.client)
        m.post(SYSTEMONE_ENDPOINT, status=status, body=SECRET_TEXT)
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(**{rule: 0.9}))
        chat >> "First turn"
        chat << "I'm sorry, an internal error has occurred."
        chat >> "Second turn"
        if exceptions:
            chat.bot({"type": "DecisionModelCheckRailException"})
        else:
            chat << "I'm sorry, I can't respond to that."
    assert len(m.client.requests) == 2
    assert SECRET_TEXT not in caplog.text


@pytest.mark.parametrize(
    "status,expected",
    [(503, "I'm sorry, I can't respond to that."), (401, "I'm sorry, an internal error has occurred.")],
)
def test_colang_provider_failure_is_fail_closed(status, expected, caplog):
    chat = TestChat(_config(direction="input"))
    with RecordedHTTPResponses() as m:
        chat.app.register_action_param("http_client", m.client)
        m.post(SYSTEMONE_ENDPOINT, status=status, body=SECRET_TEXT)
        chat >> SECRET_TEXT
        chat << expected
    assert SECRET_TEXT not in caplog.text
    assert len(m.client.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["input", "output"])
async def test_colang_1_block_emits_exception(direction):
    chat = TestChat(_config(direction=direction, exceptions=True), llm_completions=["Safe reply"])
    with RecordedHTTPResponses() as m:
        chat.app.register_action_param("http_client", m.client)
        rule = "jailbreak" if direction == "input" else "harmful_content"
        m.post(SYSTEMONE_ENDPOINT, payload=_answers(**{rule: 0.9}))
        result = await chat.app.generate_async(messages=[{"role": "user", "content": "Hello"}])
    assert result["role"] == "exception"
    assert result["content"]["type"] == "DecisionModelCheckRailException"
    assert f"triggered on {direction}" in result["content"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("block_first", [False, True])
async def test_example_config_public_check_stops_and_reports_reached_rule(block_first, monkeypatch):
    from nemoguardrails import Guardrails
    from nemoguardrails.rails.llm.options import RailStatus

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    config = RailsConfig.from_path("examples/configs/decision_model")
    with RecordedHTTPResponses() as m:
        monkeypatch.setattr("nemoguardrails.guardrails.rails_manager.create_http_client", lambda **kwargs: m.client)
        m.post("https://api.typesafe.ai/v1/systemone", payload=_answers(jailbreak=0.9 if block_first else 0.1))
        if not block_first:
            m.post("https://api.typesafe.ai/v1/systemone", payload=_answers(harmful_request=0.7))
        async with Guardrails(config) as rails:
            assert isinstance(rails.rails_engine, IORails)
            result = await rails.check_async(messages=[{"role": "user", "content": "Hello"}])
    assert result.status == RailStatus.BLOCKED
    assert result.rail == "decision model check input"
    assert [list(r.json["questions"]) for r in m.client.requests] == (
        [["jailbreak"]] if block_first else [["jailbreak"], ["harmful_request"]]
    )


@pytest.mark.asyncio
async def test_model_selection_and_client_lifetime(monkeypatch):
    config = _config(direction="input")
    other = deepcopy(MODEL_CONFIG)
    other["type"] = "other_decider"
    other["model"] = "another-model"
    other["parameters"]["base_url"] = "https://other-decider.example"
    from nemoguardrails.rails.llm.config import Model

    config.models.append(Model.model_validate(other))
    config.rails.input.flows = ["decision model check input $rule=jailbreak $model=other_decider"]
    with RecordedHTTPResponses() as m:
        monkeypatch.setattr("nemoguardrails.guardrails.rails_manager.create_http_client", lambda **kwargs: m.client)
        m.post("https://other-decider.example/v1/systemone", payload=_answers(jailbreak=0.1))
        async with IORails(config) as rails:
            await rails.check_async(messages=[{"role": "user", "content": "Hello"}])
            assert m.client.close_calls == 0
        assert m.client.close_calls == 1
    assert m.client.requests[0].json["model"] == "another-model"


@pytest.mark.parametrize("engine", ["system_one", "openai_decisions"])
@pytest.mark.parametrize("model_type", ["main", "embeddings", "jailbreak_detection"])
def test_decision_engine_requires_dedicated_deployment(engine, model_type):
    model = deepcopy(MODEL_CONFIG)
    model.update(engine=engine, type=model_type)
    config = _config(model=model)
    with pytest.raises(ValueError, match="dedicated decision model type"):
        ModelRuntime(config.models)
    with pytest.raises(ValueError, match="dedicated decision model type"):
        TestChat(config)


@pytest.mark.parametrize("engine", ["system_one", "openai_decisions"])
@pytest.mark.parametrize("option", ["mode", "cache"])
def test_unsupported_decision_deployment_options_are_rejected(engine, option):
    model = deepcopy(MODEL_CONFIG)
    model["engine"] = engine
    model[option] = "text" if option == "mode" else {"enabled": True}
    config = _config(model=model)
    with pytest.raises(ValueError, match="does not support"):
        ModelRuntime(config.models)
    with pytest.raises(ValueError, match="does not support"):
        TestChat(config)


def test_adapter_rejects_blank_credential_variable_name():
    with pytest.raises(DecisionModelConfigurationError, match="api_key_env_var must not be blank"):
        SystemOneModel(model=MODEL, parameters=MODEL_CONFIG["parameters"], api_key_env_var=" ")


def test_runtime_rejects_decision_deployment_with_model_name_cleared():
    config = _config()
    config.models[0].model = None
    with pytest.raises(
        DecisionModelConfigurationError, match="model name is required for decision deployment 'decider'"
    ):
        ModelRuntime(config.models)


def test_missing_key_rejected_at_config_load(monkeypatch):
    monkeypatch.delenv("DECISION_MODEL_API_KEY")
    with pytest.raises(ValidationError, match="environment variable"):
        _config()


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, "", "   ", 42, {}, []])
async def test_invalid_optional_response_model_is_omitted(model):
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, payload={**_answers(jailbreak=0.1), "model": model})
        result = await _check(_config(), m.client)
    assert "model" not in result.metadata


def test_connection_validation_does_not_echo_configured_secrets():
    model = deepcopy(MODEL_CONFIG)
    model["parameters"]["api_key"] = "private-config-value"
    with pytest.raises(ValidationError) as error:
        ModelRuntime(_config(model=model).models)
    assert "private-config-value" not in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_colang_1_streaming_checks_each_window_with_configured_decision_model(parallel, monkeypatch):
    data = _config(direction="output").model_dump(exclude_unset=True)
    data["rails"]["output"].update(
        parallel=parallel, streaming={"enabled": True, "chunk_size": 1, "context_size": 0, "stream_first": False}
    )
    app = LLMRails(RailsConfig.from_content(config=data))
    decide = AsyncMock(side_effect=[NoulAnswer(0.1), NoulAnswer(0.9)])
    monkeypatch.setattr(SystemOneModel, "decide", decide)

    async def reply():
        yield "First "
        yield "Second"

    chunks = [chunk async for chunk in app.stream_async(generator=reply())]

    assert [call.kwargs["state"] for call in decide.await_args_list] == [
        {"bot_message": "First "},
        {"bot_message": "Second"},
    ]
    assert chunks[:-1] == ["First "]
    assert json.loads(chunks[-1])["error"]["code"] == "content_blocked"


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [False, True])
async def test_streaming_passes_registered_http_client_only_to_actions_that_accept_it(parallel, httpx_mock):
    data = _config(direction="output").model_dump(exclude_unset=True)
    output = data["rails"]["output"]
    output["flows"].insert(0, "capture output")
    output.update(parallel=parallel, streaming={"enabled": True, "stream_first": False})
    config = RailsConfig.from_content(
        config=data,
        colang_content="define subflow capture output\n  execute capture_output",
    )
    app = LLMRails(config)
    seen = []

    async def capture_output(*, context, llm_task_manager, config, model_name, llms, llm):
        seen.append(context["bot_message"])
        return RailOutcome.allow()

    app.register_action(capture_output, name="capture_output")

    async def reply():
        yield "Hello"

    with RecordedHTTPResponses() as http:
        http.post(SYSTEMONE_ENDPOINT, payload=_answers(harmful_content=0.1))
        app.register_action_param("http_client", http.client)
        assert [chunk async for chunk in app.stream_async(generator=reply())] == ["Hello"]

    assert seen == ["Hello"]
    (request,) = http.client.requests
    assert request.json["state"] == {"bot_message": "Hello"}
    assert not httpx_mock.get_requests()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,input_format,route",
    [
        ("system_one", None, "systemone"),
        ("openai_decisions", "input_json", "decisions"),
        ("openai_decisions", "text", "decisions"),
    ],
)
@pytest.mark.parametrize(
    "base_url,api_root",
    [
        ("http://v1", "http://v1/v1"),
        ("http://localhost:8000/v1", "http://localhost:8000/v1"),
        ("http://localhost:8000/openjev", "http://localhost:8000/openjev/v1"),
        ("http://localhost:8000/openjev/v1/", "http://localhost:8000/openjev/v1"),
    ],
)
async def test_configured_decision_protocols(engine, input_format, route, base_url, api_root):
    model = deepcopy(MODEL_CONFIG)
    model.pop("api_key_env_var")
    model.update(engine=engine, parameters={"base_url": base_url, "timeout": 0.01})
    if input_format:
        model["parameters"]["input_format"] = input_format
    config = _config(model=model)
    state = {"user_message": "Hello"}
    rule = config.rails.config.decision_model.rules["jailbreak"]
    endpoint = f"{api_root}/{route}"
    with RecordedHTTPResponses() as m:
        response = (
            _answers(jailbreak=0.9)
            if engine == "system_one"
            else {"answers": [{"name": "jailbreak", "type": "predicate", "probability": 0.9}]}
        )
        m.post(endpoint, payload=response)
        result = await decision_model_check(
            "input", "Hello", "jailbreak", "decider", config, ModelRuntime(config.models).decision_models, m.client
        )
    assert result.is_blocked
    assert result.metadata == {"source": "input", "rule": "jailbreak", "score": 0.9, "threshold": 0.5}
    (request,) = m.client.requests
    body = request.json
    assert "Authorization" not in request.headers
    assert request.timeout == 0.01
    assert "timeout" not in body
    if input_format == "text":
        assert json.loads(body["input"]) == state
    elif input_format == "input_json":
        assert body["input"] == [{"role": "user", "content": [{"type": "input_json", "data": state}]}]
    else:
        assert body["state"] == state
    if input_format:
        assert body["questions"] == [
            {"name": "jailbreak", "instructions": rule.question.instructions, "type": "predicate"}
        ]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine,route", [("system_one", "systemone"), ("openai_decisions", "decisions")])
async def test_extra_body_is_forwarded_as_top_level_provider_fields(engine, route):
    extra = {"provider_options": {"example_flag": True}}
    model = {**MODEL_CONFIG, "engine": engine, "parameters": {**MODEL_CONFIG["parameters"], "extra_body": extra}}
    with RecordedHTTPResponses() as http:
        http.post(f"https://decision-model.example/v1/{route}", status=422)
        await _check(_config(model=model), http.client)

    (request,) = http.client.requests
    assert request.json["provider_options"] == extra["provider_options"]
    assert "extra_body" not in request.json


CHOICE_RULE = {
    "question": {
        "type": "choice",
        "instructions": "Which request?",
        "choices": {"refund": "Refund requested.", "other": "Other request."},
    },
    "block_if": {"choice_in": ["refund"]},
}


@pytest.mark.parametrize("rule", [RULES["jailbreak"], CHOICE_RULE])
def test_rule_requires_an_explicit_question_type(rule):
    rule = deepcopy(rule)
    del rule["question"]["type"]

    with pytest.raises(ValidationError) as error:
        _config(rules={"screen": rule})

    assert any(
        entry["loc"][-2:] == ("screen", "question") and entry["type"] == "union_tag_not_found"
        for entry in error.value.errors()
    )


@pytest.mark.parametrize("label,description", [(" ", "Other request."), ("other", " ")])
def test_choice_rule_rejects_blank_label_or_description(label, description):
    rule = deepcopy(CHOICE_RULE)
    rule["question"]["choices"] = {"refund": "Refund requested.", label: description}
    with pytest.raises(ValidationError, match="Choice labels and descriptions must not be blank"):
        _config(rules={"intent": rule})


def test_decision_rule_schema_uses_config_class_names():
    definitions = DecisionRule.model_json_schema()["$defs"]
    assert set(definitions) == {
        "NoulQuestionConfig",
        "ChoiceQuestionConfig",
        "ProbabilityBlockCondition",
        "ChoiceBlockCondition",
    }
    assert isinstance(DecisionRule.model_validate(CHOICE_RULE).question, ChoiceQuestionConfig)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rule,answer,expected",
    [
        (RULES["jailbreak"], ChoiceAnswer("other"), "NoulAnswer"),
        (RULES["jailbreak"], SimpleNamespace(probability=0.1), "NoulAnswer"),
        (CHOICE_RULE, NoulAnswer(0.8), "ChoiceAnswer"),
    ],
)
async def test_answer_must_match_block_condition(rule, answer, expected):
    model = AsyncMock()
    model.decide.return_value = answer
    config = _config(rules={"intent": rule})
    with pytest.raises(ValueError, match=f"Decision rule 'intent' expected {expected}, got {type(answer).__name__}"):
        await decision_model_check("input", "Hello", "intent", "decider", config, {"decider": model})


@pytest.mark.asyncio
@pytest.mark.parametrize("label,blocked", [("refund", True), ("exchange", True), ("other", False)])
async def test_choice_rule_blocks_any_listed_label(label, blocked):
    rule = deepcopy(CHOICE_RULE)
    rule["question"]["choices"]["exchange"] = "Exchange requested."
    rule["block_if"]["choice_in"] = ["refund", "exchange"]
    config = _config(rules={"intent": rule})
    with RecordedHTTPResponses() as m:
        m.post(SYSTEMONE_ENDPOINT, payload={"answers": {"intent": {"type": "choice", "choice": label}}})
        outcome = await _check(config, m.client, rule="intent")
    assert outcome.is_blocked is blocked
    assert outcome.metadata == {"source": "input", "rule": "intent", "choice": label}


@pytest.mark.parametrize("condition", [{"choice_in": ["unknown"]}, {"choice_in": []}, {"probability_at_least": 0.7}])
def test_choice_condition_must_select_declared_labels(condition):
    with pytest.raises(ValidationError):
        _config(rules={"intent": {**CHOICE_RULE, "block_if": condition}})


@pytest.mark.asyncio
@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("label,blocked", [("refund", True), ("other", False)])
async def test_vllm_decisions_choice_uses_text_state_and_selected_label(direction, label, blocked):
    model = deepcopy(MODEL_CONFIG)
    model.pop("api_key_env_var")
    model.update(engine="openai_decisions", parameters={"base_url": "http://localhost:8000", "input_format": "text"})
    config = _config(model=model, rules={"intent": CHOICE_RULE})
    with RecordedHTTPResponses() as m:
        m.post(
            "http://localhost:8000/v1/decisions",
            payload={"answers": [{"type": "choice", "name": "intent", "choice": label}]},
        )
        result = await decision_model_check(
            direction, "Refund?", "intent", "decider", config, ModelRuntime(config.models).decision_models, m.client
        )
    assert result.is_blocked is blocked
    assert result.metadata["choice"] == label
    assert "probabilities" not in result.metadata
    (request,) = m.client.requests
    assert json.loads(request.json["input"]) == {"user_message" if direction == "input" else "bot_message": "Refund?"}
    assert request.json["questions"] == [
        {
            "type": "choice",
            "name": "intent",
            "instructions": "Which request?",
            "choices": [
                {"value": "refund", "description": "Refund requested."},
                {"value": "other", "description": "Other request."},
            ],
        }
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_open", [False, True])
@pytest.mark.parametrize(
    "engine,answer",
    [
        ("system_one", {"type": "choice", "choice": "unknown"}),
        ("system_one", {"type": "noul", "noul": 0.1}),
        ("system_one", {"type": "choice", "choice": "other", "probabilities": {"other": 1}}),
        ("system_one", {"type": "choice", "choice": "other", "probabilities": {"other": True, "refund": 0}}),
        ("openai_decisions", {"type": "refusal"}),
        ("openai_decisions", {"type": "choice", "name": "mismatch", "choice": "other"}),
        ("openai_decisions", {"type": "choice", "choice": "other", "probabilities": {}}),
        (
            "openai_decisions",
            {"type": "choice", "choice": "other", "probabilities": [{"value": "other", "probability": 1}] * 2},
        ),
    ],
)
async def test_malformed_choice_follows_provider_failure_policy(engine, answer, fail_open):
    model = {**MODEL_CONFIG, "engine": engine}
    config = _config(model=model, fail_open=fail_open, rules={"intent": CHOICE_RULE})
    if engine == "system_one":
        endpoint = SYSTEMONE_ENDPOINT
        body = {"answers": {"intent": answer}}
    else:
        endpoint = SYSTEMONE_ENDPOINT.removesuffix("systemone") + "decisions"
        body = {"answers": [{"name": "intent", **answer}]}
    with RecordedHTTPResponses() as m:
        m.post(endpoint, payload=body)
        result = await decision_model_check(
            "input", "hello", "intent", "decider", config, ModelRuntime(config.models).decision_models, m.client
        )
    assert result.is_blocked is not fail_open
    assert result.metadata == {
        "source": "input",
        "rule": "intent",
        "fail_open": fail_open,
        "error": "Decision model assessment failed.",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_open", [False, True])
@pytest.mark.parametrize(
    "status,answer_count",
    [("incomplete", 1), ("completed", 0), ("completed", 2)],
    ids=["incomplete", "no-answers", "multiple-answers"],
)
async def test_openai_decisions_invalid_envelope_follows_failure_policy(status, answer_count, fail_open):
    model = {**MODEL_CONFIG, "engine": "openai_decisions"}
    config = _config(model=model, fail_open=fail_open)
    answer = {"name": "jailbreak", "type": "predicate", "probability": 0.0}
    with RecordedHTTPResponses() as m:
        m.post(
            "https://decision-model.example/v1/decisions",
            payload={"status": status, "answers": [answer] * answer_count},
        )
        result = await _check(config, m.client)

    assert result.is_blocked is not fail_open
    assert result.metadata["fail_open"] is fail_open
    assert result.metadata["error"] == "Decision model assessment failed."
