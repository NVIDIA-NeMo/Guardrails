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
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pytest
import pytest_asyncio
from pydantic import ValidationError

from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.guardrails.guardrails import Guardrails
from nemoguardrails.library.embedding_topic_detector.actions import EmbeddingTopicError, embedding_topic_check
from nemoguardrails.library.embedding_topic_detector.matching import (
    ALGORITHMS,
    MatchResult,
    NearestExample,
    normalized_vectors,
)
from nemoguardrails.rails.llm.options import RailStatus, RailType
from tests.embedding_topic_fixtures import prepare_hash_policies, topic_config
from tests.embedding_topic_fixtures import topic_provider as topic_provider
from tests.guardrails.tool_helpers import make_tool_conversation, tool_call_turn, wire_tool_call
from tests.utils import TestChat


@pytest.mark.parametrize("vector,score", [([2, 0], 1.0), ([0, 2], 0.0), ([-2, 0], -1.0)])
def test_cosine_and_inclusive_threshold(vector, score):
    matcher = NearestExample(normalized_vectors([[4, 0]], 1), ("coffee",))
    result = matcher.match(normalized_vectors([vector], 1)[0], score)
    assert result == MatchResult(True, "coffee", score)
    if score < 1:
        assert not matcher.match(normalized_vectors([vector], 1)[0], score + 0.01).matched


def test_multiple_topics_and_ties():
    matrix = normalized_vectors([[1, 0], [1, 0], [0, 1]], 3)
    matcher = NearestExample(matrix, ("first", "duplicate", "tea"))
    assert matcher.match(np.array([1.0, 0.0]), 1).topic == "first"
    assert matcher.match(np.array([0.0, 1.0]), 1) == MatchResult(True, "tea", 1.0)
    assert not matrix.flags.writeable


@pytest.mark.asyncio
async def test_blocklist_exact_match_at_one(topic_provider):
    topic_provider.vectors["coffee"] = [1, 1]
    config = topic_config(mode="blocklist", threshold=1.0, examples={"coffee": ["coffee"]})
    result = await embedding_topic_check("input", "coffee", config, policy="default")
    assert result.is_blocked
    assert result.metadata["score"] == 1.0
    topic_provider.vectors["other"] = [1, 1.0001]
    assert not (await embedding_topic_check("input", "other", config, policy="default")).is_blocked


@pytest.mark.parametrize(
    "vectors,count,dimension",
    [
        ([[0, 0]], 1, None),
        ([[float("nan"), 1]], 1, None),
        ([[float("inf"), 1]], 1, None),
        ([[1, 0]], 2, None),
        ([[1, 0]], 1, 3),
        ([], 1, None),
        ([[1], [1, 2]], 2, None),
    ],
)
def test_invalid_vectors(vectors, count, dimension):
    with pytest.raises(ValueError):
        normalized_vectors(vectors, count, dimension)


@pytest.mark.parametrize(
    "settings",
    [
        {"examples": {}},
        {"examples": [["x", ["coffee"]]]},
        {"examples": {"x": []}},
        {"examples": {" ": ["x"]}},
        {"examples": {"x": [" "]}},
        {"threshold": float("nan")},
        {"threshold": 1.1},
        {"batch_size": 0},
        {"batch_size": True},
        {"algorithm": "unknown"},
        {"mode": "unknown"},
        {"embedding_engine": "openai"},
        {"embedding_model": " "},
        {"misspelled_option": True},
    ],
)
def test_invalid_config(settings):
    with pytest.raises(ValidationError):
        topic_config(**settings)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["allowlist", "blocklist"])
async def test_modes_metadata_and_empty_text(topic_provider, mode):
    config = topic_config(mode=mode, batch_size=1)
    for text, matched in [("tea", True), ("other", False)]:
        result = await embedding_topic_check("input", text, config, policy="default")
        assert result.is_blocked == (matched != (mode == "allowlist"))
        assert result.metadata["matched"] is matched
        assert set(result.metadata) == {"policy", "matched", "topic", "score", "threshold", "mode", "source"}
    assert (await embedding_topic_check("output", " ", config, policy="default")).is_blocked
    assert topic_provider.calls == [("coffee",), ("tea",), ("tea",), ("other",)]
    assert all(thread != threading.get_ident() for thread in topic_provider.threads)


@pytest.mark.asyncio
async def test_preparation_reuse_copy_and_config_isolation(topic_provider):
    config = topic_config()
    data = config.model_dump(mode="json")
    policies = data["rails"]["config"]["embedding_topic_detector"]
    policies["other"] = {**policies["default"], "examples": {"other": ["other"]}}
    config = RailsConfig.model_validate(data)
    results = await asyncio.gather(
        *(
            embedding_topic_check("input", text, config, policy=policy)
            for _ in range(4)
            for policy, text in [("default", "coffee"), ("other", "other")]
        )
    )
    assert not any(result.is_blocked for result in results)
    assert len(topic_provider.instances) == 1
    assert len(topic_provider.calls) == len(results) + 2
    copied = config.model_copy(deep=True)
    await embedding_topic_check("input", "tea", copied, policy="default")
    assert topic_provider.calls.count(("coffee", "tea")) == 1
    other = topic_config(examples={"other": ["other"]})
    assert (await embedding_topic_check("input", "coffee", other, policy="default")).is_blocked
    assert len(topic_provider.instances) == 2
    assert topic_provider.instances[0] is not topic_provider.instances[1]
    assert not (await embedding_topic_check("input", "coffee", config, policy="default")).is_blocked


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["FastEmbed", "SentenceTransformers"])
async def test_shared_models_keep_policy_preparation_and_configurations_separate(engine):
    settings = topic_config(embedding_engine=engine).rails.config.embedding_topic_detector["default"]
    content = {
        "models": [],
        "rails": {
            "config": {
                "embedding_topic_detector": {
                    "drinks": settings,
                    "other": type(settings)(embedding_engine=engine, threshold=0.8, examples={"other": ["other"]}),
                    "different_model": type(settings)(
                        embedding_engine=engine,
                        threshold=0.8,
                        embedding_model="another-model",
                        examples={"drinks": ["coffee"]},
                    ),
                    "different_engine": type(settings)(
                        embedding_engine="SentenceTransformers" if engine == "FastEmbed" else "FastEmbed",
                        threshold=0.8,
                        examples={"drinks": ["coffee"]},
                    ),
                }
            }
        },
    }
    config = prepare_hash_policies(RailsConfig.from_content(config=content))
    policies = config.rails.config.embedding_topic_detector
    drinks, other, different = (policies[name]._runtime for name in ("drinks", "other", "different_model"))
    assert drinks.embedding is other.embedding
    assert drinks.embedding is not different.embedding
    assert drinks.embedding is not policies["different_engine"]._runtime.embedding
    assert drinks.embedding.model is not different.embedding.model
    results = await asyncio.gather(
        embedding_topic_check("input", "coffee", config, policy="drinks"),
        embedding_topic_check("input", "coffee", config, policy="other"),
        embedding_topic_check("input", "other", config, policy="other"),
    )
    assert [result.is_blocked for result in results] == [False, True, False]
    assert drinks.prepared is not other.prepared
    copied = config.model_copy(deep=True).rails.config.embedding_topic_detector
    assert copied["drinks"]._runtime is drinks
    assert copied["other"]._runtime.embedding is drinks.embedding
    fresh = RailsConfig.from_content(config=content).rails.config.embedding_topic_detector
    assert fresh["drinks"]._runtime.embedding is not drinks.embedding
    assert fresh["drinks"]._runtime.embedding.model is None
    assert settings._runtime.embedding.model is None


@pytest.mark.asyncio
async def test_sentence_transformers_local_model(tmp_path):
    st = pytest.importorskip("sentence_transformers", exc_type=ImportError)
    from sentence_transformers.models import BoW

    from nemoguardrails.embeddings.providers.sentence_transformers import SentenceTransformerEmbeddingModel

    model_path = tmp_path / "model"
    st.SentenceTransformer(modules=[BoW(["coffee", "tea", "other"])], device="cpu").save(str(model_path))
    config = topic_config(embedding_engine="SentenceTransformers", embedding_model=str(model_path))
    rails = Guardrails(config, require_iorails=True)
    try:
        for text, status in [("coffee", RailStatus.PASSED), ("other", RailStatus.BLOCKED)]:
            result = await rails.check_async([{"role": "user", "content": text}], rail_types=[RailType.INPUT])
            assert result.status == status
    finally:
        await rails.rails_engine.stop()
    assert isinstance(
        config.rails.config.embedding_topic_detector["default"]._runtime.embedding.model,
        SentenceTransformerEmbeddingModel,
    )


@pytest.mark.asyncio
async def test_sentence_transformers_invalid_model_fails_closed(tmp_path):
    empty_model = tmp_path / "empty-model"
    empty_model.mkdir()
    invalid = topic_config(embedding_engine="SentenceTransformers", embedding_model=str(empty_model))
    with pytest.raises(EmbeddingTopicError, match="matching failed"):
        await embedding_topic_check("input", "coffee", invalid, policy="default")


def test_examples_are_immutable_and_round_trip():
    examples = {"drinks": ["coffee", "tea"]}
    config = topic_config(examples=examples)
    settings = config.rails.config.embedding_topic_detector["default"]
    examples["drinks"].append("other")
    assert settings.examples == (("drinks", ("coffee", "tea")),)
    with pytest.raises(TypeError):
        settings.examples[0][1][0] = "other"
    with pytest.raises(ValidationError):
        settings.examples = ()
    dumped = settings.model_dump(mode="json")
    assert dumped["examples"] == {"drinks": ["coffee", "tea"]}
    assert type(settings).model_validate(dumped).examples == settings.examples


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [RuntimeError, ImportError])
async def test_failure_is_redacted_and_preparation_can_retry(topic_provider, caplog, monkeypatch, error_type):
    config = topic_config(mode="blocklist")

    def fail(self, documents):
        raise error_type("sensitive provider payload")

    with monkeypatch.context() as patch:
        patch.setattr(topic_provider, "encode", fail)
        with pytest.raises(EmbeddingTopicError, match="matching failed") as error:
            await embedding_topic_check("input", "coffee", config, policy="default")
    assert "sensitive" not in str(error.value)
    assert "sensitive" not in caplog.text
    if error_type is RuntimeError:
        assert "RuntimeError" in caplog.text
    assert (await embedding_topic_check("input", "coffee", config, policy="default")).is_blocked


@pytest.mark.asyncio
async def test_missing_sentence_transformers_keeps_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    config = topic_config(embedding_engine="SentenceTransformers")
    with pytest.raises(EmbeddingTopicError, match="pip install sentence-transformers"):
        await embedding_topic_check("input", "coffee", config, policy="default")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,text,configured", [("retrieval", "coffee", True), ("input", None, True), ("input", "coffee", False)]
)
async def test_invalid_action_inputs(source, text, configured):
    config = topic_config() if configured else RailsConfig.from_content(config={"models": []})
    with pytest.raises(EmbeddingTopicError):
        await embedding_topic_check(source, text, config, policy="default")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_vector", [[0, 0], [float("nan"), 0], [1, 0, 0]])
async def test_bad_query_embeddings_fail_instead_of_allowing_blocklist(topic_provider, bad_vector):
    config = topic_config(mode="blocklist")
    await embedding_topic_check("input", "coffee", config, policy="default")
    topic_provider.vectors["other"] = bad_vector
    with pytest.raises(EmbeddingTopicError):
        await embedding_topic_check("input", "other", config, policy="default")


@pytest.mark.asyncio
async def test_queued_checks_and_cancellation(topic_provider, monkeypatch):
    from nemoguardrails.embeddings import providers

    config = topic_config()
    topic_provider.release.clear()
    tasks = []
    with ThreadPoolExecutor(max_workers=2) as shared_executor:
        monkeypatch.setattr(providers, "embeddings_executor", shared_executor)
        try:
            tasks.append(asyncio.create_task(embedding_topic_check("input", "coffee", config, policy="default")))
            assert await asyncio.to_thread(topic_provider.started.wait, 3)
            tasks.append(asyncio.create_task(embedding_topic_check("input", "other", config, policy="default")))
            await asyncio.sleep(0)
            marker = asyncio.get_running_loop().run_in_executor(shared_executor, lambda: "free")
            assert await asyncio.wait_for(marker, 1) == "free"
            other_config = prepare_hash_policies(topic_config(embedding_model="another-model"))
            result = await asyncio.wait_for(embedding_topic_check("input", "tea", other_config, policy="default"), 1)
            assert not result.is_blocked
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            topic_provider.release.set()
    result = await embedding_topic_check("input", "tea", config, policy="default")
    assert not result.is_blocked
    assert topic_provider.calls == [("coffee", "tea"), ("coffee",), ("tea",)]


@pytest.mark.asyncio
async def test_algorithm_substitution_needs_no_action_change(topic_provider, monkeypatch):
    @dataclass(frozen=True)
    class CentroidDistance:
        vectors: np.ndarray
        topics: tuple[str, ...]

        @staticmethod
        def validate_threshold(threshold):
            if threshold < 0:
                raise ValueError("Distance thresholds must be nonnegative.")

        def match(self, query, threshold):
            distance = float(np.linalg.norm(query - self.vectors.mean(axis=0)))
            return MatchResult(distance <= threshold, self.topics[0], distance)

    monkeypatch.setitem(ALGORITHMS, "nearest_example", CentroidDistance)
    result = await embedding_topic_check("input", "coffee", topic_config(), policy="default")
    assert not result.is_blocked
    assert result.metadata["score"] == pytest.approx(np.sqrt(0.5))
    assert (await embedding_topic_check("input", "other", topic_config(), policy="default")).is_blocked
    assert not (await embedding_topic_check("input", "other", topic_config(threshold=2), policy="default")).is_blocked
    with pytest.raises(ValidationError, match="nonnegative"):
        topic_config(threshold=-0.1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "engine,selector",
    [("iorails", " $policy=default"), ("llmrails", " $policy=default"), ("llmrails", "(policy=default)")],
)
@pytest.mark.parametrize("direction", ["input", "output"])
async def test_engine_allow_block_and_failure(topic_provider, engine, selector, direction):
    config = topic_config(direction)
    getattr(config.rails, direction).flows = [f"embedding topic check {direction}{selector}"]
    rails = Guardrails(config) if engine == "iorails" else LLMRails(config)
    if engine == "iorails":
        assert rails.use_iorails_engine
    try:
        for text, expected in [("coffee", RailStatus.PASSED), ("other", RailStatus.BLOCKED)]:
            messages = [{"role": "user", "content": text}]
            if direction == "output":
                messages = [{"role": "user", "content": "coffee"}, {"role": "assistant", "content": text}]
            result = await rails.check_async(messages, rail_types=[RailType(direction)])
            assert result.status == expected
        topic_provider.failure = True
        result = await rails.check_async(messages, rail_types=[RailType(direction)])
        assert result.status != RailStatus.PASSED
    finally:
        if engine == "iorails":
            await rails.rails_engine.stop()


def test_sync_iorails_uses_same_contract(topic_provider):
    rails = Guardrails(topic_config())
    result = rails.check([{"role": "user", "content": "other"}], rail_types=[RailType.INPUT])
    assert result.status == RailStatus.BLOCKED
    assert rails.check([{"role": "user", "content": "coffee"}], rail_types=[RailType.INPUT]).status == RailStatus.PASSED
    assert topic_provider.calls.count(("coffee", "tea")) == 1


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize(
    "text,expected,provider_fails",
    [
        ("coffee", "coffee", False),
        ("other", "I'm sorry, I can't respond to that.", False),
        ("coffee", "", True),
    ],
)
def test_colang2_flows(topic_provider, direction, text, expected, provider_fails, caplog):
    topic_provider.failure = provider_fails
    colang = f'''
import core
import guardrails
import nemoguardrails.library.embedding_topic_detector

flow main
  activate respond

flow respond
  await user said something
  bot say "{text if direction == "output" else "coffee"}"

flow {direction} rails $text
  embedding topic check {direction} "default"
'''
    config = RailsConfig.from_content(
        colang_content=colang,
        config={
            "colang_version": "2.x",
            "models": [],
            "rails": {
                "config": {
                    "embedding_topic_detector": {
                        "default": {
                            "threshold": 0.8,
                            "examples": {"drinks": ["coffee", "tea"]},
                        }
                    }
                }
            },
        },
    )
    chat = TestChat(config, llm_completions=[])
    for _ in range(2):
        chat >> (text if direction == "input" else "coffee")
        chat << expected
    if provider_fails:
        assert "EmbeddingTopicError" in caplog.text
        assert "sensitive provider payload" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["iorails", "llmrails"])
@pytest.mark.parametrize(
    "input_names,user,answer,status",
    [
        (("drinks",), "coffee", "other", RailStatus.PASSED),
        (("drinks",), "other", "tea", RailStatus.BLOCKED),
        (("drinks",), "coffee", "lemonade", RailStatus.BLOCKED),
        (("drinks", "no_lemonade"), "coffee lemonade", "tea", RailStatus.BLOCKED),
        (("drinks", "no_lemonade"), "tea", "tea", RailStatus.PASSED),
        (("missing",), "tea", "tea", RailStatus.BLOCKED),
    ],
)
async def test_named_policies_compose_and_select_by_stage(engine, input_names, user, answer, status):
    config = prepare_hash_policies(
        RailsConfig.from_content(
            config={
                "models": [],
                "rails": {
                    "config": {
                        "embedding_topic_detector": {
                            "drinks": {
                                "mode": "allowlist",
                                "threshold": 0.6,
                                "examples": {"drinks": ["coffee", "tea"]},
                            },
                            "no_lemonade": {
                                "mode": "blocklist",
                                "threshold": 0.7,
                                "examples": {"lemonade": ["lemonade"]},
                            },
                        }
                    },
                    "input": {"flows": [f"embedding topic check input $policy={name}" for name in input_names]},
                    "output": {"flows": ["embedding topic check output $policy=no_lemonade"]},
                },
            }
        )
    )
    policies = config.rails.config.embedding_topic_detector
    assert policies["drinks"]._runtime is not policies["no_lemonade"]._runtime
    rails = Guardrails(config) if engine == "iorails" else LLMRails(config)
    try:
        result = await rails.check_async(
            [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
            rail_types=[RailType.INPUT, RailType.OUTPUT],
        )
        assert result.status == status
    finally:
        if engine == "iorails":
            await rails.rails_engine.stop()


@pytest.mark.parametrize("engine", ["iorails", "llmrails"])
@pytest.mark.parametrize("direction", ["input", "output"])
def test_policy_selector_is_required(engine, direction):
    config = topic_config()
    getattr(config.rails, direction).flows = [f"embedding topic check {direction}"]
    with pytest.raises(ValueError, match="missing required parameter.*policy"):
        if engine == "iorails":
            Guardrails(config, require_iorails=True)
        else:
            LLMRails(config)


CALL_FLOW = "embedding topic check tool call $policy=default $argument=query"
TOOL_SURFACES = {
    RailType.TOOL_CALL: CALL_FLOW,
    RailType.TOOL_RESULT: "embedding topic check tool result $policy=default",
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
    }
]


def tool_config(mode="allowlist", call_flow=CALL_FLOW):
    config = RailsConfig.from_content(
        config={
            "models": [],
            "rails": {
                "config": {
                    "embedding_topic_detector": {
                        "default": {
                            "threshold": 0.8,
                            "mode": mode,
                            "examples": {"drinks": ["coffee", "tea"]},
                        }
                    }
                },
                "tool_call": {"per_tool": {"search": [call_flow]}},
                "tool_result": {"per_tool": {"search": [TOOL_SURFACES[RailType.TOOL_RESULT]]}},
            },
        }
    )
    return prepare_hash_policies(config)


@pytest_asyncio.fixture
async def tool_rails(request):
    rails = Guardrails(tool_config(mode=getattr(request, "param", "allowlist")))
    assert rails.use_iorails_engine
    try:
        yield rails
    finally:
        await rails.rails_engine.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_rails", ["allowlist", "blocklist"], indirect=True)
@pytest.mark.parametrize("direction", TOOL_SURFACES)
@pytest.mark.parametrize("text,matched", [("coffee", True), ("other", False)])
async def test_tool_policies_and_argument_scope(tool_rails, direction, text, matched):
    if direction == RailType.TOOL_CALL:
        arguments = {"query": text, "unrelated": ("other " if matched else "coffee ") * 32}
        messages = tool_call_turn(wire_tool_call("search", json.dumps(arguments)))
        result = await tool_rails.check_async(messages, rail_types=[direction], tools=TOOLS)
    else:
        messages = make_tool_conversation(tool_name="search", result_name="search", content=text)
        result = await tool_rails.check_async(messages, rail_types=[direction])
    mode = tool_rails.config.rails.config.embedding_topic_detector["default"].mode
    assert result.status == (RailStatus.PASSED if matched == (mode == "allowlist") else RailStatus.BLOCKED)
    if result.status == RailStatus.BLOCKED:
        assert result.rail == f"embedding topic check {direction.value.replace('_', ' ')}"


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"query": 123}, {"query": ""}])
async def test_invalid_selected_argument_never_passes(tool_rails, arguments):
    messages = tool_call_turn(wire_tool_call("search", json.dumps(arguments)))
    result = await tool_rails.check_async(messages, rail_types=[RailType.TOOL_CALL], tools=TOOLS)
    assert result.status == RailStatus.BLOCKED


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [None, [], [{"type": "text", "text": "coffee"}], ""])
async def test_unsupported_or_empty_result_never_passes(tool_rails, content):
    messages = make_tool_conversation(tool_name="search", result_name="search", content=content)
    result = await tool_rails.check_async(messages, rail_types=[RailType.TOOL_RESULT])
    assert result.status == RailStatus.BLOCKED


def test_tool_call_requires_explicit_argument():
    with pytest.raises(ValueError, match="missing required parameter.*argument"):
        Guardrails(tool_config(call_flow="embedding topic check tool call $policy=default"))
