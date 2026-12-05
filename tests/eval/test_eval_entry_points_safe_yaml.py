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
from unittest.mock import MagicMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from nemoguardrails.eval import cli as eval_cli
from nemoguardrails.eval.models import EvalConfig, EvalOutput

runner = CliRunner()

JUDGE_MODEL = "judge-model"


def _write_eval_config(directory):
    directory.mkdir(exist_ok=True)
    (directory / "config.yml").write_text(
        "policies:\n- id: policy\n  description: A policy.\n"
        "interactions: []\n"
        f"models:\n- type: judge\n  engine: mock\n  model: {JUDGE_MODEL}\n"
    )


def _write_eval_output(directory):
    directory.mkdir(exist_ok=True)
    (directory / "results.yml").write_text("results: []\nlogs: []\n")


def _write_object_tag(directory, sentinel):
    nested = directory / "nested"
    nested.mkdir()
    (nested / "extra.yml").write_text(f"extra: !!python/object/apply:os.makedirs [{json.dumps(str(sentinel))}]\n")


@pytest.fixture
def dirs(tmp_path):
    eval_dir = tmp_path / "eval"
    output_dir = tmp_path / "output"
    _write_eval_config(eval_dir)
    _write_eval_output(output_dir)
    return {"eval_config": eval_dir, "output": output_dir}


def test_eval_config_from_path_rejects_object_tags(tmp_path, dirs):
    """EvalConfig.from_path must reject a !!python/object tag in any file of the directory without running it."""
    sentinel = tmp_path / "pwned"
    _write_object_tag(dirs["eval_config"], sentinel)

    with pytest.raises(yaml.constructor.ConstructorError):
        EvalConfig.from_path(str(dirs["eval_config"]))

    assert not sentinel.exists()


def test_eval_output_from_path_rejects_object_tags(tmp_path, dirs):
    """EvalOutput.from_path must reject a !!python/object tag in any file of the directory without running it."""
    sentinel = tmp_path / "pwned"
    _write_object_tag(dirs["output"], sentinel)

    with pytest.raises(yaml.constructor.ConstructorError):
        EvalOutput.from_path(str(dirs["output"]))

    assert not sentinel.exists()


@pytest.mark.parametrize("tagged", ["eval_config", "output"])
def test_eval_run_rejects_object_tags(tmp_path, dirs, tagged):
    """`eval run` must fail on a !!python/object tag in the eval config or an existing output before any guardrails call."""
    sentinel = tmp_path / "pwned"
    _write_object_tag(dirs[tagged], sentinel)
    guardrails_dir = tmp_path / "guardrails"
    guardrails_dir.mkdir()

    with (
        patch("nemoguardrails.eval.eval.RailsConfig"),
        patch("nemoguardrails.eval.eval.LLMRails") as llm_rails,
    ):
        result = runner.invoke(
            eval_cli.app,
            ["run", "-e", str(dirs["eval_config"]), "-g", str(guardrails_dir), "-o", str(dirs["output"])],
        )

    assert result.exit_code != 0
    assert isinstance(result.exception, yaml.constructor.ConstructorError)
    assert not sentinel.exists()
    assert llm_rails.return_value.method_calls == []


@pytest.mark.parametrize("tagged", ["eval_config", "output"])
def test_check_compliance_rejects_object_tags(tmp_path, dirs, tagged):
    """`eval check-compliance` must fail on a !!python/object tag in the eval config or an output without running it."""
    sentinel = tmp_path / "pwned"
    _write_object_tag(dirs[tagged], sentinel)
    judge = MagicMock()

    with patch("nemoguardrails.eval.check.init_llm_model", return_value=judge):
        result = runner.invoke(
            eval_cli.app,
            [
                "check-compliance",
                "--llm-judge",
                JUDGE_MODEL,
                "-e",
                str(dirs["eval_config"]),
                "-o",
                str(dirs["output"]),
                "--disable-llm-cache",
            ],
        )

    assert result.exit_code != 0
    assert isinstance(result.exception, yaml.constructor.ConstructorError)
    assert not sentinel.exists()
    assert judge.method_calls == []
