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

"""Run the real `run:` steps that read their values from the environment instead of `${{ }}` expressions.

Each step runs under bash with fake `go`, `curl` and `uv` commands that record their arguments, so the tests pin the
exact commands for today's inputs and check that hostile values stay literal.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
SHA = "5112cf1cae863e5a96a21766046b933c43a1c6d8"
HOSTILE = '$(touch "$SENTINEL")`touch "$SENTINEL"`;touch "$SENTINEL"'
RECORDER = """#!/bin/sh
if [ "$(basename "$0")" = go ] && [ "$1" = env ]; then
  echo /fake/gopath
  exit 0
fi
{
  printf '%s' "$(basename "$0")"
  for arg in "$@"; do printf '|%s' "$arg"; done
  printf '\\n'
} >> "$RECORD"
"""
FAKES = ("go", "curl", "uv")
PRELUDE = "".join(f'{command}() {{ "$FAKE_DIR/{command}" "$@"; }}\n' for command in FAKES)
CHANGED_STEPS = [
    ("api-conformance-docs.yml", "docs", "Install oasdiff"),
    ("api-conformance-docs.yml", "docs", "Fetch OpenAI spec"),
    ("api-conformance-impl.yml", "impl", "Install oasdiff"),
    ("api-conformance-impl.yml", "impl", "Fetch OpenAI spec"),
    ("test-docker.yml", "docker", "Set Docker tags"),
    ("_test.yml", "tests", "Install dependencies"),
]
CONFORMANCE = ["api-conformance-docs.yml", "api-conformance-impl.yml"]
CONFORMANCE_JOBS = {"api-conformance-docs.yml": "docs", "api-conformance-impl.yml": "impl"}


def load(name):
    """Load a workflow file.

    Args:
        name: File name under `.github/workflows`.

    Returns:
        The parsed workflow.
    """
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def find_step(workflow, job, name):
    """Return the named step of a job.

    Args:
        workflow: Parsed workflow.
        job: Job ID.
        name: Step name.

    Returns:
        The step mapping.
    """
    return next(step for step in workflow["jobs"][job]["steps"] if step.get("name") == name)


def bash_command(workflow):
    """Build the bash command line GitHub Actions uses for the workflow's `run:` steps.

    Args:
        workflow: Parsed workflow.

    Returns:
        The interpreter and its flags, ready for a trailing `-c <script>`.
    """
    bash = "bash"
    if sys.platform == "win32":
        exec_path = subprocess.run(["git", "--exec-path"], capture_output=True, text=True, check=True).stdout
        bash = str(Path(exec_path.strip()).parents[2] / "bin" / "bash.exe")
    explicit_bash = workflow.get("defaults", {}).get("run", {}).get("shell") == "bash"
    return [bash, "--noprofile", "--norc", "-eo", "pipefail"] if explicit_bash else [bash, "-e"]


def run_step(tmp_path, workflow_name, job, step_name, env):
    """Run one real `run:` step with the recording fakes defined as shell functions.

    Functions win over any PATH lookup, so the fakes still run when a bash wrapper, such as Git for Windows',
    puts a directory with a real `curl` ahead of the caller's PATH.

    Args:
        tmp_path: Scratch directory for the fakes and the runner files.
        workflow_name: File name under `.github/workflows`.
        job: Job ID.
        step_name: Step name.
        env: Step environment on top of the workflow and job `env:`.

    Returns:
        A dict with the exit code, output, recorded commands and the runner files' contents.
    """
    workflow = load(workflow_name)
    fakes = tmp_path / "bin"
    fakes.mkdir(exist_ok=True)
    for command in FAKES:
        fake = fakes / command
        fake.write_text(RECORDER, encoding="utf-8", newline="\n")
        fake.chmod(0o755)
    files = {name: tmp_path / name for name in ("record", "github_env", "github_path")}
    for path in files.values():
        path.write_text("", encoding="utf-8")
    result = subprocess.run(
        [*bash_command(workflow), "-c", PRELUDE + find_step(workflow, job, step_name)["run"]],
        cwd=tmp_path,
        env={
            **os.environ,
            **{key: str(value) for key, value in (workflow.get("env") or {}).items()},
            **{key: str(value) for key, value in (workflow["jobs"][job].get("env") or {}).items()},
            **env,
            "PATH": str(fakes) + os.pathsep + os.environ["PATH"],
            "FAKE_DIR": fakes.as_posix(),
            "RECORD": files["record"].as_posix(),
            "GITHUB_ENV": files["github_env"].as_posix(),
            "GITHUB_PATH": files["github_path"].as_posix(),
            "SENTINEL": (tmp_path / "sentinel").as_posix(),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "code": result.returncode,
        "output": result.stdout + result.stderr,
        "commands": files["record"].read_text(encoding="utf-8").splitlines(),
        "github_env": files["github_env"].read_text(encoding="utf-8").splitlines(),
        "github_path": files["github_path"].read_text(encoding="utf-8").splitlines(),
    }


@pytest.mark.parametrize(("workflow_name", "job", "step_name"), CHANGED_STEPS)
def test_step_scripts_take_values_from_the_environment(workflow_name, job, step_name):
    assert "${{" not in find_step(load(workflow_name), job, step_name)["run"]


@pytest.mark.parametrize("workflow_name", CONFORMANCE)
def test_install_oasdiff_installs_the_pinned_version(tmp_path, workflow_name):
    result = run_step(tmp_path, workflow_name, CONFORMANCE_JOBS[workflow_name], "Install oasdiff", {})

    assert result["code"] == 0, result["output"]
    assert result["commands"] == ["go|install|github.com/oasdiff/oasdiff@v1.23.0"]
    assert result["github_path"] == ["/fake/gopath/bin"]


@pytest.mark.parametrize("workflow_name", CONFORMANCE)
@pytest.mark.parametrize(
    ("event", "ref"),
    [
        ("pull_request", "f9400172ebe08522ab228b771d885e3bd5456e42"),
        ("workflow_dispatch", "f9400172ebe08522ab228b771d885e3bd5456e42"),
        ("schedule", "master"),
    ],
)
def test_fetch_openai_spec_compares_prs_with_the_pin_and_schedules_with_master(tmp_path, workflow_name, event, ref):
    result = run_step(
        tmp_path, workflow_name, CONFORMANCE_JOBS[workflow_name], "Fetch OpenAI spec", {"GITHUB_EVENT_NAME": event}
    )

    assert result["code"] == 0, result["output"]
    assert result["commands"] == [
        f"curl|-fsSL|https://raw.githubusercontent.com/openai/openai-openapi/{ref}/openapi.yaml|-o|/tmp/openai-spec.yml"
    ]


@pytest.mark.parametrize("workflow_name", CONFORMANCE)
def test_conformance_steps_keep_hostile_values_literal(tmp_path, workflow_name):
    job = CONFORMANCE_JOBS[workflow_name]
    hostile = {"OASDIFF_VERSION": HOSTILE, "OPENAI_SPEC_PIN": HOSTILE, "OPENAI_SPEC_URL": HOSTILE}

    install = run_step(tmp_path, workflow_name, job, "Install oasdiff", hostile)
    fetch = run_step(tmp_path, workflow_name, job, "Fetch OpenAI spec", {**hostile, "GITHUB_EVENT_NAME": HOSTILE})

    assert not (tmp_path / "sentinel").exists()
    assert install["commands"] == [f"go|install|github.com/oasdiff/oasdiff@v{HOSTILE}"]
    assert fetch["commands"] == [f"curl|-fsSL|{HOSTILE}/{HOSTILE}/openapi.yaml|-o|/tmp/openai-spec.yml"]


def test_docker_tag_names_the_image_commit_and_architecture(tmp_path):
    result = run_step(
        tmp_path,
        "test-docker.yml",
        "docker",
        "Set Docker tags",
        {"GITHUB_SHA": SHA, "STEPS_RUNNER_ARCH_OUTPUTS_ARCH": "x86_64"},
    )

    assert result["code"] == 0, result["output"]
    assert result["github_env"] == [f"TEST_TAG=nemoguardrails:{SHA}-x86_64"]


def test_docker_tag_keeps_hostile_values_literal(tmp_path):
    result = run_step(
        tmp_path,
        "test-docker.yml",
        "docker",
        "Set Docker tags",
        {"IMAGE": HOSTILE, "GITHUB_SHA": HOSTILE, "STEPS_RUNNER_ARCH_OUTPUTS_ARCH": "x86_64"},
    )

    assert not (tmp_path / "sentinel").exists()
    assert result["github_env"] == [f"TEST_TAG={HOSTILE}:{HOSTILE}-x86_64"]


@pytest.mark.parametrize(
    ("upgrade", "commands"),
    [
        ("true", ["uv|lock|--upgrade", "uv|sync|--locked|--all-extras|--group|dev"]),
        ("false", ["uv|sync|--locked|--group|dev"]),
        (HOSTILE, ["uv|sync|--locked|--group|dev"]),
    ],
)
def test_install_dependencies_upgrades_only_when_asked(tmp_path, upgrade, commands):
    result = run_step(tmp_path, "_test.yml", "tests", "Install dependencies", {"UPGRADE_DEPS": upgrade})

    assert result["code"] == 0, result["output"]
    assert result["commands"] == commands
    assert not (tmp_path / "sentinel").exists()
