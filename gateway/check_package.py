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

"""Check the unpublished artifacts outside the checkout on Linux or macOS."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd):
    subprocess.run(args, cwd=cwd, check=True, timeout=180)


def check_install(directory, library, gateway=None):
    directory.mkdir()
    binaries = directory / "venv/bin"
    python = binaries / "python"
    run("uv", "venv", "--python", sys.executable, "venv", cwd=directory)
    artifacts = [library, gateway] if gateway else [library]
    run("uv", "pip", "install", "--python", python, *artifacts, cwd=directory)
    run("uv", "pip", "check", "--python", python, cwd=directory)
    if gateway:
        run(python, Path(__file__).resolve(), "request", cwd=directory)
    else:
        run(binaries / "nemoguardrails", "--help", cwd=directory)
        run(python, "-c", "import importlib.util as u; assert u.find_spec('guardrails_gateway') is None", cwd=directory)
        assert not (binaries / "guardrails-gateway").exists()


def guarded_request():
    import re
    import shutil
    from importlib.resources import files

    import httpx

    shutil.copytree(files("guardrails_gateway") / "examples/basic", "basic")
    manifest = Path("basic/proxy.yaml")
    manifest.write_text(manifest.read_text().replace("https://api.openai.com/v1", "http://127.0.0.1:1/v1"))
    command = Path(sys.executable).with_name("guardrails-gateway")
    with subprocess.Popen(
        [command, "serve", manifest, "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as server:
        try:
            for line in server.stdout:
                print(line, end="")
                match = re.search(r"Uvicorn running on (http://127\.0\.0\.1:\d+)", line)
                if match:
                    break
            else:
                raise RuntimeError("Gateway exited before startup")
            payload = {"model": "test-model", "messages": [{"role": "user", "content": "person@example.com"}]}
            response = httpx.post(match[1] + "/v1/chat/completions", json=payload, trust_env=False)
            assert response.status_code == 400 and response.json()["error"]["code"] == "content_blocked", response.text
        finally:
            server.terminate()


if __name__ == "__main__":
    if sys.argv[1:] == ["request"]:
        guarded_request()
    else:
        os.environ.pop("PYTHONPATH", None)
        os.environ["NEMO_GUARDRAILS_NO_USAGE_STATS"] = "1"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run("uv", "build", "--all-packages", "--out-dir", root, cwd=ROOT)
            (wheel,) = root.glob("nemoguardrails-*.whl")
            check_install(root / "library", wheel)
            for suffix in ("whl", "tar.gz"):
                (artifact,) = root.glob(f"guardrails_gateway-*.{suffix}")
                check_install(root / suffix, wheel, artifact)
