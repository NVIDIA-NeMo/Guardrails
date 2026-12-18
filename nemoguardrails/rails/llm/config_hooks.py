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

"""Configuration module discovery and initialization for both engines."""

import os
from pathlib import Path
from types import ModuleType
from typing import Any, List, Tuple

from nemoguardrails.rails.llm.config import RailsConfig
from nemoguardrails.utils import load_config_module


def config_py_files(config: RailsConfig) -> List[str]:
    """Return the config.py of each directory the config was loaded from or imports, each directory once."""
    config_paths = list(config.imported_paths.values() if config.imported_paths else [])
    if config.config_path:
        config_paths.extend(path.strip() for path in config.config_path.split(",") if path.strip())

    filepaths: List[str] = []
    seen_config_paths = set()
    for config_path in config_paths:
        canonical_path = os.path.realpath(config_path)
        if canonical_path in seen_config_paths:
            continue
        seen_config_paths.add(canonical_path)
        filepath = os.path.join(config_path, "config.py")
        if os.path.exists(filepath):
            filepaths.append(filepath)
    return filepaths


def load_config_modules(files: list[str]) -> list[tuple[ModuleType, str]]:
    config_modules: List[Tuple[ModuleType, str]] = []
    for filepath in files:
        try:
            config_module = load_config_module(Path(filepath))
        except Exception as exc:
            raise RuntimeError(f"Failed to load configuration module at {filepath}.") from exc
        config_modules.append((config_module, filepath))

    return config_modules


def initialize_config_modules(config_modules: list[tuple[ModuleType, str]], app: Any) -> None:
    for config_module, filepath in config_modules:
        if hasattr(config_module, "init"):
            try:
                config_module.init(app)
            except Exception as exc:
                message = f"Failed to initialize configuration module at {filepath}."
                if isinstance(exc, AttributeError) and exc.obj is app and exc.name and exc.name.startswith("register_"):
                    message += f" {type(app).__name__} does not support {exc.name}(). Check the engine-specific registration API."
                raise RuntimeError(message) from exc
