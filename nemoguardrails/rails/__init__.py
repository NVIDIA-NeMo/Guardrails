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

from typing import TYPE_CHECKING

from .llm.config import RailsConfig

if TYPE_CHECKING:
    from .llm.llmrails import LLMRails


def __dir__():
    return sorted(set(globals()) | {"LLMRails"})


def __getattr__(name: str):
    if name == "LLMRails":
        from .llm.llmrails import LLMRails

        return LLMRails
    raise AttributeError(name)


__all__ = ["RailsConfig", "LLMRails"]
