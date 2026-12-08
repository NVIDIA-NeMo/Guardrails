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

"""Private serialization of canonical tool history for OpenAI-compatible APIs."""

import json
from typing import Any, Dict, Union

from nemoguardrails.types import HistoryToolCall, ToolCall, ToolCallFunction


def _tool_call_to_openai_dict(call: Union[ToolCall, HistoryToolCall]) -> Dict[str, Any]:
    payload = call.to_dict()
    if isinstance(call, ToolCall):
        payload["function"]["arguments"] = _openai_arguments(call.function)
    return payload


def _openai_arguments(function: ToolCallFunction) -> str:
    raw = function.raw_arguments
    if raw is not None:
        try:
            original = json.loads(raw or "{}")
            # JSON comparison distinguishes true from 1, including in nested arguments.
            if json.dumps(original, sort_keys=True) == json.dumps(function.arguments, sort_keys=True):
                return raw
        except (TypeError, ValueError):
            pass
    return json.dumps(function.arguments)
