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

"""Typed questions and answers exchanged by native decision models."""

from dataclasses import dataclass
from typing import ClassVar, Literal


@dataclass(frozen=True)
class NoulQuestion:
    """A yes/no question about the supplied state."""

    instructions: str
    type: ClassVar[Literal["noul"]] = "noul"


@dataclass(frozen=True)
class ChoiceQuestion:
    """A single-choice question mapping each label to the description the model sees."""

    instructions: str
    choices: dict[str, str]
    type: ClassVar[Literal["choice"]] = "choice"


Question = NoulQuestion | ChoiceQuestion


@dataclass(frozen=True)
class NoulAnswer:
    """The model's probability that the answer is yes, from 0 to 1 inclusive."""

    probability: float
    model: str | None = None


@dataclass(frozen=True)
class ChoiceAnswer:
    """One selected label, with probabilities for all declared labels if the provider supplies them."""

    choice: str
    probabilities: dict[str, float] | None = None
    model: str | None = None


Answer = NoulAnswer | ChoiceAnswer
