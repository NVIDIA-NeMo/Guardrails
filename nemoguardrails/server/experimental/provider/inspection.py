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

from dataclasses import dataclass
from enum import Enum
from typing import Literal


@dataclass(frozen=True, slots=True)
class ContentInspectionNotApplicable:
    """Declare that one provider response does not contain guarded output."""


class CheckKind(str, Enum):
    INPUT_TEXT = "input"
    OUTPUT_TEXT = "output"


INPUT_CHECKS = frozenset({CheckKind.INPUT_TEXT})
OUTPUT_CHECKS = frozenset({CheckKind.OUTPUT_TEXT})
TEXT_CHECKS = frozenset({CheckKind.INPUT_TEXT, CheckKind.OUTPUT_TEXT})


@dataclass(frozen=True, slots=True)
class InspectionMessage:
    role: Literal["system", "developer", "user", "assistant"]
    content: str | None

    def __post_init__(self) -> None:
        if self.role not in {"system", "developer", "user", "assistant"}:
            raise ValueError("Unsupported inspection message role.")
        if self.content is not None and not isinstance(self.content, str):
            raise TypeError("Inspection content must be text or null.")


@dataclass(frozen=True, slots=True)
class InspectionSubject:
    kind: CheckKind
    message_index: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, CheckKind):
            raise TypeError("Inspection subjects require a CheckKind.")
        if type(self.message_index) is not int or self.message_index < 0:
            raise ValueError("A subject requires a nonnegative message index.")


@dataclass(frozen=True, slots=True)
class InspectionView:
    messages: tuple[InspectionMessage, ...]
    subjects: tuple[InspectionSubject, ...]

    def __post_init__(self) -> None:
        if len(set(self.subjects)) != len(self.subjects):
            raise ValueError("A view cannot declare the same subject twice.")
        roles = {
            CheckKind.INPUT_TEXT: "user",
            CheckKind.OUTPUT_TEXT: "assistant",
        }
        for subject in self.subjects:
            if subject.message_index >= len(self.messages):
                raise ValueError("A subject references a missing message.")
            message = self.messages[subject.message_index]
            if message.role != roles[subject.kind]:
                raise ValueError("A subject's check kind does not match its message role.")
            if not isinstance(message.content, str):
                raise ValueError("A text subject must select text.")

    @classmethod
    def user_text(cls, text: str) -> "InspectionView":
        return cls((InspectionMessage("user", text),), (InspectionSubject(CheckKind.INPUT_TEXT, 0),))

    @classmethod
    def assistant_text(cls, text: str) -> "InspectionView":
        return cls((InspectionMessage("assistant", text),), (InspectionSubject(CheckKind.OUTPUT_TEXT, 0),))


@dataclass(frozen=True, slots=True)
class InspectionContext:
    """Request information available to a checker without selecting inspection targets."""

    messages: tuple[InspectionMessage, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.messages, tuple) or not all(isinstance(m, InspectionMessage) for m in self.messages):
            raise TypeError("Context messages must be a tuple of inspection messages.")


@dataclass(frozen=True, slots=True)
class RequestInspection:
    input_view: InspectionView = InspectionView((), ())
    output_context: InspectionContext = InspectionContext()

    @classmethod
    def user_text(cls, text: str) -> "RequestInspection":
        """Use the same user text for input inspection and output context."""
        view = InspectionView.user_text(text)
        return cls(view, InspectionContext(view.messages))

    def __post_init__(self) -> None:
        if not isinstance(self.input_view, InspectionView):
            raise TypeError("Request inspection requires an input view.")
        if not isinstance(self.output_context, InspectionContext):
            raise TypeError("Output context must be an InspectionContext.")


@dataclass(frozen=True, slots=True)
class InspectionCheck:
    view: InspectionView
    subject: InspectionSubject
    context: InspectionContext = InspectionContext()

    def __post_init__(self) -> None:
        if self.subject not in self.view.subjects:
            raise ValueError("The check subject must belong to its inspection view.")

    @property
    def kind(self) -> CheckKind:
        return self.subject.kind

    @property
    def text(self) -> str:
        content = self.view.messages[self.subject.message_index].content
        assert isinstance(content, str)
        return content
