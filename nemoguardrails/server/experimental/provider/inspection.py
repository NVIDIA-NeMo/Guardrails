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

from nemoguardrails.server.experimental.provider.types import GuardedMessage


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
    source_path: tuple[str | int, ...] = ()

    def __post_init__(self) -> None:
        if self.role not in {"system", "developer", "user", "assistant"}:
            raise ValueError("Unsupported inspection message role.")
        if self.content is not None and not isinstance(self.content, str):
            raise TypeError("Inspection content must be text or null.")


@dataclass(frozen=True, slots=True)
class InspectionSubject:
    kind: CheckKind
    message_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, CheckKind):
            raise TypeError("Inspection subjects require a CheckKind.")
        if not self.message_indices or len(set(self.message_indices)) != len(self.message_indices):
            raise ValueError("A subject requires distinct message positions.")
        if any(type(index) is not int or index < 0 for index in self.message_indices):
            raise ValueError("Subject message positions must be nonnegative integers.")
        if len(self.message_indices) != 1:
            raise ValueError("Text subjects select one message.")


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
            for index in subject.message_indices:
                if index >= len(self.messages):
                    raise ValueError("A subject references a missing message.")
                message = self.messages[index]
                if message.role != roles[subject.kind]:
                    raise ValueError("A subject's check kind does not match its message role.")
                if subject.kind in TEXT_CHECKS and not isinstance(message.content, str):
                    raise ValueError("A text subject must select text.")

    @classmethod
    def text(cls, message: GuardedMessage) -> "InspectionView":
        kind = CheckKind.INPUT_TEXT if message.role == "user" else CheckKind.OUTPUT_TEXT
        return cls(
            (InspectionMessage(message.role, message.content),),
            (InspectionSubject(kind, (0,)),),
        )

    def single_text(self, role: Literal["user", "assistant"]) -> GuardedMessage:
        if len(self.messages) != 1:
            raise ValueError("The text adapter requires exactly one message.")
        message = self.messages[0]
        if message.role != role or not isinstance(message.content, str):
            raise ValueError("The text adapter requires a matching text message.")
        return GuardedMessage(role, message.content)


@dataclass(frozen=True, slots=True)
class RequestInspection:
    input_view: InspectionView = InspectionView((), ())
    output_context: InspectionView | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.input_view, InspectionView):
            raise TypeError("Request inspection requires an input view.")
        if self.output_context is not None and not isinstance(self.output_context, InspectionView):
            raise TypeError("Output checking context must be an inspection view or null.")


@dataclass(frozen=True, slots=True)
class InspectionCheck:
    view: InspectionView
    subject: InspectionSubject
    context: InspectionView | None = None

    def __post_init__(self) -> None:
        if self.subject not in self.view.subjects:
            raise ValueError("The check subject must belong to its inspection view.")

    @property
    def kind(self) -> CheckKind:
        return self.subject.kind
