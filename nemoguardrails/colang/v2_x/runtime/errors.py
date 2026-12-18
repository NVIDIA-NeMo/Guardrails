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

"""Colang error types."""

from typing import Optional


class ColangParsingError(Exception):
    """Raised when there is invalid Colang syntax detected."""

    def __init__(
        self,
        *args: object,
        line: Optional[int] = None,
        column: Optional[int] = None,
        filename: Optional[str] = None,
    ):
        super().__init__(*args)
        self.line = line
        self.column = column
        self.filename = filename


class ColangSyntaxError(Exception):
    """Raised when there is invalid Colang syntax detected."""


class ColangValueError(Exception):
    """Raised when there is an invalid value detected in a Colang expression."""


class ColangRuntimeError(Exception):
    """Raised when there is a Colang related runtime exception."""


class LlmResponseError(Exception):
    """Raised when there is an issue with the lmm response."""
