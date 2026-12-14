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

"""Execution dependency for rails that perform blocking local inference."""

from collections.abc import Callable
from concurrent.futures import Future
from typing import Protocol, TypeVar

T = TypeVar("T")


class LocalExecutor(Protocol):
    """Caller-owned execution; rails must not close an injected executor."""

    async def run(self, function: Callable[[], T]) -> T: ...

    async def submit(self, submission: Callable[[], Future[T]], *, flush: Callable[[], None]) -> T:
        """Track shared work and flush partial batches when this owner shuts down."""
        ...
