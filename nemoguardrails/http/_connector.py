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

"""Bound the sockets retained by a worker across all direct HTTP origins."""

import ssl

import aiohttp
from aiohttp.client_proto import ResponseHandler
from aiohttp.tracing import Trace


class BoundedTCPConnector(aiohttp.TCPConnector):
    """Include idle sockets in the connection budget, including across origins."""

    def __init__(self, *, ssl_context: ssl.SSLContext, limit: int = 100):
        super().__init__(limit=limit, keepalive_timeout=5, ssl=ssl_context)

    def _idle_count(self) -> int:
        return sum(map(len, self._conns.values()))

    def _connection_count(self) -> int:
        return len(self._acquired) + self._idle_count()

    def _make_room(self) -> None:
        # aiohttp reserves an acquired slot before this hook but counts only
        # acquired sockets. Make room for that reservation before opening a TCP
        # connection. Reuse within an origin never reaches this hook.
        if self._conns and self._connection_count() > self.limit:
            key = min(self._conns, key=lambda origin: self._conns[origin][0][1])
            idle = self._conns[key]
            protocol, _ = idle.popleft()
            protocol.close()
            if not idle:
                del self._conns[key]

    async def _create_connection(
        self, req: aiohttp.ClientRequest, traces: list[Trace], timeout: aiohttp.ClientTimeout
    ) -> ResponseHandler:
        self._make_room()
        return await super()._create_connection(req, traces, timeout)
