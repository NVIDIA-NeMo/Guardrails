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

"""Native aiohttp connections for the built-in model client."""

import asyncio
import sys
from collections.abc import AsyncIterator
from concurrent.futures import Future
from contextlib import asynccontextmanager
from json import dumps
from threading import Lock
from typing import Any

import aiohttp
import httpx
from aiohttp.abc import AbstractStreamWriter
from yarl import URL

from nemoguardrails.llm.clients.constants import DEFAULT_CONNECTION_LIMITS

_MAX_RESPONSE_FIELD_SIZE = 16 * 1024


def _request_target(url: str, params: Any) -> URL:
    # Use HTTPX's escaping and query normalization once, including repeated keys.
    parsed = httpx.URL(url, params=params) if params else httpx.URL(url)
    target = URL(str(parsed), encoded=True)
    # yarl otherwise drops an explicit empty query separator.
    if not parsed.query and parsed.raw_path.endswith(b"?"):
        return target.with_path(target.raw_path + "?", encoded=True)
    return target


def _response_headers(response: aiohttp.ClientResponse) -> httpx.Headers:
    # Replay middleware can supply decoded headers without the original bytes.
    if response.raw_headers:
        return httpx.Headers(response.raw_headers)
    return httpx.Headers(list(response.headers.items()), encoding="utf-8")


def _phase_timeout(seconds: float | None) -> float | None:
    # aiohttp treats zero as unlimited. HTTPX treats it as an elapsed deadline.
    return None if seconds is None else max(seconds, sys.float_info.min)


class _TimedBody(aiohttp.BytesPayload):
    def __init__(self, data: bytes, timeout: float | None):
        super().__init__(data)
        self.timeout = timeout

    async def write_with_length(self, writer: AbstractStreamWriter, content_length: int | None) -> None:
        async with asyncio.timeout(self.timeout):
            await super().write_with_length(writer, content_length)


class _ModelRequest(aiohttp.ClientRequest):
    def update_expect_continue(self, expect: bool = False) -> None:
        # Keep the caller's Expect header but send buffered JSON immediately.
        # Some providers read the body without sending an interim response.
        if expect:
            super().update_expect_continue(expect)

    def update_body_from_data(self, body: Any, _stacklevel: int = 3) -> None:
        # ClientTimeout has no write phase. Model requests have one buffered JSON
        # body and use the same configured duration for writes and reads.
        if isinstance(body, bytes) and self.session is not None:
            body = _TimedBody(body, self.session.timeout.sock_read)
        super().update_body_from_data(body, _stacklevel)


def model_proxy(base_url: str) -> str | None:
    # Keep HTTPX's scheme, host, port and NO_PROXY precedence. The model
    # client sends to one origin and never follows redirects.
    from httpx._utils import URLPattern, get_environment_proxies

    url = httpx.URL(base_url)
    routes = [(URLPattern(pattern), proxy) for pattern, proxy in get_environment_proxies().items()]
    return next((proxy for pattern, proxy in sorted(routes, key=lambda route: route[0]) if pattern.matches(url)), None)


class _ResponseBody(httpx.AsyncByteStream):
    def __init__(self, response: aiohttp.ClientResponse, read_timeout: float | None):
        self.response = response
        self.read_timeout = read_timeout
        # Headers have arrived. Only time body reads requested by the consumer.
        if response.connection is not None and (protocol := response.connection.protocol) is not None:
            protocol.read_timeout = None
            protocol.start_timeout()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        content = self.response.content
        if content.at_eof():
            # Middleware may have already read and cached the entire response.
            if body := await self.response.read():
                yield body
            return
        while True:
            async with asyncio.timeout(self.read_timeout):
                chunk = await content.read(65536)
            if not chunk:
                return
            yield chunk


class AiohttpModelClient:
    def __init__(self, timeout: httpx.Timeout, proxy: str | None):
        self.timeout = timeout
        self._proxy = proxy
        phases = timeout.as_dict()
        self._pool_timeout = phases["pool"]
        self._session_timeout = aiohttp.ClientTimeout(
            connect=_phase_timeout(phases["connect"]),
            sock_read=_phase_timeout(phases["read"]),
            ceil_threshold=float("inf"),
        )
        self._pools: dict[asyncio.AbstractEventLoop, tuple[aiohttp.ClientSession, asyncio.Semaphore]] = {}
        self._closing: dict[asyncio.AbstractEventLoop, Future[None]] = {}
        self._lock = Lock()
        self.is_closed = False

    def _new_session(self) -> aiohttp.ClientSession:
        limit = DEFAULT_CONNECTION_LIMITS.max_connections
        if limit is None or limit <= 0:
            raise ValueError("The model connection pool requires a positive max_connections limit.")
        connector = aiohttp.TCPConnector(
            limit=limit,
            keepalive_timeout=DEFAULT_CONNECTION_LIMITS.keepalive_expiry,
            ssl=httpx.create_ssl_context(),
        )
        return aiohttp.ClientSession(
            connector=connector,
            request_class=_ModelRequest,
            max_field_size=_MAX_RESPONSE_FIELD_SIZE,
            timeout=self._session_timeout,
            proxy=self._proxy,
            headers={"Accept-Encoding": "gzip, deflate"},
            auto_decompress=False,
        )

    @asynccontextmanager
    async def _session_for_request(self) -> AsyncIterator[aiohttp.ClientSession]:
        loop = asyncio.get_running_loop()
        if self.is_closed:
            raise RuntimeError("Cannot send a request with a closed model client.")
        pool = self._pools.get(loop)
        if pool is None:
            with self._lock:
                if self.is_closed:
                    raise RuntimeError("Cannot send a request with a closed model client.")
                expired = [owner for owner in self._pools if owner.is_closed()]
                session = self._new_session()
                assert session.connector is not None
                pool = session, asyncio.Semaphore(session.connector.limit)
                self._pools[loop] = pool
            for owner in expired:
                await self._close_pool(owner)
        session, slots = pool
        # aiohttp's connect timeout includes connector queueing. Acquire the
        # slot separately so DNS and connection setup get their own budget.
        async with asyncio.timeout(self._pool_timeout):
            await slots.acquire()
        try:
            yield session
        finally:
            slots.release()

    @asynccontextmanager
    async def _request(
        self, method: str, url: str, payload: Any, headers: dict[str, str], params: Any
    ) -> AsyncIterator[aiohttp.ClientResponse]:
        target = _request_target(url, params)
        body = dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        async with self._session_for_request() as session:
            async with session.request(method, target, data=body, headers=headers, allow_redirects=False) as raw:
                yield raw

    @asynccontextmanager
    async def stream(
        self, method: str, url: str, *, json: Any, headers: dict[str, str], params: Any
    ) -> AsyncIterator[httpx.Response]:
        async with self._request(method, url, json, headers, params) as raw:
            response = httpx.Response(
                raw.status,
                headers=_response_headers(raw),
                stream=_ResponseBody(raw, self._session_timeout.sock_read),
            )
            try:
                yield response
            finally:
                await response.aclose()

    async def post(self, url: str, *, json: Any, headers: dict[str, str], params: Any) -> httpx.Response:
        async with self._request("POST", url, json, headers, params) as raw:
            response = httpx.Response(
                raw.status, headers=_response_headers(raw), stream=httpx.ByteStream(await raw.read())
            )
            response.read()
            return response

    async def _finish_close(self, loop: asyncio.AbstractEventLoop, session: aiohttp.ClientSession) -> None:
        try:
            if loop is asyncio.get_running_loop() or loop.is_closed():
                await session.close()
            elif loop.is_running():
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(session.close(), loop))
            else:
                await asyncio.to_thread(loop.run_until_complete, session.close())
        except BaseException:
            with self._lock:
                del self._closing[loop]
            raise
        with self._lock:
            del self._pools[loop]
            del self._closing[loop]

    async def _close_pool(self, loop: asyncio.AbstractEventLoop) -> None:
        # Retirement and shutdown can meet on different loops. Share one close
        # attempt, and keep it running if the request that started it is cancelled.
        with self._lock:
            pool = self._pools.get(loop)
            if pool is None:
                return
            closing = self._closing.get(loop)
            if closing is None:
                closing = asyncio.run_coroutine_threadsafe(
                    self._finish_close(loop, pool[0]), asyncio.get_running_loop()
                )
                self._closing[loop] = closing
        await asyncio.shield(asyncio.wrap_future(closing))

    async def aclose(self) -> None:
        with self._lock:
            self.is_closed = True
            owners = list(self._pools)
        for owner in owners:
            await self._close_pool(owner)
