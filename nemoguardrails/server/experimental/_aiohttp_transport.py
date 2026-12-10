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

"""Worker-owned HTTP/1.1 streaming transport for provider forwarding."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable

import aiohttp
import httpx
from aiohttp.abc import AbstractStreamWriter
from aiohttp.client_proto import ResponseHandler
from aiohttp.client_reqrep import ConnectionKey
from yarl import URL

from nemoguardrails.http._connector import BoundedTCPConnector

_CONNECTIONS = 100
_IDLE_CONNECTIONS = 20


class _GatewayConnector(BoundedTCPConnector):
    """Account for raw-header requests that borrow a socket outside aiohttp."""

    reserved = 0

    def _connection_count(self) -> int:
        return super()._connection_count() + self.reserved

    def reserve_socket(self) -> None:
        self.reserved += 1
        self._make_room()

    def _release(self, key: ConnectionKey, protocol: ResponseHandler, *, should_close: bool = False) -> None:
        super()._release(key, protocol, should_close=should_close or self._idle_count() >= _IDLE_CONNECTIONS)


class _BufferedUpload(aiohttp.payload.BytesPayload):
    def __init__(self, body: bytes, timeout: float | None):
        super().__init__(body)
        self._timeout = timeout

    async def write_with_length(self, writer: AbstractStreamWriter, content_length: int | None) -> None:
        async with asyncio.timeout(self._timeout):
            await super().write_with_length(writer, content_length)


async def _read_body(response: aiohttp.ClientResponse, timeout: float | None) -> AsyncIterator[bytes]:
    # After headers, only time a read while the downstream consumer is asking for bytes.
    while True:
        async with asyncio.timeout(timeout):
            chunk = await response.content.read(65536)
        if not chunk:
            return
        yield chunk


class _ResponseStream(httpx.AsyncByteStream):
    """Hold admission until the consumer has closed the upstream response."""

    def __init__(self, body: AsyncIterator[bytes], close: Callable[[], Awaitable[None]], release: Callable[[], None]):
        self._body = body
        self._close = close
        self._release = release
        self._closed = False
        self._lock = asyncio.Lock()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._body:
                yield chunk
        except TimeoutError:
            raise httpx.ReadTimeout("Upstream read timed out") from None
        except aiohttp.ClientError:
            raise httpx.ReadError("Upstream read failed") from None

    async def aclose(self) -> None:
        async with self._lock:
            if not self._closed:
                await self._close()
                self._release()
                self._closed = True


class GatewayHTTPTransport(httpx.AsyncBaseTransport):
    """Stream ordinary provider replies through aiohttp and preserve HTTPX upload semantics."""

    def __init__(self) -> None:
        self._context = httpx.create_ssl_context(trust_env=False)
        self._slots = asyncio.BoundedSemaphore(_CONNECTIONS)
        self._session: aiohttp.ClientSession | None = None
        self._connector: _GatewayConnector | None = None
        self._raw = httpx.AsyncHTTPTransport(
            verify=self._context,
            trust_env=False,
            limits=httpx.Limits(max_connections=_CONNECTIONS, max_keepalive_connections=0),
        )

    def _session_for_request(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._connector = _GatewayConnector(ssl_context=self._context, limit=_CONNECTIONS)
            self._session = aiohttp.ClientSession(
                connector=self._connector,
                cookie_jar=aiohttp.DummyCookieJar(),
                auto_decompress=False,
                trust_env=False,
                skip_auto_headers={"Content-Type", "User-Agent", "Accept", "Accept-Encoding"},
            )
            self._session._retry_connection = False
        return self._session

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        timeout = request.extensions.get("timeout", {})
        try:
            async with asyncio.timeout(timeout.get("pool")):
                await self._slots.acquire()
        except TimeoutError:
            raise httpx.PoolTimeout("Gateway connection pool timed out", request=request) from None
        try:
            return await self._send(request, timeout)
        except BaseException:
            self._slots.release()
            raise

    async def _send(self, request: httpx.Request, timeout: dict) -> httpx.Response:
        session = self._session_for_request()
        try:
            headers = [(name.decode("ascii"), value.decode("utf-8")) for name, value in request.headers.raw]
        except UnicodeDecodeError:
            # aiohttp serializes field values as UTF-8. HTTPX can forward opaque octets verbatim.
            return await self._send_raw(request)
        try:
            content = request.content
        except httpx.RequestNotRead:
            # Preserve upload backpressure, downstream exceptions and per-write deadlines.
            return await self._send_raw(request)
        if (
            "expect" in request.headers
            or "transfer-encoding" in request.headers
            or (
                not content
                and "content-length" not in request.headers
                and request.method not in aiohttp.ClientRequest.GET_METHODS
            )
        ):
            return await self._send_raw(request)
        body = _BufferedUpload(content, timeout.get("write")) if content else None
        try:
            response = await session.request(
                request.method,
                URL(str(request.url), encoded=True),
                headers=headers,
                data=body,
                allow_redirects=False,
                timeout=aiohttp.ClientTimeout(
                    total=None,
                    connect=timeout.get("connect"),
                    sock_read=timeout.get("read"),
                    ceil_threshold=float("inf"),
                ),
            )
        except TimeoutError:
            raise httpx.TimeoutException("Upstream request timed out", request=request) from None
        except aiohttp.ClientError:
            raise httpx.NetworkError("Upstream request failed", request=request) from None

        if response.connection is not None and (protocol := response.connection.protocol) is not None:
            protocol.read_timeout = None
            protocol.start_timeout()

        async def close():
            response.release()
            await response.wait_for_close()

        try:
            return httpx.Response(
                response.status,
                headers=response.raw_headers,
                stream=_ResponseStream(_read_body(response, timeout.get("read")), close, self._slots.release),
            )
        except BaseException:
            response.close()
            raise

    async def _send_raw(self, request: httpx.Request) -> httpx.Response:
        connector = self._connector
        assert connector is not None
        connector.reserve_socket()
        try:
            response = await self._raw.handle_async_request(request)
        except BaseException:
            connector.reserved -= 1
            raise
        stream = response.stream
        assert isinstance(stream, httpx.AsyncByteStream)

        def release():
            connector.reserved -= 1
            self._slots.release()

        response.stream = _ResponseStream(stream.__aiter__(), stream.aclose, release)
        return response

    async def aclose(self) -> None:
        try:
            if self._session is not None:
                await self._session.close()
        finally:
            await self._raw.aclose()
