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
import contextvars
import ssl
from collections.abc import AsyncIterator, Awaitable, Callable

import aiohttp
import httpx
from aiohttp.abc import AbstractStreamWriter
from aiohttp.client_proto import ResponseHandler
from aiohttp.client_reqrep import ConnectionKey
from aiohttp.tracing import Trace
from yarl import URL

_CONNECTIONS = 100
_IDLE_CONNECTIONS = 20
_MAX_RESPONSE_FIELD_SIZE = 16 * 1024


# On aiohttp >=3.14.4, _create_connection sees a reservation in _acquired
# and _release returns (protocol, release time) pairs to per-origin _conns
# queues. The pool and disconnect tests run with locked and upgraded dependencies.
class _GatewayConnector(aiohttp.TCPConnector):
    """Count fallback sockets and idle connections across all providers."""

    def __init__(self, context: ssl.SSLContext, fallback: set[httpx.AsyncHTTPTransport]):
        super().__init__(ssl=context, limit=_CONNECTIONS, keepalive_timeout=5)
        self._fallback = fallback

    def _idle_count(self) -> int:
        return sum(map(len, self._conns.values()))

    def make_room(self) -> None:
        # Each fallback transport owns at most one connection. The oldest idle
        # protocol is first in each origin's queue of (protocol, release time).
        if self._conns and len(self._acquired) + len(self._fallback) + self._idle_count() > self.limit:
            key = min(self._conns, key=lambda origin: self._conns[origin][0][1])
            idle = self._conns[key]
            protocol, _ = idle.popleft()
            protocol.close()
            if not idle:
                del self._conns[key]

    async def _create_connection(
        self, req: aiohttp.ClientRequest, traces: list[Trace], timeout: aiohttp.ClientTimeout
    ) -> ResponseHandler:
        # aiohttp has already counted this reservation in _acquired.
        self.make_room()
        return await super()._create_connection(req, traces, timeout)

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

    def __init__(
        self,
        body: AsyncIterator[bytes],
        close: Callable[[], Awaitable[None]],
        abort: Callable[[], Awaitable[None]],
        release: Callable[[], None],
        on_abort_failure: Callable[["_ResponseStream"], None] | None = None,
    ):
        self._body = body
        self._close = close
        self._abort = abort
        self._release = release
        self._on_abort_failure = on_abort_failure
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
            if self._closed:
                return
            try:
                await self._close()
            except BaseException:
                # Retry the abort if the cleanup budget interrupts it. Never return
                # capacity while a failed stream might still own a live socket.
                if self._close is self._abort:
                    raise
                self._close = self._abort
                try:
                    await self._abort()
                except BaseException:
                    if self._on_abort_failure is not None:
                        self._on_abort_failure(self)
                    raise
                self._finish_close()
                raise
            self._finish_close()

    def _finish_close(self) -> None:
        self._release()
        self._closed = True


class GatewayHTTPTransport(httpx.AsyncBaseTransport):
    """Stream ordinary provider replies through aiohttp and preserve HTTPX upload semantics."""

    def __init__(self) -> None:
        self._context = httpx.create_ssl_context(trust_env=False)
        # Admission lasts until downstream close, even if aiohttp already
        # returned the socket to its idle queue after receiving the body.
        self._slots = asyncio.BoundedSemaphore(_CONNECTIONS)
        self._session: aiohttp.ClientSession | None = None
        self._connector: _GatewayConnector | None = None
        self._raw: set[httpx.AsyncHTTPTransport] = set()
        self._closing = False
        self._cleanup: set[asyncio.Task[None]] = set()

    def _session_for_request(self) -> aiohttp.ClientSession:
        if self._session is None:
            self._connector = _GatewayConnector(self._context, self._raw)
            self._session = aiohttp.ClientSession(
                connector=self._connector,
                max_field_size=_MAX_RESPONSE_FIELD_SIZE,
                cookie_jar=aiohttp.DummyCookieJar(),
                auto_decompress=False,
                trust_env=False,
                skip_auto_headers={"Content-Type", "User-Agent", "Accept", "Accept-Encoding"},
            )
            # A proxy must never replay a request after a disconnect.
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
            # aiohttp detects repeated fields by exact spelling before inserting
            # into a case-insensitive mapping. Use the first spelling throughout.
            names: dict[bytes, str] = {}
            headers = [
                (names.setdefault(name.lower(), name.decode("ascii")), value.decode("utf-8"))
                for name, value in request.headers.raw
            ]
        except UnicodeDecodeError:
            # aiohttp serializes field values as UTF-8. HTTPX can forward opaque octets verbatim.
            return await self._send_raw(request)
        try:
            content = request.content
        except httpx.RequestNotRead:
            # Preserve upload backpressure, downstream exceptions and per-write deadlines.
            return await self._send_raw(request)
        if (
            # yarl drops a bare query separator. HTTPX retains the exact target.
            (not request.url.query and request.url.raw_path.endswith(b"?"))
            or "expect" in request.headers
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

        # Once headers arrive, time only reads requested by the downstream consumer.
        if response.connection is not None and (protocol := response.connection.protocol) is not None:
            protocol.read_timeout = None
            protocol.start_timeout()

        async def close():
            response.release()
            await response.wait_for_close()

        async def abort():
            response.close()

        try:
            return httpx.Response(
                response.status,
                headers=response.raw_headers,
                stream=_ResponseStream(_read_body(response, timeout.get("read")), close, abort, self._slots.release),
            )
        except BaseException:
            response.close()
            raise

    async def _send_raw(self, request: httpx.Request) -> httpx.Response:
        connector = self._connector
        assert connector is not None
        # Raw connections are never reused. Give each upload its own transport
        # so aborting one broken stream cannot disconnect concurrent callers.
        raw = httpx.AsyncHTTPTransport(
            verify=self._context, trust_env=False, limits=httpx.Limits(max_connections=1, max_keepalive_connections=0)
        )
        self._raw.add(raw)
        try:
            connector.make_room()
            response = await raw.handle_async_request(request)
        except BaseException:
            await raw.aclose()
            self._raw.discard(raw)
            raise
        stream = response.stream
        assert isinstance(stream, httpx.AsyncByteStream)

        async def close():
            await stream.aclose()
            await raw.aclose()

        def release():
            self._raw.discard(raw)
            self._slots.release()

        response.stream = _ResponseStream(stream.__aiter__(), close, raw.aclose, release, self._retry_abort)
        return response

    def _retry_abort(self, stream: _ResponseStream) -> None:
        # The caller can disappear after bounded cleanup. Keep its slot reserved
        # until the same serialized close succeeds, even if nobody else calls it.
        async def retry() -> None:
            delay = 0.1
            while True:
                await asyncio.sleep(delay)
                try:
                    async with asyncio.timeout(5):
                        await stream.aclose()
                    return
                except Exception:
                    delay = min(5, delay * 2)

        if self._closing:
            return
        task = asyncio.create_task(retry(), context=contextvars.Context())
        self._cleanup.add(task)
        task.add_done_callback(self._cleanup.discard)

    async def aclose(self) -> None:
        self._closing = True
        if self._cleanup:
            tasks = tuple(self._cleanup)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            if self._session is not None:
                await self._session.close()
        finally:
            for raw in tuple(self._raw):
                await raw.aclose()
                self._raw.discard(raw)
