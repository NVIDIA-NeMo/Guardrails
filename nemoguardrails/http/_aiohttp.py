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

"""aiohttp connection pooling for buffered library-rail HTTP requests."""

import ssl

import aiohttp
import httpx
from yarl import URL

from nemoguardrails.http._connector import BoundedTCPConnector
from nemoguardrails.http.transport import HttpxHTTPClient

_MAX_RESPONSE_FIELD_SIZE = 16 * 1024


class _BufferedRequest(aiohttp.ClientRequest):
    def update_expect_continue(self, expect: bool = False) -> None:
        # Preserve the caller's Expect header, but send the body immediately like HTTPX.
        # Some servers read the body without sending an interim response.
        if expect:
            super().update_expect_continue(expect)


class _AiohttpTransport(httpx.AsyncBaseTransport):
    def __init__(self, context: ssl.SSLContext):
        self._context = context
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        # RailsManager can be constructed before its event loop starts.
        if self._session is None:
            self._session = aiohttp.ClientSession(
                request_class=_BufferedRequest,
                max_field_size=_MAX_RESPONSE_FIELD_SIZE,
                connector=BoundedTCPConnector(ssl_context=self._context),
                cookie_jar=aiohttp.DummyCookieJar(),
                timeout=aiohttp.ClientTimeout(total=None),
                auto_decompress=False,
                skip_auto_headers={"Content-Type", "User-Agent", "Accept-Encoding", "Accept"},
            )
            # Only the action's configured retry policy may resend a request.
            self._session._retry_connection = False
        return self._session

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.scheme not in {"http", "https"}:
            raise httpx.UnsupportedProtocol("Expected an HTTP or HTTPS URL", request=request)
        body = await request.aread()
        headers = httpx.Headers(request.headers)
        chunked = headers.pop("Transfer-Encoding", None)
        length = headers.get("Content-Length")
        if length is not None:
            size = str(len(body))
            if not length or (length.lstrip("0") or "0") != size:
                raise httpx.LocalProtocolError("Invalid request content length", request=request)
            headers["Content-Length"] = size
        if chunked is not None:
            if chunked.lower() != "chunked":
                raise httpx.LocalProtocolError("Invalid request transfer encoding", request=request)
            # HTTPX adds a length for buffered bodies even with explicit chunked encoding.
            headers.pop("Content-Length", None)
        # HTTPX has already applied URL credentials, cookies, and redirect policy.
        url = request.url.copy_with(username=None, password=None, fragment=None)
        target = URL(str(url), encoded=True)
        # yarl drops a bare query separator. Preserve it in the encoded request target.
        if not url.query and url.raw_path.endswith(b"?"):
            target = target.with_path(target.raw_path + "?", encoded=True)
        try:
            async with self._get_session().request(
                request.method,
                target,
                headers=headers.multi_items(),
                data=body or None,
                chunked=True if chunked else None,
                allow_redirects=False,
            ) as response:
                version = response.version
                return httpx.Response(
                    response.status,
                    headers=response.raw_headers or httpx.Headers(list(response.headers.items()), encoding="utf-8"),
                    stream=httpx.ByteStream(await response.read()),
                    extensions={"http_version": f"HTTP/{version.major}.{version.minor}".encode("ascii")}
                    if version
                    else {},
                )
        except TimeoutError:
            raise httpx.TimeoutException("HTTP request timed out", request=request) from None
        except aiohttp.ClientError:
            raise httpx.TransportError("HTTP transport failed", request=request) from None

    async def aclose(self) -> None:
        if self._session is not None:
            await self._session.close()


class AiohttpHTTPClient(HttpxHTTPClient):
    """Keep HTTPX request semantics and send direct requests through aiohttp."""

    @staticmethod
    def _build_httpx_client(
        *, limits: httpx.Limits, follow_redirects: bool, verify: bool | str, cert: tuple[str, str] | None
    ) -> httpx.AsyncClient:
        from httpx._utils import get_environment_proxies

        context = httpx.create_ssl_context(verify=verify)
        if cert is not None:
            context.load_cert_chain(*cert)
        # A custom default transport disables HTTPX's automatic environment mounts.
        # Keep proxied requests on HTTPX, including SOCKS, and route bypasses directly.
        mounts = {
            pattern: httpx.AsyncHTTPTransport(proxy=httpx.Proxy(proxy), verify=context, limits=limits)
            if proxy
            else None
            for pattern, proxy in get_environment_proxies().items()
        }
        return httpx.AsyncClient(
            transport=_AiohttpTransport(context), mounts=mounts, follow_redirects=follow_redirects, timeout=None
        )
