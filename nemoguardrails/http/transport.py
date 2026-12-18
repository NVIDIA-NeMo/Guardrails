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

"""HTTPX transport adapter for the transport-neutral HTTP client contract."""

import asyncio
from typing import Any, Mapping

import httpx

from nemoguardrails.http._url import sanitize_url
from nemoguardrails.http.errors import HTTPConnectionError, HTTPTimeoutError
from nemoguardrails.http.types import HTTPResponse, HTTPTLSConfig

_DEFAULT_TIMEOUT_SECONDS = 30.0


def _sanitize_request_error(error: httpx.RequestError) -> httpx.RequestError:
    try:
        request = error.request
    except RuntimeError:
        return error
    error.request = httpx.Request(request.method, sanitize_url(str(request.url)))
    return error


class HttpxHTTPClient:
    """Adapt an HTTPX asynchronous client to the neutral HTTP contract.

    A client created by this adapter is owned and closed by the adapter. An
    injected client remains owned by its caller. The configured timeout covers
    the complete request rather than each HTTPX timeout phase independently.
    """

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        timeout: float | None = _DEFAULT_TIMEOUT_SECONDS,
        limits: httpx.Limits | None = None,
        follow_redirects: bool = False,
        tls: HTTPTLSConfig | None = None,
    ):
        """Initialize the HTTPX adapter.

        Args:
            client: Optional caller-owned HTTPX client.
            timeout: Default total timeout for owned clients, in seconds.
            limits: Connection-pool limits for an owned client.
            follow_redirects: Whether an owned client follows redirects.
            tls: TLS settings for an owned client.

        Raises:
            ValueError: If the configured timeout is not positive or owned-client
                options are supplied with an injected client.
        """

        if client is not None and tls is not None:
            raise ValueError("TLS configuration cannot be combined with an injected HTTPX client")
        if client is not None and (timeout != _DEFAULT_TIMEOUT_SECONDS or limits is not None or follow_redirects):
            raise ValueError("Owned-client options cannot be used with an injected HTTPX client")
        if timeout is not None and timeout <= 0:
            raise ValueError("HTTP timeout must be greater than zero")
        tls_config = tls or HTTPTLSConfig()
        verify: bool | str = tls_config.verify
        if tls_config.verify and tls_config.ca_bundle is not None:
            verify = tls_config.ca_bundle
        cert = None
        if tls_config.client_certificate is not None and tls_config.client_key is not None:
            cert = (tls_config.client_certificate, tls_config.client_key)
        self._owns_client = client is None
        self._timeout = timeout if self._owns_client else None
        self._client = client or self._build_httpx_client(
            limits=limits or httpx.Limits(max_connections=100, max_keepalive_connections=20),
            follow_redirects=follow_redirects,
            verify=verify,
            cert=cert,
        )
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    @staticmethod
    def _build_httpx_client(
        *, limits: httpx.Limits, follow_redirects: bool, verify: bool | str, cert: tuple[str, str] | None
    ) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=None, limits=limits, follow_redirects=follow_redirects, verify=verify, cert=cert
        )

    async def request(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        content: bytes | str | None = None,
        timeout: float | None = None,
    ) -> HTTPResponse:
        """Send one request and materialize the HTTPX response.

        Args:
            method: HTTP method.
            url: Absolute request URL.
            headers: Optional request headers.
            params: Optional query parameters.
            json: Optional JSON-serializable request body.
            content: Optional raw request body.
            timeout: Optional per-request total timeout in seconds.

        Returns:
            A neutral response containing copied headers and body bytes.

        Raises:
            HTTPTimeoutError: If the request exceeds its total timeout.
            HTTPConnectionError: If HTTPX reports a request failure.
            ValueError: If the per-request timeout is not positive.
        """

        kwargs: dict[str, Any] = {
            "headers": headers,
            "params": params,
            "json": json,
            "content": content,
        }
        deadline = timeout if timeout is not None else self._timeout
        if deadline is not None and deadline <= 0:
            raise ValueError("HTTP timeout must be greater than zero")
        try:
            response = await asyncio.wait_for(
                self._client.request(method, url, **kwargs),
                timeout=deadline,
            )
        except asyncio.TimeoutError as error:
            raise HTTPTimeoutError("HTTP request timed out") from error
        except httpx.TimeoutException as error:
            raise HTTPTimeoutError("HTTP request timed out") from _sanitize_request_error(error)
        except httpx.RequestError as error:
            raise HTTPConnectionError("HTTP transport failed") from _sanitize_request_error(error)
        return HTTPResponse(
            status_code=response.status_code,
            headers=dict(response.headers),
            content=response.content,
            extensions={"http_version": response.http_version},
        )

    async def close(self) -> None:
        """Close owned resources, retaining unfinished cleanup for another call.

        Caller cancellation leaves the transport close running; later calls
        await the same attempt. A failed close remains failed because HTTPX may
        already have discarded partially closed connection state.
        """

        if self._closed:
            return
        if self._owns_client:
            if self._close_task is None:
                self._close_task = asyncio.create_task(self._client.aclose(), name="guardrails-httpx-close")
            await asyncio.shield(self._close_task)
        self._closed = True

    async def __aenter__(self) -> "HttpxHTTPClient":
        """Return this client from an asynchronous context manager."""

        return self

    async def __aexit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Close owned resources when leaving an asynchronous context."""

        await self.close()
