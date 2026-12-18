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

import asyncio
import json
import logging
import random
import warnings
from dataclasses import dataclass, field
from itertools import count
from typing import Any, AsyncGenerator, Dict, Mapping, Optional, cast
from urllib.parse import urlparse

import aiohttp
import httpx

from nemoguardrails.exceptions import LLMConnectionError, LLMResponseValidationError, LLMTimeoutError
from nemoguardrails.guardrails.guardrails_types import NO_REQUEST_ID, get_request_id
from nemoguardrails.llm.clients._aiohttp import AiohttpModelClient, model_proxy
from nemoguardrails.llm.clients._errors import (
    ErrorContext,
    _parse_retry_after_value,
    _sanitize,
    raise_for_sse_error,
    raise_for_status,
)
from nemoguardrails.llm.clients._sse import SSEDecoder
from nemoguardrails.llm.clients.constants import (
    DEFAULT_CONNECTION_LIMITS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT,
    INITIAL_RETRY_DELAY,
    MAX_RETRY_AFTER,
    MAX_RETRY_DELAY,
    RETRYABLE_STATUS_CODES,
)

log = logging.getLogger(__name__)


_CONNECTION_ERRORS = (
    aiohttp.ClientConnectionError,
    aiohttp.ClientPayloadError,
    aiohttp.ClientResponseError,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)

_STALE_LOOP_MARKERS = (
    "event loop is closed",
    "different loop",
    "different event loop",
)


def _is_stale_loop_error(err: BaseException) -> bool:
    """Return True if ``err`` is a RuntimeError caused by a stale loop binding.

    CPython raises one of several messages when an httpx transport (or any
    asyncio primitive it owns) is reused on a loop other than the one it
    was created on:
      * 'Event loop is closed' (BaseEventLoop._check_closed) when the
        original loop has been closed.
      * '<asyncio.X object> is bound to a different event loop' (Lock /
        Event / Semaphore / Queue) when the original loop is still alive.
      * 'got Future attached to a different loop' / 'Task got Future ...'
        when a Future created in another loop is awaited.

    All three are transient: httpx invalidates the stale primitive on retry
    and rebuilds it in the running loop.
    """
    text = str(err).lower()
    return any(marker in text for marker in _STALE_LOOP_MARKERS)


@dataclass(frozen=True)
class HTTPResponse:
    body: Dict[str, Any]
    headers: Mapping[str, str] = field(default_factory=dict)
    status_code: int = 200


class BaseClient:
    def __init__(
        self,
        base_url: str,
        api_key: Optional[str] = None,
        timeout: Optional[float] = None,
        connect_timeout: Optional[float] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        custom_headers: Optional[Dict[str, str]] = None,
        custom_query: Optional[Dict[str, Any]] = None,
        http_client: Optional[httpx.AsyncClient] = None,
        lazy_client: bool = False,
    ):
        """Initialize the HTTP-backed LLM client.

        custom_headers takes precedence over api_key-derived headers.
        Passing custom_headers={"Authorization": "..."} overrides the
        Bearer token built from api_key, allowing custom auth schemes
        (Basic, raw JWT, pre-signed tokens, multi-scheme) to be used
        alongside the env-var-driven api_key default.
        """
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._max_retries = max_retries
        self._custom_headers = custom_headers or {}
        self._custom_query = custom_query or {}

        if api_key and base_url.startswith("http://"):
            host = (urlparse(base_url).hostname or "").lower()
            if host not in ("localhost", "127.0.0.1", "::1") and not host.endswith(".local"):
                warnings.warn(
                    f"API key will be sent over plaintext HTTP to {base_url}; use https:// for production deployments.",
                    UserWarning,
                    stacklevel=2,
                )

        if http_client is not None and not isinstance(http_client, httpx.AsyncClient):
            raise TypeError(f"Invalid http_client argument; expected httpx.AsyncClient but got {type(http_client)}")

        _timeout = timeout if timeout is not None else cast(Optional[float], DEFAULT_TIMEOUT.read)
        _connect_timeout = (
            connect_timeout if connect_timeout is not None else cast(Optional[float], DEFAULT_TIMEOUT.connect)
        )
        self._owns_client = http_client is None
        self._lazy_client = lazy_client
        self._transport_close_failed = False
        self._timeout = httpx.Timeout(_timeout, connect=_connect_timeout)
        self._http_client: httpx.AsyncClient | AiohttpModelClient | None = http_client
        if self._http_client is None and not lazy_client:
            self._http_client = self._new_http_client()

    def _new_http_client(self) -> httpx.AsyncClient | AiohttpModelClient:
        proxy = model_proxy(self._base_url)
        if proxy and urlparse(proxy).scheme.startswith("socks"):
            # aiohttp has no SOCKS connector. Preserve existing httpx[socks] deployments.
            return httpx.AsyncClient(timeout=self._timeout, limits=DEFAULT_CONNECTION_LIMITS)
        return AiohttpModelClient(self._timeout, proxy)

    @property
    def _client(self) -> httpx.AsyncClient | AiohttpModelClient:
        if self._http_client is None:
            self._http_client = self._new_http_client()
        return self._http_client

    @_client.setter
    def _client(self, client: httpx.AsyncClient) -> None:
        self._http_client = client

    @property
    def provider_name(self) -> Optional[str]:
        return None

    @property
    def provider_url(self) -> Optional[str]:
        return None

    @property
    def api_key(self) -> Optional[str]:
        """The bearer token/API key used for the Authorization header."""
        return self._api_key

    @api_key.setter
    def api_key(self, value: Optional[str]) -> None:
        """Update the API key in place.

        Safe to call between requests on an in-flight client: headers are
        rebuilt fresh per call in ``_build_headers()``, so this only affects
        requests started after the assignment. Intended for callers that hold
        one long-lived client/model across many short-lived credential
        rotations (e.g. OAuth client-credentials tokens).
        """
        self._api_key = value

    def _error_context(self) -> ErrorContext:
        return ErrorContext(
            model_name=None,
            provider_name=None,
            base_url=self.provider_url,
        )

    def _build_headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        for name, value in self._custom_headers.items():
            existing = next((k for k in headers if k.lower() == name.lower()), None)
            if existing is not None:
                del headers[existing]
            headers[name] = value
        return headers

    @staticmethod
    def _should_retry(status_code: int, headers: Any) -> bool:
        should = (headers.get("x-should-retry") or "").lower()
        if should == "false":
            return False
        if should == "true":
            return True
        return status_code in RETRYABLE_STATUS_CODES

    @staticmethod
    def _calculate_retry_delay(headers: Any, retries_attempted: int) -> float:
        retry_after = headers.get("retry-after")
        if retry_after:
            delay = _parse_retry_after_value(retry_after)
            if delay is not None and 0 < delay <= MAX_RETRY_AFTER:
                return delay
            if delay is None:
                log.debug("Ignoring unparseable Retry-After=%r", retry_after)
            else:
                log.debug("Ignoring Retry-After=%r (out of range, max=%s)", retry_after, MAX_RETRY_AFTER)

        sleep_cap = min(INITIAL_RETRY_DELAY * (2.0**retries_attempted), MAX_RETRY_DELAY)
        return random.uniform(0, sleep_cap)

    async def _sleep_for_retry(self, retries_attempted: int, headers: Any = None) -> None:
        delay = self._calculate_retry_delay(headers or {}, retries_attempted)
        log.info("Retrying (delay=%.1fs, attempted=%d)", delay, retries_attempted)
        await asyncio.sleep(delay)

    @staticmethod
    def _log_post(payload: Dict[str, Any], *, streaming: bool = False) -> None:
        request_id = get_request_id()
        prefix = "" if request_id == NO_REQUEST_ID else f"[{request_id}] "
        log.info("%sHTTP POST model=%s%s", prefix, payload.get("model", "unknown"), " (stream)" if streaming else "")

    async def _apost(self, path: str, payload: Dict[str, Any]) -> HTTPResponse:
        self._log_post(payload)
        retries_remaining = self._max_retries
        retries_attempted = 0
        ctx = self._error_context()

        while True:
            try:
                response = await self._client.post(
                    f"{self._base_url}{path}",
                    json=payload,
                    headers=self._build_headers(),
                    params=self._custom_query or None,
                )
            except (TimeoutError, httpx.TimeoutException) as err:
                if retries_remaining > 0:
                    await self._sleep_for_retry(retries_attempted)
                    retries_remaining -= 1
                    retries_attempted += 1
                    continue
                raise LLMTimeoutError(0, f"Request timed out: {_sanitize(str(err))}", **ctx.as_kwargs()) from err
            except _CONNECTION_ERRORS as err:
                if retries_remaining > 0:
                    await self._sleep_for_retry(retries_attempted)
                    retries_remaining -= 1
                    retries_attempted += 1
                    continue
                raise LLMConnectionError(0, f"Connection error: {_sanitize(str(err))}", **ctx.as_kwargs()) from err
            except RuntimeError as err:
                if not _is_stale_loop_error(err):
                    raise
                if retries_remaining > 0:
                    log.warning("Retrying after stale event loop binding: %s", err)
                    await self._sleep_for_retry(retries_attempted)
                    retries_remaining -= 1
                    retries_attempted += 1
                    continue
                raise LLMConnectionError(0, f"Stale event loop: {err}", **ctx.as_kwargs()) from err

            if self._should_retry(response.status_code, response.headers) and retries_remaining > 0:
                await self._sleep_for_retry(retries_attempted, response.headers)
                retries_remaining -= 1
                retries_attempted += 1
                continue

            if response.status_code >= 400:
                raise_for_status(response.status_code, response.text, response.headers, ctx)
            try:
                data = response.json()
            except json.JSONDecodeError as err:
                raise LLMResponseValidationError(
                    f"Provider returned non-JSON response (status={response.status_code}, "
                    f"content-type={response.headers.get('content-type')!r}): {err}",
                    response_data=None,
                    **ctx.as_kwargs(),
                ) from err
            return HTTPResponse(body=data, headers=dict(response.headers), status_code=response.status_code)

    async def _apost_stream(self, path: str, payload: Dict[str, Any]) -> AsyncGenerator[HTTPResponse, None]:
        self._log_post(payload, streaming=True)
        retry_headers = None
        ctx = self._error_context()

        for attempt in count():
            if attempt:
                await self._sleep_for_retry(attempt - 1, retry_headers)
            retry_headers = None
            first_yielded = False
            try:
                async with self._client.stream(
                    "POST",
                    f"{self._base_url}{path}",
                    json=payload,
                    headers=self._build_headers(),
                    params=self._custom_query or None,
                ) as response:
                    if self._should_retry(response.status_code, response.headers) and attempt < self._max_retries:
                        await response.aread()
                        retry_headers = response.headers
                        continue

                    if response.status_code >= 400:
                        await response.aread()
                        raise_for_status(response.status_code, response.text, response.headers, ctx)

                    response_headers = dict(response.headers)
                    response_status = response.status_code
                    decoder = SSEDecoder()
                    async for line in response.aiter_lines():
                        sse = decoder.decode(line)
                        if sse is None:
                            continue
                        if sse.data.startswith("[DONE]"):
                            return
                        try:
                            parsed = sse.json()
                        except json.JSONDecodeError as err:
                            raise LLMResponseValidationError(
                                f"Malformed SSE chunk: {sse.data[:200]!r}: {err}",
                                response_data=None,
                                **ctx.as_kwargs(),
                            ) from err
                        self._check_sse_error(parsed, response.headers, ctx)
                        first_yielded = True
                        yield HTTPResponse(body=parsed, headers=response_headers, status_code=response_status)

                    sse = decoder.decode("")
                    if sse is not None and not sse.data.startswith("[DONE]"):
                        try:
                            parsed = sse.json()
                        except json.JSONDecodeError as err:
                            raise LLMResponseValidationError(
                                f"Malformed trailing SSE chunk: {sse.data[:200]!r}: {err}",
                                response_data=None,
                                **ctx.as_kwargs(),
                            ) from err
                        self._check_sse_error(parsed, response.headers, ctx)
                        yield HTTPResponse(body=parsed, headers=response_headers, status_code=response_status)
                    return
            except (TimeoutError, httpx.TimeoutException) as err:
                if first_yielded or attempt >= self._max_retries:
                    raise LLMTimeoutError(0, f"Request timed out: {_sanitize(str(err))}", **ctx.as_kwargs()) from err
            except _CONNECTION_ERRORS as err:
                if first_yielded or attempt >= self._max_retries:
                    raise LLMConnectionError(0, f"Connection error: {_sanitize(str(err))}", **ctx.as_kwargs()) from err
            except RuntimeError as err:
                if not _is_stale_loop_error(err):
                    raise
                if first_yielded or attempt >= self._max_retries:
                    raise LLMConnectionError(0, f"Stale event loop: {err}", **ctx.as_kwargs()) from err
                log.warning("Retrying stream after stale event loop binding: %s", err)

    def _check_sse_error(self, parsed: Any, headers: Any, ctx: Optional[ErrorContext] = None) -> None:
        if not isinstance(parsed, dict) or "error" not in parsed:
            return
        raise_for_sse_error(parsed, headers, ctx)

    def is_closed(self) -> bool:
        return self._http_client is None or self._http_client.is_closed

    async def close(self) -> None:
        if not self._owns_client or self._http_client is None:
            return
        if self._transport_close_failed:
            raise RuntimeError(
                "Model HTTP transport cleanup is incomplete. Recreate the runtime before using it again."
            )

        try:
            await self._http_client.aclose()
        except BaseException:
            # HTTPX skips transport cleanup once marked closed. The aiohttp
            # client retains unfinished sessions so a later close can finish.
            self._transport_close_failed = (
                self._lazy_client and isinstance(self._http_client, httpx.AsyncClient) and self._http_client.is_closed
            )
            raise
        if self._lazy_client:
            self._http_client = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
