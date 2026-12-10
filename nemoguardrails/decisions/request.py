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

"""HTTP transport and response validation for native decision APIs."""

from typing import Any

from nemoguardrails.http import (
    HTTPClient,
    HTTPClientError,
    HTTPResponseDecodeError,
    HTTPTimeoutError,
    HTTPTLSConfig,
    RetryPolicy,
    create_http_client,
    http_call,
)
from nemoguardrails.http.composition import ensure_retrying_http_client

# The default policy excludes POST. Respect an injected client's explicit retry policy.
_RETRY_POLICY = RetryPolicy()
AUTH_FAILURE_STATUS_CODES = frozenset({401, 403})


class DecisionModelError(ValueError):
    """The decision service could not return a valid assessment."""


class DecisionModelAuthError(DecisionModelError):
    """The decision model rejected the credentials (HTTP 401 or 403)."""


async def post_decision(
    server_endpoint: str,
    payload: dict[str, Any],
    api_key: str | None,
    http_client: HTTPClient | None,
    timeout: float,
    verify_ssl: bool,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        response = await http_call(
            ensure_retrying_http_client(http_client, _RETRY_POLICY) if http_client is not None and verify_ssl else None,
            "POST",
            server_endpoint,
            json=payload,
            headers=headers,
            timeout=timeout,
            raise_for_status=False,
            factory=lambda: ensure_retrying_http_client(
                create_http_client(timeout=timeout, tls=HTTPTLSConfig(verify=verify_ssl)), _RETRY_POLICY
            ),
        )
    except HTTPTimeoutError as err:
        raise DecisionModelError(f"Decision model call timed out after {timeout} seconds.") from err
    except HTTPClientError as err:
        raise DecisionModelError(f"Decision model call failed: {type(err).__name__}") from err

    if response.status_code in AUTH_FAILURE_STATUS_CODES:
        raise DecisionModelAuthError(
            f"Decision model authentication failed (HTTP {response.status_code}); "
            "check the API key and api_key_env_var."
        )
    if response.status_code != 200:
        # Deliberately omit the response body: it can echo request content.
        raise DecisionModelError(f"Decision model call failed with status code {response.status_code}.")

    try:
        data = response.json()
    except HTTPResponseDecodeError as err:
        raise DecisionModelError("Failed to parse Decision model response as JSON.") from err

    if not isinstance(data, dict):
        raise DecisionModelError("Invalid decision model response: missing answers.")
    return data
