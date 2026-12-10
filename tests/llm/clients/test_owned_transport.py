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
from contextlib import asynccontextmanager

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from nemoguardrails.exceptions import LLMConnectionError, LLMTimeoutError
from nemoguardrails.llm.clients.openai_compatible import OpenAICompatibleClient


@asynccontextmanager
async def model_server(handler, **kwargs):
    app = web.Application()
    app.router.add_post("/chat/completions", handler)
    async with TestServer(app) as server:
        async with OpenAICompatibleClient(base_url=str(server.make_url("/")), **kwargs) as client:
            yield client


@pytest.mark.asyncio
async def test_owned_client_reuses_connection_and_preserves_request():
    peers = []

    async def reply(request):
        peers.append(request.transport.get_extra_info("peername"))
        assert request.headers["authorization"] == "Bearer test"
        assert request.query.getall("tag") == ["a", "b"]
        assert request.query["flag"] == "true"
        assert (await request.json())["model"] == "test"
        return web.json_response({"ok": True}, headers={"X-Request-ID": "test-id"})

    async with model_server(reply, api_key="test", custom_query={"tag": ["a", "b"], "flag": True}) as client:
        for _ in range(2):
            result = await client.chat_completion("test", [])
            assert result.body == {"ok": True}
            assert result.headers["x-request-id"] == "test-id"
    assert len(set(peers)) == 1


@pytest.mark.asyncio
async def test_owned_client_read_timeout():
    release = asyncio.Event()

    async def stall(request):
        await release.wait()
        return web.json_response({})

    async with model_server(stall, timeout=0.05, max_retries=0) as client:
        try:
            with pytest.raises(LLMTimeoutError):
                await client.chat_completion("test", [])
        finally:
            release.set()


@pytest.mark.asyncio
async def test_stream_disconnect_after_first_event_is_never_retried():
    calls = 0

    async def disconnect(request):
        nonlocal calls
        calls += 1
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"token":1}\r\n\r\n')
        request.transport.close()
        return response

    async with model_server(disconnect, max_retries=2) as client:
        stream = client.stream_chat_completion("test", [])
        assert (await anext(stream)).body == {"token": 1}
        with pytest.raises(LLMConnectionError):
            await anext(stream)
    assert calls == 1
