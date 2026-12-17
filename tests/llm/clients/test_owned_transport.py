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
from unittest.mock import AsyncMock, Mock

import aiohttp
import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from nemoguardrails.exceptions import LLMConnectionError, LLMTimeoutError
from nemoguardrails.llm.clients._aiohttp import AiohttpModelClient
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
@pytest.mark.parametrize("timeout", [0, 0.05])
async def test_owned_client_read_timeout(timeout):
    release = asyncio.Event()

    async def stall(request):
        await release.wait()
        return web.json_response({})

    async with model_server(stall, timeout=timeout, max_retries=0) as client:
        try:
            async with asyncio.timeout(2):
                with pytest.raises(LLMTimeoutError):
                    await client.chat_completion("test", [])
        finally:
            release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_party", ["caller", "provider"])
async def test_stream_read_timeout_after_first_event(slow_party):
    release = asyncio.Event()

    async def reply(request):
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"token":1}\n\n')
        await release.wait()
        if slow_party == "caller":
            await response.write(b'data: {"token":2}\n\ndata: [DONE]\n\n')
        return response

    async with model_server(reply, timeout=0.1, max_retries=0) as client:
        stream = client.stream_chat_completion("test", [])
        try:
            assert (await anext(stream)).body == {"token": 1}
            if slow_party == "caller":
                await asyncio.sleep(0.25)
                release.set()
                assert (await anext(stream)).body == {"token": 2}
            else:
                async with asyncio.timeout(2):
                    with pytest.raises(LLMTimeoutError):
                        await anext(stream)
        finally:
            release.set()
            await stream.aclose()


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


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 0, -1])
async def test_model_pool_requires_positive_limit(monkeypatch, limit):
    from nemoguardrails.llm.clients.constants import DEFAULT_CONNECTION_LIMITS

    monkeypatch.setattr(DEFAULT_CONNECTION_LIMITS, "max_connections", limit)
    client = AiohttpModelClient(httpx.Timeout(1), proxy=None)
    with pytest.raises(ValueError, match="positive max_connections"):
        async with client._session_for_request():
            pytest.fail("Invalid pool limit admitted a request")


@pytest.mark.asyncio
async def test_cancelling_stream_releases_only_pool_slot(monkeypatch):
    from nemoguardrails.llm.clients.constants import DEFAULT_CONNECTION_LIMITS

    monkeypatch.setattr(DEFAULT_CONNECTION_LIMITS, "max_connections", 1)
    release = asyncio.Event()

    async def reply(request):
        if (await request.json()).get("stream"):
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b'data: {"token":1}\n\n')
            await release.wait()
            return response
        return web.json_response({"ok": True})

    async with model_server(reply, max_retries=0) as client:
        try:
            stream = client.stream_chat_completion("test", [])
            assert (await anext(stream)).body == {"token": 1}
            pending = asyncio.create_task(anext(stream))
            await asyncio.sleep(0)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            async with asyncio.timeout(2):
                assert (await client.chat_completion("test", [])).body == {"ok": True}
        finally:
            release.set()


@pytest.mark.asyncio
async def test_owned_client_can_be_used_on_two_event_loops():
    peers = []

    async def reply(request):
        peers.append(request.transport.get_extra_info("peername"))
        return web.json_response({})

    async with model_server(reply) as client:
        await client.chat_completion("test", [])

        async def other_loop():
            await client.chat_completion("test", [])
            await client.chat_completion("test", [])

        await asyncio.to_thread(asyncio.run, other_loop())
        await client.chat_completion("test", [])
    assert peers[0] == peers[3]
    assert peers[1] == peers[2]
    assert peers[0] != peers[1]


@pytest.mark.asyncio
async def test_pool_wait_has_separate_deadline(monkeypatch):
    from nemoguardrails.llm.clients.constants import DEFAULT_CONNECTION_LIMITS

    monkeypatch.setattr(DEFAULT_CONNECTION_LIMITS, "max_connections", 1)
    release = asyncio.Event()
    calls = 0

    async def hold(request):
        nonlocal calls
        calls += 1
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b'data: {"token":1}\n\n')
        await release.wait()
        return response

    async with model_server(hold, timeout=0.1, connect_timeout=5, max_retries=0) as client:
        stream = client.stream_chat_completion("test", [])
        try:
            assert (await anext(stream)).body == {"token": 1}
            with pytest.raises(LLMTimeoutError):
                async with asyncio.timeout(2):
                    await client.chat_completion("test", [])
            assert calls == 1
        finally:
            release.set()
            await stream.aclose()


@pytest.mark.asyncio
async def test_stream_retry_backoff_releases_pool_slot(monkeypatch):
    from nemoguardrails.llm.clients.constants import DEFAULT_CONNECTION_LIMITS

    monkeypatch.setattr(DEFAULT_CONNECTION_LIMITS, "max_connections", 1)
    in_backoff, resume = asyncio.Event(), asyncio.Event()
    attempts = 0

    async def reply(request):
        nonlocal attempts
        if not (await request.json()).get("stream"):
            return web.json_response({"ok": True})
        attempts += 1
        if attempts == 1:
            return web.Response(status=503, headers={"Retry-After": "7"})
        return web.Response(body=b'data: {"token":1}\n\ndata: [DONE]\n\n')

    async def backoff(attempt, headers=None):
        assert attempt == 0 and headers["retry-after"] == "7"
        in_backoff.set()
        await resume.wait()

    async with model_server(reply, max_retries=1) as client:
        monkeypatch.setattr(client, "_sleep_for_retry", backoff)
        stream = client.stream_chat_completion("test", [])
        first = asyncio.create_task(anext(stream))
        try:
            await asyncio.wait_for(in_backoff.wait(), 2)
            async with asyncio.timeout(2):
                assert (await client.chat_completion("test", [])).body == {"ok": True}
        finally:
            resume.set()
            try:
                assert (await first).body == {"token": 1}
            finally:
                await stream.aclose()
        assert attempts == 2


@pytest.mark.asyncio
async def test_shutdown_closes_retired_session_after_replacement_failure(monkeypatch):
    client = AiohttpModelClient(httpx.Timeout(1), proxy=None)
    retired = Mock(connector=Mock(limit=1), close=AsyncMock())
    monkeypatch.setattr(client, "_new_session", Mock(side_effect=[retired, ValueError("setup failed")]))

    async def use_session():
        async with client._session_for_request():
            pass

    await asyncio.to_thread(asyncio.run, use_session())
    with pytest.raises(ValueError, match="setup failed"):
        await use_session()
    await client.aclose()
    retired.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_shutdown_waits_for_retirement_after_request_cancellation(monkeypatch):
    client = AiohttpModelClient(httpx.Timeout(1), proxy=None)
    closing, finish = asyncio.Event(), asyncio.Event()

    async def delayed_close():
        closing.set()
        await finish.wait()

    retired = Mock(connector=Mock(limit=1), close=AsyncMock(side_effect=delayed_close))
    replacement = Mock(connector=Mock(limit=1), close=AsyncMock())
    monkeypatch.setattr(client, "_new_session", Mock(side_effect=[retired, replacement]))

    async def use_session():
        async with client._session_for_request():
            pass

    await asyncio.to_thread(asyncio.run, use_session())
    request = asyncio.create_task(use_session())
    await asyncio.wait_for(closing.wait(), 2)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    shutdown = asyncio.create_task(client.aclose())
    try:
        await asyncio.sleep(0)
        assert not shutdown.done()
    finally:
        finish.set()
        await asyncio.wait_for(shutdown, 2)
    retired.close.assert_awaited_once()
    replacement.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_lazy_client_finishes_closing_both_sessions_after_cancellation(monkeypatch):
    async def reply(request):
        return web.json_response({"ok": True})

    async with model_server(reply, lazy_client=True) as client:
        await client.chat_completion("test", [])
        await asyncio.to_thread(asyncio.run, client.chat_completion("test", []))

        closing, resume = asyncio.Event(), asyncio.Event()
        sessions = []
        original_close = aiohttp.ClientSession.close

        async def delayed_close(session):
            sessions.append(session)
            if len(sessions) == 1:
                closing.set()
                await resume.wait()
            await original_close(session)

        monkeypatch.setattr(aiohttp.ClientSession, "close", delayed_close)
        shutdown = asyncio.create_task(client.close())
        try:
            await asyncio.wait_for(closing.wait(), 2)
            shutdown.cancel()
            with pytest.raises(asyncio.CancelledError):
                await shutdown
        finally:
            resume.set()

        await asyncio.wait_for(client.close(), 2)
        assert len(sessions) == len(set(sessions)) == 2
        assert all(session.closed for session in sessions)
        assert (await client.chat_completion("test", [])).body == {"ok": True}


@pytest.mark.asyncio
async def test_stalled_upload_raises_timeout(monkeypatch):
    from aiohttp.http_writer import StreamWriter

    async def stalled_write(self, chunk, **kwargs):
        await asyncio.Event().wait()

    async def reply(request):
        await request.read()
        return web.json_response({})

    async with model_server(reply, timeout=0.05, max_retries=0) as client:
        monkeypatch.setattr(StreamWriter, "write", stalled_write)
        async with asyncio.timeout(2):
            with pytest.raises(LLMTimeoutError):
                await client.chat_completion("test", [])


@pytest.mark.asyncio
async def test_owned_client_retries_disconnect_before_response(monkeypatch):
    calls = 0

    async def reply(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            request.transport.close()
        return web.json_response({"ok": True})

    async with model_server(reply, max_retries=1) as client:
        monkeypatch.setattr(client, "_calculate_retry_delay", lambda *_: 0)
        assert (await client.chat_completion("test", [])).body == {"ok": True}
    assert calls == 2


def test_model_proxy_preserves_httpx_routing(monkeypatch):
    from nemoguardrails.llm.clients._aiohttp import model_proxy

    monkeypatch.setenv("https_proxy", "http://proxy.test:8080")
    monkeypatch.setenv("all_proxy", "socks5://proxy.test:1080")
    monkeypatch.delenv("http_proxy", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.setenv("no_proxy", ".internal.test,model.test:8443")
    assert model_proxy("https://provider.test") == "http://proxy.test:8080"
    assert model_proxy("http://provider.test") == "socks5://proxy.test:1080"
    assert model_proxy("https://model.internal.test") is None
    assert model_proxy("https://model.test:8443") is None
    assert model_proxy("https://model.test:443") == "http://proxy.test:8080"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_connect_timeout_omits_query_credentials(monkeypatch, stream):
    async def timeout(self, request, **kwargs):
        raise aiohttp.ConnectionTimeoutError(f"Connection timeout to host {request.url}")

    monkeypatch.setattr(aiohttp.TCPConnector, "connect", timeout)
    async with OpenAICompatibleClient(
        base_url="https://model.invalid", custom_query={"key": "private-value"}, max_retries=0
    ) as client:
        with pytest.raises(LLMTimeoutError) as caught:
            if stream:
                await anext(client.stream_chat_completion("test", []))
            else:
                await client.chat_completion("test", [])
    assert "private-value" not in str(caught.value)
    assert isinstance(caught.value.__cause__, aiohttp.ConnectionTimeoutError)


@pytest.mark.asyncio
async def test_repeated_bursts_reuse_connections_above_httpx_keepalive_limit(monkeypatch):
    from nemoguardrails.llm.clients.constants import DEFAULT_CONNECTION_LIMITS

    monkeypatch.setattr(DEFAULT_CONNECTION_LIMITS, "max_keepalive_connections", 2)
    peers = set()
    barrier = asyncio.Barrier(6)

    async def reply(request):
        peers.add(request.transport.get_extra_info("peername"))
        await barrier.wait()
        return web.json_response({})

    async with model_server(reply) as client:
        async with asyncio.timeout(5):
            for _ in range(3):
                await asyncio.gather(*(client.chat_completion("test", []) for _ in range(6)))
    assert len(peers) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("target", ["/a%2Fb%3A%40", "/path?", "/path?tag=%2F&tag=?"])
async def test_model_request_preserves_encoded_target(streaming, target):
    async def echo(request):
        return web.Response(text=request.raw_path)

    app = web.Application()
    app.router.add_post("/{tail:.*}", echo)
    async with TestServer(app) as server:
        client = AiohttpModelClient(httpx.Timeout(2), proxy=None)
        url = str(server.make_url("/")).rstrip("/") + target
        try:
            if streaming:
                async with client.stream("POST", url, json={}, headers={}, params=None) as response:
                    await response.aread()
            else:
                response = await client.post(url, json={}, headers={}, params=None)
            assert response.text == target
        finally:
            await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_model_upload_does_not_wait_for_interim_response(streaming):
    async def ignore_expect(request):
        assert request.headers["Expect"] == "100-continue"

    async def reply(request):
        assert (await request.json())["model"] == "test"
        if streaming:
            return web.Response(body=b'data: {"ok":true}\n\ndata: [DONE]\n\n')
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/chat/completions", reply, expect_handler=ignore_expect)
    async with TestServer(app) as server:
        async with OpenAICompatibleClient(
            base_url=str(server.make_url("/")), custom_headers={"Expect": "100-continue"}, max_retries=0
        ) as client:
            async with asyncio.timeout(2):
                if streaming:
                    assert [item.body async for item in client.stream_chat_completion("test", [])] == [{"ok": True}]
                else:
                    assert (await client.chat_completion("test", [])).body == {"ok": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("metadata", ["café", "a" * 9000, "a" * 16385], ids=["utf8", "large", "oversized"])
async def test_model_response_metadata(streaming, metadata):
    async def reply(request):
        headers = {"X-Metadata": metadata}
        if streaming:
            return web.Response(body=b"data: {}\n\ndata: [DONE]\n\n", headers=headers)
        return web.json_response({}, headers=headers)

    async with model_server(reply, max_retries=0) as client:

        async def read_headers():
            if streaming:
                (result,) = [item async for item in client.stream_chat_completion("test", [])]
            else:
                result = await client.chat_completion("test", [])
            return result.headers

        if len(metadata) > 16384:
            with pytest.raises(LLMConnectionError):
                await read_headers()
        else:
            assert (await read_headers())["x-metadata"] == metadata


@pytest.mark.asyncio
async def test_owned_and_injected_model_clients_have_the_same_wire_contract(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    requests = []

    async def reply(request):
        requests.append((request.raw_path, request.headers["X-Route"], await request.read()))
        return web.json_response({"ok": True}, headers={"X-Metadata": "café"})

    app = web.Application()
    app.router.add_post("/{path:.*}", reply)
    async with TestServer(app) as server, httpx.AsyncClient(trust_env=False) as injected:
        for transport in (injected, None):
            async with OpenAICompatibleClient(
                base_url=str(server.make_url("/v%2F1%3A")),
                http_client=transport,
                custom_headers={"X-Route": "test"},
                custom_query={"tag": ["a+b", "two words"], "flag": True},
            ) as client:
                result = await client.chat_completion("test", [])
                assert result.body == {"ok": True}
                assert result.headers["x-metadata"] == "café"
            assert not injected.is_closed
    assert len(requests) == 2
    assert requests[0] == requests[1]
