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
import gzip
from functools import partial

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from nemoguardrails.http import HTTPConnectionError, HTTPTimeoutError, _aiohttp, create_http_client


@pytest.mark.asyncio
@pytest.mark.parametrize("injected", [False, True])
async def test_default_transport_preserves_request_and_response_on_the_wire(monkeypatch, injected):
    monkeypatch.setenv("NO_PROXY", "*")
    seen = []

    async def handle(request):
        seen.append((request.raw_path, await request.read(), request.headers.get("Cookie")))
        response = web.Response(body=gzip.compress(b"accepted"), headers={"Content-Encoding": "gzip"})
        response.set_cookie("check", "ok")
        return response

    app = web.Application()
    app.router.add_post("/{tail:.*}", handle)
    async with TestServer(app) as server, httpx.AsyncClient(trust_env=False) as reference:
        client = create_http_client(httpx_client=reference if injected else None)
        try:
            for _ in range(2):
                response = await client.request(
                    "POST", str(server.make_url("/check%2Fname")), params={"mode": ["one", "two"]}, json={"ok": True}
                )
                assert response.content == b"accepted"
                assert response.extensions["http_version"] == "HTTP/1.1"
        finally:
            await client.close()
        assert not reference.is_closed
    target = "/check%2Fname?mode=one&mode=two"
    body = httpx.Request("POST", "https://example.test", json={"ok": True}).content
    assert seen == [(target, body, None), (target, body, "check=ok")]


@pytest.mark.asyncio
async def test_timeout_releases_pool_slot(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setattr(_aiohttp, "BoundedTCPConnector", partial(_aiohttp.BoundedTCPConnector, limit=1))
    slow_request_arrived = asyncio.Event()
    release = asyncio.Event()

    async def handle(request):
        if request.path == "/slow":
            slow_request_arrived.set()
            await release.wait()
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/{path}", handle)
    async with TestServer(app) as server:
        client = create_http_client()
        try:
            with pytest.raises(HTTPTimeoutError):
                await client.request("GET", str(server.make_url("/slow")), timeout=0.5)
            assert slow_request_arrived.is_set()
            assert (await client.request("GET", str(server.make_url("/check")), timeout=2)).text == "ok"
        finally:
            release.set()
            await client.close()


@pytest.mark.asyncio
async def test_pool_reuses_connections_across_concurrent_checks(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    width = 32
    peers = set()
    arrivals = 0
    release = asyncio.Event()

    async def handle(request):
        nonlocal arrivals
        peers.add(request.transport)
        arrivals += 1
        if arrivals == width:
            release.set()
        await release.wait()
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_get("/", handle)
    async with TestServer(app) as server:
        client = create_http_client(timeout=5)
        try:
            for _ in range(2):
                arrivals = 0
                release.clear()
                responses = await asyncio.gather(
                    *(client.request("GET", str(server.make_url("/"))) for _ in range(width))
                )
                assert all(response.text == "ok" for response in responses)
                assert len(peers) == width
        finally:
            release.set()
            await client.close()


@pytest.mark.asyncio
async def test_redirect_uses_environment_proxy_and_bypasses_local_origin(monkeypatch):
    async def direct(request):
        assert request.headers["Authorization"] == "Bearer example"
        raise web.HTTPFound("http://policy.invalid/check")

    async def proxied(request):
        assert request.raw_path == "http://policy.invalid/check"
        assert "Authorization" not in request.headers
        return web.Response(text="proxied")

    origin = web.Application()
    origin.router.add_get("/", direct)
    proxy = web.Application()
    proxy.router.add_get("/check", proxied)
    async with TestServer(origin) as local, TestServer(proxy) as via:
        monkeypatch.setenv("http_proxy", str(via.make_url("/")))
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        client = create_http_client(follow_redirects=True)
        try:
            response = await client.request(
                "GET", str(local.make_url("/")), headers={"Authorization": "Bearer example"}
            )
            assert response.text == "proxied"
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_transport_does_not_retry_a_disconnected_request(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    connections = []

    async def handle(request):
        connections.append(request.transport)
        if len(connections) > 1:
            request.transport.close()
        return web.Response()

    app = web.Application()
    app.router.add_get("/", handle)
    async with TestServer(app) as server:
        client = create_http_client()
        try:
            url = str(server.make_url("/"))
            assert (await client.request("GET", url)).status_code == 200
            with pytest.raises(HTTPConnectionError):
                await client.request("GET", url)
            assert len(connections) == 2
            assert connections[0] is connections[1]
        finally:
            await client.close()


def test_custom_ca_and_client_certificate_configure_ssl_context(monkeypatch):
    from unittest.mock import MagicMock

    from nemoguardrails.http import HTTPTLSConfig

    context = MagicMock()
    monkeypatch.setenv("NO_PROXY", "*")
    create_context = MagicMock(return_value=context)
    monkeypatch.setattr("nemoguardrails.http._aiohttp.httpx.create_ssl_context", create_context)
    create_http_client(tls=HTTPTLSConfig(ca_bundle="ca.pem", client_certificate="client.pem", client_key="key.pem"))
    create_context.assert_called_once_with(verify="ca.pem")
    context.load_cert_chain.assert_called_once_with("client.pem", "key.pem")


@pytest.mark.asyncio
async def test_buffered_body_with_explicit_framing(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    bodies = []

    async def handle(request):
        bodies.append(await request.read())
        return web.Response()

    app = web.Application()
    app.router.add_post("/", handle)
    async with TestServer(app) as server:
        client = create_http_client()
        url = str(server.make_url("/"))
        try:
            for headers in ({"Content-Length": "003"}, {"Transfer-Encoding": "chunked"}):
                assert (await client.request("POST", url, headers=headers, content=b"abc")).is_success
            with pytest.raises(HTTPConnectionError):
                await client.request("POST", url, headers={"Content-Length": "2"}, content=b"abc")
            assert bodies == [b"abc", b"abc"]
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_pool_enforces_total_limit_across_warm_origins(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    full = asyncio.Event()
    release = asyncio.Event()
    active = 0
    second_calls = 0

    async def hold(request):
        nonlocal active
        active += 1
        if active == 100:
            full.set()
        await release.wait()
        return web.Response()

    async def short(request):
        nonlocal second_calls
        second_calls += 1
        return web.Response()

    a, b = web.Application(), web.Application()
    a.router.add_get("/", hold)
    b.router.add_get("/", short)
    async with TestServer(a) as first, TestServer(b) as second:
        client = create_http_client(timeout=10)
        try:
            await client.request("GET", str(second.make_url("/")))
            held = asyncio.gather(*(client.request("GET", str(first.make_url("/"))) for _ in range(100)))
            try:
                await asyncio.wait_for(full.wait(), timeout=5)
                with pytest.raises(HTTPTimeoutError):
                    await client.request("GET", str(second.make_url("/")), timeout=0.05)
                assert second_calls == 1
            finally:
                release.set()
                await held
            assert (await client.request("GET", str(second.make_url("/")))).is_success
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_buffered_upload_does_not_wait_for_continue(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")

    async def ignore_expect(request):
        assert request.headers["Expect"] == "100-continue"

    async def echo(request):
        return web.Response(body=await request.read())

    app = web.Application()
    app.router.add_post("/", echo, expect_handler=ignore_expect)
    async with TestServer(app) as server:
        client = create_http_client(timeout=2)
        try:
            response = await client.request(
                "POST", str(server.make_url("/")), content=b"abc", headers={"Expect": "100-continue"}
            )
            assert response.content == b"abc"
        finally:
            await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["/check%2Fname?", "/check?value=?", "/check"])
async def test_direct_request_preserves_query_delimiter(monkeypatch, target):
    monkeypatch.setenv("NO_PROXY", "*")

    async def echo(request):
        return web.Response(text=request.raw_path)

    app = web.Application()
    app.router.add_get("/{tail:.*}", echo)
    async with TestServer(app) as server:
        client = create_http_client()
        try:
            response = await client.request("GET", str(server.make_url("/")).rstrip("/") + target)
            assert response.text == target
        finally:
            await client.close()


@pytest.mark.asyncio
async def test_direct_response_accepts_large_but_bounded_metadata(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")

    async def reply(request):
        return web.Response(headers={"X-Metadata": "a" * int(request.match_info["size"])})

    app = web.Application()
    app.router.add_get("/{size}", reply)
    async with TestServer(app) as server:
        client = create_http_client()
        try:
            response = await client.request("GET", str(server.make_url("/9000")))
            assert response.headers["x-metadata"] == "a" * 9000
            with pytest.raises(HTTPConnectionError):
                await client.request("GET", str(server.make_url("/16385")))
        finally:
            await client.close()
