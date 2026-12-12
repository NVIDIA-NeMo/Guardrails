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

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from nemoguardrails.server.experimental._runtime import ServerRuntime


@pytest.mark.asyncio
async def test_gateway_relays_raw_stream_before_upstream_finishes():
    release = asyncio.Event()

    async def produce(request):
        response = web.StreamResponse(headers=[("Content-Type", "text/event-stream"), ("X-Item", "a"), ("X-Item", "b")])
        await response.prepare(request)
        await response.write(b"data: first\n\n")
        await release.wait()
        await response.write(b"data: last\n\n")
        return response

    app = web.Application()
    app.router.add_post("/", produce)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        try:
            async with runtime.http_client.stream("POST", str(upstream.make_url("/")), content=b"hello") as response:
                assert response.headers.get_list("x-item") == ["a", "b"]
                chunks = response.aiter_raw()
                assert await asyncio.wait_for(anext(chunks), 1) == b"data: first\n\n"
                release.set()
                assert b"".join([chunk async for chunk in chunks]) == b"data: last\n\n"
        finally:
            release.set()
            await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [None, 6])
async def test_gateway_forwards_upload_chunks_as_they_arrive(length):
    received = asyncio.Event()
    observed = {}

    async def read(request):
        observed.update(path=request.raw_path, length=request.content_length)
        first = await request.content.readexactly(3)
        received.set()
        return web.Response(body=first + await request.read())

    async def chunks():
        yield b"one"
        await asyncio.wait_for(received.wait(), 2)
        yield b"two"

    app = web.Application()
    app.router.add_post("/{tail:.*}", read)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        try:
            url = str(upstream.make_url("/")) + "v%2F1?a=a%2Bb&a=2"
            headers = {"Content-Type": "application/octet-stream"}
            if length is not None:
                headers["Content-Length"] = str(length)
            response = await runtime.http_client.post(url, headers=headers, content=chunks())
            assert response.content == b"onetwo"
            assert observed == dict(path="/v%2F1?a=a%2Bb&a=2", length=length)
        finally:
            await runtime.close()


@pytest.mark.asyncio
async def test_gateway_preserves_opaque_header_bytes_on_buffered_request():
    async def echo(request):
        return web.Response(body=dict(request.raw_headers)[b"X-Value"] + await request.read())

    app = web.Application()
    app.router.add_post("/", echo)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        try:
            response = await runtime.http_client.post(
                str(upstream.make_url("/")), headers=[(b"X-Value", b"\xff")], content=b"body"
            )
            assert response.content == b"\xffbody"
        finally:
            await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("held_header, probe_header", [(b"ascii", b"\xff"), (b"\xff", b"ascii")])
async def test_gateway_holds_slot_until_downstream_closes(monkeypatch, held_header, probe_header):
    from nemoguardrails.server.experimental import _aiohttp_transport

    monkeypatch.setattr(_aiohttp_transport, "_CONNECTIONS", 1)
    seen = []

    async def reply(request):
        seen.append(dict(request.raw_headers)[b"X-Value"])
        return web.Response(body=b"ok")

    app = web.Application()
    app.router.add_get("/", reply)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        client = runtime.http_client
        url = str(upstream.make_url("/"))
        try:
            async with client.stream("GET", url, headers=[(b"X-Value", held_header)]):
                with pytest.raises(httpx.PoolTimeout):
                    await client.get(url, headers=[(b"X-Value", probe_header)], timeout=httpx.Timeout(1, pool=0.03))
                assert seen == [held_header]
            assert (await client.get(url, headers=[(b"X-Value", probe_header)])).content == b"ok"
            assert seen == [held_header, probe_header]
        finally:
            await runtime.close()


@pytest.mark.asyncio
async def test_gateway_read_deadline_waits_for_downstream_demand():
    release = asyncio.Event()

    async def produce(request):
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"first")
        await release.wait()
        await response.write(b"last")
        return response

    app = web.Application()
    app.router.add_get("/", produce)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        try:
            async with runtime.http_client.stream(
                "GET", str(upstream.make_url("/")), timeout=httpx.Timeout(2, read=0.1)
            ) as response:
                body = response.aiter_raw()
                assert await anext(body) == b"first"
                await asyncio.sleep(0.25)
                release.set()
                assert await anext(body) == b"last"
        finally:
            release.set()
            await runtime.close()


@pytest.mark.asyncio
async def test_gateway_checks_streamed_output_through_default_transport():
    from pathlib import Path

    from nemoguardrails.server.experimental import application
    from nemoguardrails.server.experimental.providers.openai.integration import create_openai_chat_integration

    async def provider(request):
        assert (await request.json())["stream"] is True
        return web.Response(
            content_type="text/event-stream",
            body=(
                b'data: {"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"person@example.com"}}]}\n\n'
                b"data: [DONE]\n\n"
            ),
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", provider)
    async with TestServer(app) as upstream:
        integration = create_openai_chat_integration(base_url=str(upstream.make_url("/v1")), mount_path="/provider")
        config = Path(application.__file__).parent / "examples/basic/rails"
        gateway = application.create_proxy_application(
            providers=(integration,), rails_configs=(application.ConfigEntry("regex", config),)
        )
        async with gateway.router.lifespan_context(gateway):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway), base_url="http://gateway"
            ) as client:
                response = await client.post(
                    "/provider/v1/chat/completions",
                    json={"model": "test", "messages": [{"role": "user", "content": "hello"}], "stream": True},
                )
                assert response.status_code == 200
                assert b"content_blocked" in response.content
                assert b"person@example.com" not in response.content


@pytest.mark.asyncio
async def test_gateway_verifies_upstream_tls(monkeypatch, tmp_path):
    import ipaddress
    import ssl
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "loopback")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_file, key_file = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert_file, key_file)

    async def reply(request):
        return web.Response(body=b"ok")

    app = web.Application()
    app.router.add_get("/", reply)
    upstream = TestServer(app, scheme="https", host="127.0.0.1")
    await upstream.start_server(ssl=server_context)
    try:
        url = str(upstream.make_url("/"))
        runtime = ServerRuntime.create((), None)
        try:
            with pytest.raises(httpx.TransportError):
                await runtime.http_client.get(url)
        finally:
            await runtime.close()
        create_context = httpx.create_ssl_context

        def local_trust(**kwargs):
            context = create_context(**kwargs)
            context.load_verify_locations(cafile=str(cert_file))
            return context

        monkeypatch.setattr(httpx, "create_ssl_context", local_trust)
        runtime = ServerRuntime.create((), None)
        try:
            assert (await runtime.http_client.get(url)).content == b"ok"
        finally:
            await runtime.close()
    finally:
        await upstream.close()


@pytest.mark.asyncio
async def test_shutdown_closes_live_upstream_stream():
    closed = asyncio.Event()

    async def hold(request):
        response = web.StreamResponse()
        await response.prepare(request)
        try:
            while True:
                await response.write(b"keepalive\n")
                await asyncio.sleep(0.01)
        except (ConnectionError, asyncio.CancelledError):
            closed.set()
        return response

    app = web.Application()
    app.router.add_get("/", hold)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        try:
            async with runtime.http_client.stream("GET", str(upstream.make_url("/"))) as response:
                assert await anext(response.aiter_raw())
                await runtime.close()
                await asyncio.wait_for(closed.wait(), 2)
        finally:
            await runtime.close()
