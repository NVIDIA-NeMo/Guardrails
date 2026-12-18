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

import aiohttp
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


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "error"])
async def test_next_lifespan_finishes_interrupted_session_close(monkeypatch, failure):
    from nemoguardrails.server.experimental import _runtime, application
    from nemoguardrails.server.experimental.providers.openai.integration import create_openai_chat_integration

    gateway = application.create_proxy_application(providers=(create_openai_chat_integration(),))
    attempts = []
    close = aiohttp.ClientSession.close

    async def interrupt_first_close(session):
        attempts.append(session)
        if len(attempts) == 1:
            if failure == "timeout":
                await asyncio.Event().wait()
            raise RuntimeError("session close failed")
        await close(session)

    async def reply(request):
        return web.Response(text="ok")

    monkeypatch.setattr(_runtime, "_HTTP_SHUTDOWN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(aiohttp.ClientSession, "close", interrupt_first_close)
    upstream = web.Application()
    upstream.router.add_get("/", reply)
    async with TestServer(upstream) as server:
        try:
            async with gateway.router.lifespan_context(gateway):
                first = _runtime.get_runtime(gateway)
                assert (await first.http_client.get(str(server.make_url("/")))).text == "ok"
            (session,) = attempts
            assert not session.closed
            assert first.has_pending_cleanup
            async with gateway.router.lifespan_context(gateway):
                assert _runtime.get_runtime(gateway) is not first
                assert session.closed
                assert not first.has_pending_cleanup
            assert attempts == [session, session]
        finally:
            for session in attempts:
                await close(session)


@pytest.mark.asyncio
async def test_gateway_preserves_mixed_case_repeated_headers():
    async def echo(request):
        return web.json_response(request.headers.getall("X-Item"))

    app = web.Application()
    app.router.add_post("/", echo)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        try:
            response = await runtime.http_client.post(
                str(upstream.make_url("/")),
                headers=[("X-Item", "one"), ("x-item", "two"), ("X-ITEM", "three")],
                content=b"body",
            )
            assert response.json() == ["one", "two", "three"]
        finally:
            await runtime.close()


@pytest.mark.asyncio
async def test_gateway_accepts_large_but_bounded_provider_metadata():
    async def reply(request):
        return web.Response(headers={"X-Metadata": "a" * int(request.match_info["size"])})

    app = web.Application()
    app.router.add_get("/{size}", reply)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        try:
            response = await runtime.http_client.get(str(upstream.make_url("/9000")))
            assert response.headers["x-metadata"] == "a" * 9000
            with pytest.raises(httpx.NetworkError):
                await runtime.http_client.get(str(upstream.make_url("/16385")))
        finally:
            await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("failure", ["error", "timeout"])
async def test_failed_stream_close_recovers_capacity(monkeypatch, raw, failure):
    from nemoguardrails.server.experimental import _aiohttp_transport, _stream_cleanup
    from nemoguardrails.server.experimental._httpx_response import _HttpxResponseBody

    monkeypatch.setattr(_aiohttp_transport, "_CONNECTIONS", 1)
    monkeypatch.setattr(_stream_cleanup, "_STREAM_CLOSE_TIMEOUT_SECONDS", 0.05)
    attempted = asyncio.Event()

    async def interrupt_close(*args):
        attempted.set()
        if failure == "timeout":
            await asyncio.Event().wait()
        raise OSError("close failed")

    async def reply(request):
        return web.Response(body=b"ok")

    app = web.Application()
    app.router.add_get("/", reply)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        client = runtime.http_client
        url = str(upstream.make_url("/"))
        try:
            headers = [(b"X-Value", b"\xff")] if raw else []
            with monkeypatch.context() as patch:
                if raw:
                    send = httpx.AsyncHTTPTransport.handle_async_request

                    async def interrupt_raw(transport, request):
                        response = await send(transport, request)
                        patch.setattr(response.stream, "aclose", interrupt_close)
                        return response

                    patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", interrupt_raw)
                else:
                    patch.setattr(aiohttp.ClientResponse, "wait_for_close", interrupt_close)
                response = await client.send(client.build_request("GET", url, headers=headers), stream=True)
                body = _HttpxResponseBody(response)
                await body.aclose()
                await body.aclose()
                assert attempted.is_set()
            assert (await client.get(url, timeout=httpx.Timeout(2, pool=0.1))).content == b"ok"
        finally:
            await runtime.close()


@pytest.mark.asyncio
async def test_aborting_failed_raw_close_preserves_another_live_response(monkeypatch):
    from nemoguardrails.server.experimental._httpx_response import _HttpxResponseBody

    finish = asyncio.Event()

    async def reply(request):
        if request.path == "/broken":
            return web.Response(body=b"ok")
        response = web.StreamResponse()
        await response.prepare(request)
        await response.write(b"first")
        await finish.wait()
        await response.write_eof(b"last")
        return response

    async def fail_close():
        raise OSError("close failed")

    send = httpx.AsyncHTTPTransport.handle_async_request

    async def interrupt_raw(transport, request):
        response = await send(transport, request)
        if request.url.path == "/broken":
            monkeypatch.setattr(response.stream, "aclose", fail_close)
        return response

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", interrupt_raw)
    app = web.Application()
    app.router.add_get("/{name}", reply)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        client = runtime.http_client
        headers = [(b"X-Value", bytes([255]))]
        try:
            async with client.stream("GET", str(upstream.make_url("/live")), headers=headers) as live:
                chunks = live.aiter_raw()
                assert await anext(chunks) == b"first"
                request = client.build_request("GET", str(upstream.make_url("/broken")), headers=headers)
                broken = await client.send(request, stream=True)
                await _HttpxResponseBody(broken).aclose()
                finish.set()
                assert b"".join([chunk async for chunk in chunks]) == b"last"
        finally:
            finish.set()
            await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("injected", [False, True])
@pytest.mark.parametrize("target", ["/a%2Fb%3A?tag=%2F&tag=two", "/path?"])
async def test_gateway_wire_contract_with_default_and_injected_transport(injected, target):
    async def echo(request):
        return web.json_response([request.raw_path, request.headers.getall("X-Item"), await request.text()])

    app = web.Application()
    app.router.add_post("/{tail:.*}", echo)
    async with TestServer(app) as upstream:
        transport = httpx.AsyncHTTPTransport(trust_env=False) if injected else None
        runtime = ServerRuntime.create((), None, http_transport=transport)
        try:
            response = await runtime.http_client.post(
                str(upstream.make_url("/")).rstrip("/") + target,
                headers=[("X-Item", "one"), ("x-item", "two")],
                content=b"body",
            )
            assert response.json() == [target, ["one", "two"], "body"]
        finally:
            await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback_first", [True, False])
async def test_gateway_evicts_idle_socket_when_other_transport_needs_capacity(monkeypatch, fallback_first):
    from nemoguardrails.server.experimental import _aiohttp_transport

    monkeypatch.setattr(_aiohttp_transport, "_CONNECTIONS", 2)
    peers = []

    async def reply(request):
        peers.append(request.transport.get_extra_info("peername"))
        return web.Response(body=b"ok")

    warm, other = web.Application(), web.Application()
    warm.router.add_get("/", reply)
    other.router.add_get("/", reply)
    async with TestServer(warm) as first, TestServer(other) as second:
        runtime = ServerRuntime.create((), None)
        client = runtime.http_client
        direct = str(first.make_url("/"))
        url = str(second.make_url("/"))
        raw = [(b"X-Value", bytes([255]))]
        try:
            await client.get(direct)
            async with client.stream("GET", url, headers=raw if fallback_first else []):
                await client.get(url, headers=[] if fallback_first else raw)
            await client.get(direct)
            assert len(peers) == 4
            assert peers[0] != peers[-1]
            await client.get(direct)
            assert peers[-1] == peers[-2]
        finally:
            await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_gateway_recovers_abandoned_fallback_after_abort_failure(monkeypatch, shutdown):
    from nemoguardrails.server.experimental import _aiohttp_transport
    from nemoguardrails.server.experimental._httpx_response import _HttpxResponseBody

    monkeypatch.setattr(_aiohttp_transport, "_CONNECTIONS", 1)
    send = httpx.AsyncHTTPTransport.handle_async_request
    close_transport = httpx.AsyncHTTPTransport.aclose
    recovered = asyncio.Event()

    async def fail_abort_until_recovery(transport):
        if not recovered.is_set():
            raise OSError("abort failed")
        await close_transport(transport)

    async def fail_close(*args):
        raise OSError("close failed")

    async def interrupt_stream(transport, request):
        response = await send(transport, request)
        monkeypatch.setattr(response.stream, "aclose", fail_close)
        return response

    async def reply(request):
        return web.Response(body=b"ok")

    app = web.Application()
    app.router.add_get("/", reply)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        client = runtime.http_client
        url = str(upstream.make_url("/"))
        try:
            with monkeypatch.context() as patch:
                patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", interrupt_stream)
                patch.setattr(httpx.AsyncHTTPTransport, "aclose", fail_abort_until_recovery)
                request = client.build_request("GET", url, headers=[(b"X-Value", b"\xff")])
                response = await client.send(request, stream=True)
                await _HttpxResponseBody(response).aclose()
                del response
                with pytest.raises(httpx.PoolTimeout):
                    await client.get(url, timeout=httpx.Timeout(2, pool=0.05))
            if shutdown:
                assert runtime._owned_transport is not None
                (retry,) = runtime._owned_transport._cleanup
                await runtime.close()
                assert retry.done()
                return
            recovered.set()
            assert (await client.get(url, timeout=2)).content == b"ok"
        finally:
            await runtime.close()


@pytest.mark.asyncio
async def test_gateway_does_not_replay_get_after_pooled_connection_drops():
    connections = []

    async def reply(request):
        connections.append(request.transport)
        if len(connections) > 1:
            request.transport.close()
        return web.Response(body=b"ok")

    app = web.Application()
    app.router.add_get("/", reply)
    async with TestServer(app) as upstream:
        runtime = ServerRuntime.create((), None)
        url = str(upstream.make_url("/"))
        try:
            assert (await runtime.http_client.get(url)).content == b"ok"
            with pytest.raises(httpx.NetworkError):
                await runtime.http_client.get(url)
            assert len(connections) == 2
            assert connections[0] is connections[1]
        finally:
            await runtime.close()
