"""The streamed call against a local stand-in of the Responses API."""

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import OpenAIResearch

ITEM = {
    "type": "message",
    "content": [{"type": "output_text", "text": "答案", "annotations": []}],
}


def _sse(event: dict) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


async def _serve(handler):
    app = web.Application()
    app.router.add_post("/v1/responses", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, OpenAIResearch("k", f"http://127.0.0.1:{port}/v1")


def _stream(events, pause=0.0, keepalive=False):
    """A handler sending ``events``, ``pause`` seconds apart."""
    calls = []

    async def handler(req):
        calls.append(await req.json())
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        for event in events:
            if keepalive:
                await resp.write(b": keep-alive\n\n")
            await asyncio.sleep(pause)
            await resp.write(_sse(event))
        await asyncio.sleep(5)
        return resp

    return handler, calls


@pytest.mark.asyncio
async def test_a_slow_stream_that_keeps_sending_completes():
    events = [
        {"type": "response.created", "response": {}},
        {"type": "response.web_search_call.searching"},
        {"type": "response.output_item.done", "item": ITEM},
        {"type": "response.completed", "response": {"output": [ITEM], "usage": {}}},
    ]
    handler, calls = _stream(events, pause=0.4)
    runner, client = await _serve(handler)
    try:
        # 1.6 s in all, never 1 s without an event: no timeout.
        data = await client.create({"model": "m"}, idle_s=1.0)
    finally:
        await client.close()
        await runner.cleanup()
    assert data["output"] == [ITEM]
    assert calls[0]["stream"] is True and calls[0]["model"] == "m"


@pytest.mark.asyncio
async def test_items_are_kept_when_the_final_event_leaves_them_out():
    events = [
        {"type": "response.output_item.done", "item": ITEM},
        {"type": "response.completed", "response": {"usage": {"input_tokens": 1}}},
    ]
    handler, _ = _stream(events)
    runner, client = await _serve(handler)
    try:
        data = await client.create({"model": "m"}, idle_s=2.0)
    finally:
        await client.close()
        await runner.cleanup()
    assert data["output"] == [ITEM] and data["usage"] == {"input_tokens": 1}


@pytest.mark.asyncio
async def test_a_stalled_stream_times_out_on_silence_and_keepalives_do_not_count():
    events = [{"type": "response.created", "response": {}}, {"type": "x"}]
    handler, calls = _stream(events, pause=2.0, keepalive=True)
    runner, client = await _serve(handler)
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="sent nothing for 1 s"):
            await client.create({"model": "m"}, idle_s=1.0)
    finally:
        await client.close()
        await runner.cleanup()
    # Two silent tries of 1 s and the 2 s pause between them.
    assert time.monotonic() - started < 6
    # The first event never came: tried twice.
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_a_failed_response_says_why():
    events = [
        {"type": "response.created", "response": {}},
        {"type": "response.failed", "response": {"error": {"message": "quota"}}},
    ]
    handler, calls = _stream(events)
    runner, client = await _serve(handler)
    try:
        with pytest.raises(RuntimeError, match="response failed: quota"):
            await client.create({"model": "m"}, idle_s=2.0)
    finally:
        await client.close()
        await runner.cleanup()
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_an_overloaded_api_is_tried_again_once():
    calls = []

    async def handler(req):
        calls.append(1)
        if len(calls) == 1:
            return web.json_response({"error": {"message": "busy"}}, status=503)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        await resp.write(
            _sse({"type": "response.completed", "response": {"output": [ITEM]}})
        )
        return resp

    runner, client = await _serve(handler)
    try:
        data = await client.create({"model": "m"}, idle_s=2.0)
    finally:
        await client.close()
        await runner.cleanup()
    assert data["output"] == [ITEM] and len(calls) == 2


OVERLOADED = "Our servers are currently overloaded. Please try again later."


def _answers(*replies):
    """A handler giving each call the next of ``replies``: a list of events
    to stream, or an HTTP status for an overloaded error."""
    calls = []

    async def handler(req):
        reply = replies[min(len(calls), len(replies) - 1)]
        calls.append(1)
        if isinstance(reply, int):
            return web.json_response(
                {"error": {"message": OVERLOADED, "type": "server_error"}}, status=reply
            )
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        for event in reply:
            await resp.write(_sse(event))
        return resp

    return handler, calls


FAILED_OVERLOADED = [
    {"type": "response.created", "response": {}},
    {"type": "response.in_progress", "response": {}},
    {
        "type": "response.failed",
        "response": {"error": {"code": "server_is_overloaded", "message": OVERLOADED}},
    },
]
ERROR_OVERLOADED = [
    {"type": "response.created", "response": {}},
    {"type": "error", "code": "server_is_overloaded", "message": OVERLOADED},
]
COMPLETED = [{"type": "response.completed", "response": {"output": [ITEM]}}]


@pytest.mark.asyncio
async def test_an_overloaded_api_is_tried_again_even_mid_stream(monkeypatch):
    monkeypatch.setattr("research.OVERLOAD_DELAYS_S", (0.01, 0.01, 0.01, 0.01))
    handler, calls = _answers(503, FAILED_OVERLOADED, ERROR_OVERLOADED, COMPLETED)
    runner, client = await _serve(handler)
    try:
        data = await client.create({"model": "m"}, idle_s=2.0)
    finally:
        await client.close()
        await runner.cleanup()
    assert data["output"] == [ITEM] and len(calls) == 4


@pytest.mark.asyncio
async def test_an_api_that_stays_overloaded_is_given_up_on(monkeypatch):
    monkeypatch.setattr("research.OVERLOAD_DELAYS_S", (0.01, 0.01))
    handler, calls = _answers(FAILED_OVERLOADED)
    runner, client = await _serve(handler)
    try:
        with pytest.raises(RuntimeError, match="overloaded.*tried 3 times"):
            await client.create({"model": "m"}, idle_s=2.0)
    finally:
        await client.close()
        await runner.cleanup()
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_no_pause_runs_past_the_deadline(monkeypatch):
    monkeypatch.setattr("research.OVERLOAD_DELAYS_S", (5.0,))
    handler, calls = _answers(FAILED_OVERLOADED, COMPLETED)
    runner, client = await _serve(handler)
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="overloaded"):
            await client.create({"model": "m"}, idle_s=2.0, deadline_s=1.0)
    finally:
        await client.close()
        await runner.cleanup()
    assert len(calls) == 1 and time.monotonic() - started < 1.5


@pytest.mark.asyncio
async def test_astrbots_proxy_setting_is_followed(monkeypatch):
    """AstrBot puts its proxy in http(s)_proxy / no_proxy; requests follow it."""
    events = [{"type": "response.completed", "response": {"output": [ITEM]}}]
    handler, calls = _stream(events)
    runner, client = await _serve(handler)
    try:
        # A proxy nobody listens on: going through it fails.
        for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            monkeypatch.setenv(name, "http://127.0.0.1:9")
        monkeypatch.setenv("no_proxy", "")
        monkeypatch.setenv("NO_PROXY", "")
        with pytest.raises(RuntimeError, match="network error"):
            await client.create({"model": "m"}, idle_s=2.0)
        assert calls == []
        await client.close()
        # no_proxy for the host: straight there.
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        data = await client.create({"model": "m"}, idle_s=2.0)
        assert data["output"] == [ITEM]
    finally:
        await client.close()
        await runner.cleanup()
