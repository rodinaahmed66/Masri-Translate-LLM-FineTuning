import asyncio

import pytest

pytest.importorskip("httpx")

import httpx  # noqa: E402
from app import llm  # noqa: E402
from app.config import Settings  # noqa: E402

SSE = "\n".join(
    [
        ": keep-alive",
        'data: {"choices":[{"delta":{"role":"assistant"}}]}',
        'data: {"choices":[{"delta":{"content":"Hel"}}]}',
        "data: not-json",
        'data: {"choices":[]}',
        'data: {"choices":[{"delta":{"content":"lo"}}]}',
        'data: {"choices":[{"delta":{"content":" world"}}]}',
        "data: [DONE]",
        'data: {"choices":[{"delta":{"content":"ignored"}}]}',
    ]
)


def _run(handler):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return [
                part
                async for part in llm.stream_translate(
                    client, Settings(), "hi", "en2ar"
                )
            ]

    return asyncio.run(run())


def test_stream_translate_parses_sse():
    def handler(request):
        return httpx.Response(
            200, text=SSE, headers={"content-type": "text/event-stream"}
        )

    assert _run(handler) == ["Hel", "lo", " world"]


def test_stream_translate_raises_on_http_error():
    def handler(request):
        return httpx.Response(503, text="down")

    with pytest.raises(httpx.HTTPStatusError):
        _run(handler)
