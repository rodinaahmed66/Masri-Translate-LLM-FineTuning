import json

import httpx
import pytest

from serving.backends.base import BackendNotReadyError, collect_stream
from serving.backends.vllm import VLLMBackend
from serving.config import ServeSettings
from serving.prompts import build_messages


def make_settings(**overrides) -> ServeSettings:
    values = {
        "SERVE_BACKEND": "vllm",
        "MODEL_ID": "test/model",
        "VLLM_BASE_URL": "http://vllm.test",
        "VLLM_MODEL": "masri-translate",
        "VLLM_HEALTH_CACHE_S": 0,
        "VLLM_STARTUP_TIMEOUT_S": 0,
        "_env_file": None,
    }
    values.update(overrides)
    return ServeSettings(**values)


def sse_body() -> bytes:
    events = [
        {"choices": [{"delta": {"content": "انا"}}]},
        {"choices": [{"delta": {"content": " رايح"}}]},
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 2,
                "total_tokens": 14,
            },
        },
    ]
    lines = [f"data: {json.dumps(event, ensure_ascii=False)}" for event in events]
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode("utf-8")


def test_vllm_streams_and_reports_usage():
    seen_payload = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        seen_payload.update(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body(),
        )

    settings = make_settings()
    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = VLLMBackend(settings, client=client)

    backend.load()
    assert backend.is_loaded is True

    result = collect_stream(
        backend.stream(
            build_messages("hello", "en", "ar"),
            max_new_tokens=8,
            temperature=0.0,
        )
    )

    assert result.text == "انا رايح"
    assert result.usage.prompt_tokens == 12
    assert result.usage.completion_tokens == 2
    assert result.usage.ttft_ms is not None
    assert result.usage.total_ms >= 0
    assert seen_payload["model"] == "masri-translate"
    assert seen_payload["stream"] is True
    assert seen_payload["stream_options"] == {"include_usage": True}
    assert seen_payload["messages"][0]["content"].startswith(
        "Translate the following English text"
    )
    backend.close()


def test_vllm_reports_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200)
        return httpx.Response(500, text="boom")

    settings = make_settings()
    backend = VLLMBackend(
        settings, client=httpx.Client(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(BackendNotReadyError):
        collect_stream(
            backend.stream(
                build_messages("hello", "en", "ar"),
                max_new_tokens=8,
                temperature=0.0,
            )
        )
    backend.close()


def test_vllm_startup_fails_when_health_is_down():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    settings = make_settings()
    backend = VLLMBackend(
        settings, client=httpx.Client(transport=httpx.MockTransport(handler))
    )

    with pytest.raises(BackendNotReadyError):
        backend.load()
    assert backend.is_loaded is False
    backend.close()
