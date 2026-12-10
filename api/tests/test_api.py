import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import clients, tts_engine
from app.config import Settings, get_settings
from app.main import app


def make_settings() -> Settings:
    return Settings(
        LLM_URL="http://llm/v1/chat/completions",
        LLM_MODEL="masri",
        LLM_TIMEOUT=1,
        MAX_NEW_TOKENS=16,
        REPETITION_PENALTY=1.0,
        TTS_BACKEND="stub",
        TTS_REF_AUDIO="/app/reference_egyptian.wav",
        TTS_CACHE_DIR="/tmp/tts_cache",
        TTS_MAX_TEXT_LENGTH=1000,
        MAX_INPUT_CHARS=50,
        LANGFUSE_PUBLIC_KEY="",
        LANGFUSE_SECRET_KEY="",
        LANGFUSE_BASE_URL="https://cloud.langfuse.com",
    )


@pytest.fixture
def client(monkeypatch):
    async def fake_translate(client, settings, text, direction):
        return clients.Translation(
            text=f"[{direction}] {text}",
            ttft_s=0.01,
            token_gaps=[0.01, 0.01],
            tokens=3,
        )

    async def fake_speak(settings, text):
        return b"RIFFfake", "audio/wav"

    async def fake_load_model(settings):
        return None

    settings = make_settings()
    monkeypatch.setattr(clients, "translate", fake_translate)
    monkeypatch.setattr(tts_engine, "synthesize", fake_speak)
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    monkeypatch.setattr("app.main.load_model", fake_load_model)
    monkeypatch.setattr("app.routers.translate.translate_text", fake_translate)
    monkeypatch.setattr("app.routers.speak.synthesize", fake_speak)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_metrics(client):
    assert client.get("/metrics").status_code == 200


def test_translate(client):
    response = client.post("/translate", json={"text": "hi", "direction": "en2ar"})
    assert response.status_code == 200
    body = response.json()
    assert body["translation"] == "[en2ar] hi"
    assert body["output_tokens"] == 3
    assert body["tokens_per_second"] > 0


def test_bad_direction(client):
    response = client.post("/translate", json={"text": "hi", "direction": "x"})
    assert response.status_code == 422


def test_too_long(client):
    response = client.post("/translate", json={"text": "a" * 51})
    assert response.status_code == 413


def test_speak_uses_tts_limit_not_input_limit(client):
    # MAX_INPUT_CHARS is 50 in the test settings; speech has its own limit.
    response = client.post("/speak", json={"text": "a" * 60})
    assert response.status_code == 200


def test_speak_rejects_over_tts_limit(client):
    settings = client.app.dependency_overrides[get_settings]()
    original = settings.TTS_MAX_TEXT_LENGTH
    settings.TTS_MAX_TEXT_LENGTH = 5
    try:
        response = client.post("/speak", json={"text": "a" * 6})
    finally:
        settings.TTS_MAX_TEXT_LENGTH = original
    assert response.status_code == 413


def test_speak(client):
    response = client.post("/speak", json={"text": "ازيك"})
    assert response.status_code == 200
    assert response.content == b"RIFFfake"
    assert response.headers["content-type"] == "audio/wav"


def test_speak_returns_backend_media_type(client, monkeypatch):
    async def fake_speak(settings, text):
        return b"ID3fake", "audio/mpeg"

    monkeypatch.setattr("app.routers.speak.synthesize", fake_speak)
    response = client.post("/speak", json={"text": "ازيك"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"


def test_media_type_matches_backend():
    assert tts_engine.media_type(make_settings()) == "audio/wav"
    edge = make_settings().model_copy(update={"TTS_BACKEND": "edge"})
    assert tts_engine.media_type(edge) == "audio/mpeg"


def test_edge_cache_uses_mp3(tmp_path):
    edge = make_settings().model_copy(
        update={"TTS_BACKEND": "edge", "TTS_CACHE_DIR": str(tmp_path)}
    )
    assert tts_engine._cache_path(edge, "ازيك").suffix == ".mp3"


def test_llm_down_gives_502(client, monkeypatch):
    async def boom(*args, **kwargs):
        raise httpx.ConnectError("down")

    monkeypatch.setattr("app.routers.translate.translate_text", boom)
    response = client.post("/translate", json={"text": "hi"})
    assert response.status_code == 502


def test_prompt_format():
    messages = clients.build_messages("hello", "en2ar")
    assert messages == [
        {
            "role": "user",
            "content": "Translate the following English text into Egyptian Arabic\nhello",
        }
    ]


def test_prompt_format_normalizes_whitespace():
    messages = clients.build_messages("  hello   world\n", "en2ar")
    assert messages == [
        {
            "role": "user",
            "content": "Translate the following English text into Egyptian Arabic\nhello world",
        }
    ]


def test_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Masri Translate" in response.text


def test_translate_payload_matches_settings():
    settings = make_settings().model_copy(update={"MAX_NEW_TOKENS": 1024})
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        body = 'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=body)

    async def run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await clients.translate(client, settings, "  hi  ", "en2ar")

    result = asyncio.run(run())

    assert seen["max_tokens"] == 1024
    assert seen["temperature"] == 0
    assert seen["messages"] == [
        {
            "role": "user",
            "content": "Translate the following English text into Egyptian Arabic\nhi",
        }
    ]
    assert result.text == "hello"
