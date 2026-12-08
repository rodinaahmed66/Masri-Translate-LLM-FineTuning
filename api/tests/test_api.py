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
        API_KEY="k",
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
        return b"RIFFfake"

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


H = {"x-api-key": "k"}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_metrics(client):
    assert client.get("/metrics").status_code == 200


def test_auth_required(client):
    response = client.post("/translate", json={"text": "hi"})
    assert response.status_code == 401


def test_empty_api_key_rejects_requests(monkeypatch):
    async def fake_load_model(settings):
        return None

    settings = make_settings().model_copy(update={"API_KEY": ""})
    monkeypatch.setattr("app.main.get_settings", lambda: settings)
    monkeypatch.setattr("app.main.load_model", fake_load_model)
    app.dependency_overrides[get_settings] = lambda: settings
    with TestClient(app) as test_client:
        response = test_client.post(
            "/translate", json={"text": "hi"}, headers={"x-api-key": ""}
        )
    app.dependency_overrides.clear()
    assert response.status_code == 401


def test_translate(client):
    response = client.post(
        "/translate", json={"text": "hi", "direction": "en2ar"}, headers=H
    )
    assert response.status_code == 200
    assert response.json()["translation"] == "[en2ar] hi"


def test_bad_direction(client):
    response = client.post(
        "/translate", json={"text": "hi", "direction": "x"}, headers=H
    )
    assert response.status_code == 422


def test_too_long(client):
    response = client.post("/translate", json={"text": "a" * 51}, headers=H)
    assert response.status_code == 413


def test_speak(client):
    response = client.post("/speak", json={"text": "ازيك"}, headers=H)
    assert response.status_code == 200
    assert response.content == b"RIFFfake"


def test_llm_down_gives_502(client, monkeypatch):
    async def boom(*args, **kwargs):
        raise httpx.ConnectError("down")

    monkeypatch.setattr("app.routers.translate.translate_text", boom)
    response = client.post("/translate", json={"text": "hi"}, headers=H)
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
