import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("pydantic_settings")

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import llm, tts  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.prompts import build_messages  # noqa: E402


def make_settings() -> Settings:
    return Settings(
        LLM_URL="http://llm/v1/chat/completions",
        LLM_MODEL="masri",
        LLM_TIMEOUT=1,
        MAX_NEW_TOKENS=16,
        REPETITION_PENALTY=1.0,
        TTS_URL="http://tts/synthesize",
        TTS_TIMEOUT=1,
        API_KEY="k",
        MAX_INPUT_CHARS=50,
        LANGFUSE_PUBLIC_KEY="",
        LANGFUSE_SECRET_KEY="",
        LANGFUSE_BASE_URL="",
    )


@pytest.fixture
def client(monkeypatch):
    async def fake_translate(client, s, text, direction):
        return llm.Translation(
            text=f"[{direction}] {text}",
            ttft_s=0.01,
            token_gaps=[0.01, 0.01],
            tokens=3,
        )

    async def fake_synth(client, s, text):
        return b"RIFFfake"

    monkeypatch.setattr(llm, "translate", fake_translate)
    monkeypatch.setattr(tts, "synthesize", fake_synth)
    app.dependency_overrides[get_settings] = make_settings
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


H = {"x-api-key": "k"}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_metrics(client):
    assert client.get("/metrics").status_code == 200


def test_auth_required(client):
    r = client.post("/translate", json={"text": "hi"})
    assert r.status_code == 401


def test_translate(client):
    r = client.post("/translate", json={"text": "hi", "direction": "en2ar"}, headers=H)
    assert r.status_code == 200
    assert r.json()["translation"] == "[en2ar] hi"


def test_bad_direction(client):
    r = client.post("/translate", json={"text": "hi", "direction": "x"}, headers=H)
    assert r.status_code == 422


def test_too_long(client):
    r = client.post("/translate", json={"text": "a" * 51}, headers=H)
    assert r.status_code == 413


def test_speak(client):
    r = client.post("/speak", json={"text": "ازيك"}, headers=H)
    assert r.status_code == 200
    assert r.content == b"RIFFfake"


def test_llm_down_gives_502(client, monkeypatch):
    async def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(llm, "translate", boom)
    r = client.post("/translate", json={"text": "hi"}, headers=H)
    assert r.status_code == 502


def test_prompt_format():
    msgs = build_messages("hello", "en2ar")
    assert msgs == [
        {
            "role": "user",
            "content": "Translate the following English text into Egyptian Arabic\nhello",
        }
    ]


def test_ui(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Masri Translate" in r.text
