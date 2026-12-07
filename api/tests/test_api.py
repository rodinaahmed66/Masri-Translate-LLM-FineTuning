import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("prometheus_fastapi_instrumentator")

import httpx  # noqa: E402
from app import llm, tts  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.main import app  # noqa: E402
from app.prompts import build_messages  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    async def fake_stream(client, s, text, direction):
        yield f"[{direction}] "
        yield text

    async def fake_synth(client, s, text):
        return b"RIFFfake"

    monkeypatch.setattr(llm, "stream_translate", fake_stream)
    monkeypatch.setattr(tts, "synthesize", fake_synth)
    app.dependency_overrides[get_settings] = lambda: Settings(
        API_KEY="k", MAX_INPUT_CHARS=50
    )
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


H = {"x-api-key": "k"}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_root_redirects(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307)
    assert r.headers["location"] == "/docs"


def test_auth_required(client):
    r = client.post("/translate", json={"text": "hi"})
    assert r.status_code == 401


def test_auth_disabled(client):
    app.dependency_overrides[get_settings] = lambda: Settings(
        API_KEY="", MAX_INPUT_CHARS=50
    )
    r = client.post("/translate", json={"text": "hi"})
    assert r.status_code == 200


def test_translate(client):
    r = client.post("/translate", json={"text": "hi", "direction": "en2ar"}, headers=H)
    assert r.status_code == 200
    body = r.json()
    assert body["translation"] == "[en2ar] hi"
    assert body["ttft_ms"] >= 0
    assert body["tokens_per_second"] >= 0


def test_bad_direction(client):
    r = client.post("/translate", json={"text": "hi", "direction": "x"}, headers=H)
    assert r.status_code == 422


def test_empty_text(client):
    r = client.post("/translate", json={"text": ""}, headers=H)
    assert r.status_code == 422


def test_too_long(client):
    r = client.post("/translate", json={"text": "a" * 51}, headers=H)
    assert r.status_code == 413


def test_speak(client):
    r = client.post("/speak", json={"text": "hi"}, headers=H)
    assert r.status_code == 200
    assert r.content == b"RIFFfake"
    assert r.headers["content-type"].startswith("audio/wav")


def test_translate_speak(client):
    r = client.post("/translate-speak", json={"text": "hi"}, headers=H)
    assert r.status_code == 200
    assert r.json()["audio_base64"]


def test_ar2en_has_no_audio(client):
    r = client.post(
        "/translate-speak", json={"text": "ازيك", "direction": "ar2en"}, headers=H
    )
    assert r.json()["audio_base64"] == ""


def test_llm_down_gives_502(client, monkeypatch):
    async def boom(*a, **k):
        raise httpx.ConnectError("down")
        yield ""  # makes this an async generator

    monkeypatch.setattr(llm, "stream_translate", boom)
    r = client.post("/translate", json={"text": "hi"}, headers=H)
    assert r.status_code == 502


def test_tts_down_gives_502(client, monkeypatch):
    async def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(tts, "synthesize", boom)
    r = client.post("/speak", json={"text": "hi"}, headers=H)
    assert r.status_code == 502


def test_prompt_format():
    msgs = build_messages("hello", "en2ar")
    assert msgs == [
        {
            "role": "user",
            "content": "Translate the following English text into Egyptian Arabic\nhello",
        }
    ]


def test_prompt_ar2en_format():
    msgs = build_messages("ازيك", "ar2en")
    assert msgs == [
        {
            "role": "user",
            "content": "Translate the following Egyptian Arabic text into English\nازيك",
        }
    ]
