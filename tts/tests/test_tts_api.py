from fastapi.testclient import TestClient

from tts.app.main import app


def test_health_and_ready():
    with TestClient(app) as client:
        health = client.get("/health")
        ready = client.get("/ready")

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "backend": "stub"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready", "backend": "stub"}


def test_speak_returns_wav():
    with TestClient(app) as client:
        response = client.post("/speak", json={"text": "ازيك"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"


def test_speak_rejects_bad_input():
    with TestClient(app) as client:
        empty = client.post("/speak", json={"text": ""})
        too_long = client.post("/speak", json={"text": "a" * 1001})

    assert empty.status_code == 422
    assert too_long.status_code == 422
