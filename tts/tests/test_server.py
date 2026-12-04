import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402, I001

from server import app  # noqa: E402


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["backend"] == "stub"


def test_synthesize_returns_wav(client):
    r = client.post("/synthesize", json={"text": "ازيك"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.content[:4] == b"RIFF"


def test_empty_text_is_rejected(client):
    r = client.post("/synthesize", json={"text": "   "})
    assert r.status_code == 400
