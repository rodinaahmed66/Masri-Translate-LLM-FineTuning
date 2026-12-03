import json

from fastapi.testclient import TestClient

from serving.backends.fake import FakeTranslator
from serving.main import create_app


def _events(response) -> list[dict]:
    events = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: ") :]))
    return events


def test_translate_en_to_ar(client):
    response = client.post(
        "/v1/translate",
        json={"text": "I am going home now", "target_lang": "ar"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source_lang"] == "en"
    assert body["target_lang"] == "ar"
    assert body["translation"] == "[ar] I am going home now"
    assert body["prompt_version"] == "v1"
    assert body["usage"]["completion_tokens"] > 0
    assert body["usage"]["ttft_ms"] is not None
    assert response.headers["X-Request-ID"] == body["request_id"]


def test_translate_ar_to_en(client):
    response = client.post(
        "/v1/translate",
        json={"text": "انا رايح البيت", "target_lang": "en"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["source_lang"] == "ar"
    assert body["translation"] == "[en] انا رايح البيت"


def test_explicit_source_language(client):
    response = client.post(
        "/v1/translate",
        json={
            "text": "hello",
            "source_lang": "en",
            "target_lang": "ar",
        },
    )
    assert response.status_code == 200
    assert response.json()["source_lang"] == "en"


def test_same_direction_is_rejected(client):
    response = client.post(
        "/v1/translate",
        json={
            "text": "hello",
            "source_lang": "en",
            "target_lang": "en",
        },
    )
    assert response.status_code == 422


def test_empty_text_is_rejected(client):
    response = client.post("/v1/translate", json={"text": "", "target_lang": "ar"})
    assert response.status_code == 422


def test_missing_target_is_rejected(client):
    response = client.post("/v1/translate", json={"text": "hello"})
    assert response.status_code == 422


def test_text_limit_is_enforced(settings_factory):
    settings = settings_factory(MAX_INPUT_CHARS=5)
    app = create_app(settings=settings, backend=FakeTranslator())
    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/translate", json={"text": "hello world", "target_lang": "ar"}
        )
    assert response.status_code == 422
    assert "character limit" in response.json()["detail"]


def test_translate_stream(client):
    with client.stream(
        "POST",
        "/v1/translate",
        json={"text": "I am going home", "target_lang": "ar", "stream": True},
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _events(response)

    assert events[0]["type"] == "token"
    assert events[-1]["type"] == "done"
    assert events[-1]["translation"] == "[ar] I am going home"
    assert events[-1]["usage"]["ttft_ms"] is not None
    assert events[-1]["usage"]["total_ms"] >= 0


def test_stream_has_done_event_even_for_one_token(client):
    with client.stream(
        "POST",
        "/v1/translate",
        json={"text": "hi", "target_lang": "ar", "stream": True},
    ) as response:
        events = _events(response)

    assert [event["type"] for event in events].count("done") == 1
