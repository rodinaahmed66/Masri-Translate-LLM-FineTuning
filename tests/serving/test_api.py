def test_translate(client):
    response = client.post(
        "/v1/translate", json={"text": "I am going home", "target_lang": "ar"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["translation"] == "اهلا بيك"
    assert body["source_lang"] == "en"
    assert body["target_lang"] == "ar"
    assert body["completion_tokens"] == 2


def test_translate_detects_arabic(client):
    response = client.post(
        "/v1/translate", json={"text": "انا رايح البيت", "target_lang": "en"}
    )

    assert response.json()["source_lang"] == "ar"


def test_translate_streams_tokens(client):
    with client.stream(
        "POST",
        "/v1/translate",
        json={"text": "hello", "target_lang": "ar", "stream": True},
    ) as response:
        lines = [line for line in response.iter_lines() if line]

    assert '{"token": "اهلا"}' in lines[0]
    assert lines[-1] == "data: [DONE]"


def test_translate_rejects_same_language(client):
    response = client.post(
        "/v1/translate",
        json={"text": "hello", "source_lang": "en", "target_lang": "en"},
    )

    assert response.status_code == 400


def test_translate_rejects_long_text(client_factory):
    with client_factory(MAX_INPUT_CHARS=3) as client:
        response = client.post("/v1/translate", json={"text": "too long"})

    assert response.status_code == 413


def test_translate_reports_vllm_failure(client_factory, handler_factory):
    with client_factory(handler_factory(status=500)) as client:
        response = client.post("/v1/translate", json={"text": "hello"})

    assert response.status_code == 502


def test_api_key(client_factory):
    with client_factory(API_KEY="secret") as client:
        rejected = client.post("/v1/translate", json={"text": "hello"})
        accepted = client.post(
            "/v1/translate",
            json={"text": "hello"},
            headers={"Authorization": "Bearer secret"},
        )

    assert rejected.status_code == 401
    assert accepted.status_code == 200


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_health_reports_vllm_down(client_factory, handler_factory):
    with client_factory(handler_factory(status=503)) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
