def test_live(client):
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "alive"}


def test_ready_reports_loaded_model(client):
    response = client.get("/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["backend"] == "fake"
    assert body["prompt_version"] == "v1"
    assert body["uptime_seconds"] >= 0


def test_model_info(client):
    response = client.get("/health/model")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["device"] == "cpu"
    assert body["dtype"] == "float32"


def test_ready_is_503_before_load(client):
    client.app.state.translator.close()
    response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
