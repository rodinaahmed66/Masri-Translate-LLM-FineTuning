def test_v1_requires_api_key(auth_client):
    response = auth_client.post(
        "/v1/translate", json={"text": "hello", "target_lang": "ar"}
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "unauthorized"


def test_wrong_api_key_is_rejected(auth_client):
    response = auth_client.post(
        "/v1/translate",
        json={"text": "hello", "target_lang": "ar"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 401


def test_correct_api_key_is_accepted(auth_client):
    response = auth_client.post(
        "/v1/translate",
        json={"text": "hello", "target_lang": "ar"},
        headers={"Authorization": "Bearer secret"},
    )
    assert response.status_code == 200


def test_health_is_public(auth_client):
    assert auth_client.get("/health/live").status_code == 200
    assert auth_client.get("/health/ready").status_code == 200
