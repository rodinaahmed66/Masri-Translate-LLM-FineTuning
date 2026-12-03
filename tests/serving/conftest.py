import json

import httpx
import pytest
from fastapi.testclient import TestClient

from serving.client import VLLMClient
from serving.config import Settings
from serving.main import create_app

TOKENS = ("اهلا", " بيك")


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, VLLM_BASE_URL="http://vllm.test", **overrides)


def make_handler(tokens=TOKENS, status: int = 200, captured: dict | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(status)

        payload = json.loads(request.content)
        if captured is not None:
            captured.update(payload)
        if status != 200:
            return httpx.Response(status)

        usage = {"prompt_tokens": 9, "completion_tokens": len(tokens)}
        if not payload["stream"]:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "".join(tokens)}}],
                    "usage": usage,
                },
            )

        events = [{"choices": [{"delta": {"content": token}}]} for token in tokens]
        events.append({"choices": [], "usage": usage})
        body = "\n\n".join(f"data: {json.dumps(e, ensure_ascii=False)}" for e in events)
        return httpx.Response(200, text=f"{body}\n\ndata: [DONE]\n\n")

    return handler


@pytest.fixture
def handler_factory():
    return make_handler


@pytest.fixture
def client_factory():
    def build(handler=None, **overrides) -> TestClient:
        settings = make_settings(**overrides)
        http = httpx.AsyncClient(
            base_url=settings.VLLM_BASE_URL,
            transport=httpx.MockTransport(handler or make_handler()),
        )
        return TestClient(create_app(settings, VLLMClient(settings, http)))

    return build


@pytest.fixture
def client(client_factory):
    with client_factory() as test_client:
        yield test_client
