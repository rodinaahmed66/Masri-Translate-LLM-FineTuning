import pytest
from fastapi.testclient import TestClient

from serving.backends.fake import FakeTranslator
from serving.config import ServeSettings
from serving.main import create_app


def make_settings(**overrides) -> ServeSettings:
    values = {
        "SERVE_BACKEND": "fake",
        "API_KEY": None,
        "PRELOAD": True,
        "WARMUP": False,
        "MAX_INPUT_CHARS": 4000,
        "MAX_NEW_TOKENS": 512,
        "_env_file": None,
    }
    values.update(overrides)
    return ServeSettings(**values)


@pytest.fixture
def settings() -> ServeSettings:
    return make_settings()


@pytest.fixture
def settings_factory():
    return make_settings


@pytest.fixture
def client(settings):
    app = create_app(settings=settings, backend=FakeTranslator())
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth_client():
    settings = make_settings(API_KEY="secret")
    app = create_app(settings=settings, backend=FakeTranslator())
    with TestClient(app) as test_client:
        yield test_client
