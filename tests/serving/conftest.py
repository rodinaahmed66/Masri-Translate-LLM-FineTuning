import pytest

from serving.config import ServeSettings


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
