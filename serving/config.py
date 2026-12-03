from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServeSettings(BaseSettings):
    """Runtime settings for the serving API.

    All values can be supplied through environment variables or a local
    ``.env`` file. Defaults are intentionally safe: no GPU and no model
    download are required just to import the application.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        case_sensitive=True,
    )

    SERVE_BACKEND: Literal["fake", "hf", "vllm"] = "fake"

    MODEL_ID: str = "rodinaahmed30/qwen2.5-1.5b-masri-translation"
    MODEL_REVISION: str | None = None
    ADAPTER_ID: str | None = None
    TOKENIZER_ID: str | None = None
    HF_TOKEN: str | None = None
    TRUST_REMOTE_CODE: bool = False

    DEVICE: str = "auto"
    DTYPE: Literal["auto", "float16", "bfloat16", "float32"] = "auto"
    PRELOAD: bool = True
    WARMUP: bool = True

    MAX_CONTEXT_TOKENS: int = 2048
    MAX_NEW_TOKENS: int = 512
    MAX_INPUT_CHARS: int = 4000

    # vLLM gateway. The model server runs separately (`vllm serve ...`).
    VLLM_BASE_URL: str = "http://127.0.0.1:8001"
    VLLM_API_KEY: str | None = None
    VLLM_MODEL: str | None = None
    VLLM_TIMEOUT_S: float = 300.0
    VLLM_STARTUP_TIMEOUT_S: float = 300.0
    VLLM_HEALTH_CACHE_S: float = 5.0
    VLLM_HEALTH_PATH: str = "/health"

    API_KEY: str | None = None
    CORS_ORIGINS: str = "*"
    LOG_LEVEL: str = "info"

    @property
    def cors_origins(self) -> list[str]:
        value = self.CORS_ORIGINS.strip()
        if value == "*":
            return ["*"]
        return [origin.strip() for origin in value.split(",") if origin.strip()]

    @property
    def revision(self) -> str:
        return self.MODEL_REVISION or "main"


@lru_cache
def get_serve_settings() -> ServeSettings:
    return ServeSettings()
