from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (vLLM)
    LLM_URL: str
    LLM_MODEL: str
    LLM_TIMEOUT: float
    MAX_NEW_TOKENS: int
    REPETITION_PENALTY: float

    # TTS
    TTS_BACKEND: str = "stub"
    TTS_VOICE: str = "ar-EG-SalmaNeural"
    TINYVOCA_MODEL_DIR: str = "/app/tts-model"
    TINYVOCA_VOICE: str = "arzcs_male"
    TINYVOCA_THREADS: int = 1
    TTS_CACHE_DIR: str = "/tmp/tts_cache"
    TTS_MAX_TEXT_LENGTH: int = 1000
    TTS_CACHE_MAX_FILES: int = 256

    # API
    MAX_INPUT_CHARS: int

    # Langfuse
    LANGFUSE_PUBLIC_KEY: str
    LANGFUSE_SECRET_KEY: str
    LANGFUSE_BASE_URL: str


@lru_cache
def get_settings() -> Settings:
    return Settings()
