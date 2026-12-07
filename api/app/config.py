from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    LLM_URL: str
    LLM_MODEL: str
    LLM_TIMEOUT: float
    MAX_NEW_TOKENS: int
    REPETITION_PENALTY: float

    TTS_URL: str
    TTS_TIMEOUT: float

    API_KEY: str
    MAX_INPUT_CHARS: int

    LANGFUSE_PUBLIC_KEY: str
    LANGFUSE_SECRET_KEY: str
    LANGFUSE_BASE_URL: str


@lru_cache
def get_settings() -> Settings:
    return Settings()
