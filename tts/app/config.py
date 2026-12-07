from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    TTS_BACKEND: str = "stub"
    TTS_REF_AUDIO: str = "/app/reference_egyptian.wav"
    TTS_CACHE_DIR: str = "/tmp/tts_cache"
    TTS_MAX_TEXT_LENGTH: int = 1000


@lru_cache
def get_settings() -> Settings:
    return Settings()
