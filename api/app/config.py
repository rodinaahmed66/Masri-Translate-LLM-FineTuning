from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    LLM_URL: str = "http://llm:8000/v1/chat/completions"
    LLM_MODEL: str = "masri"  # must match --served-model-name in vLLM
    LLM_TIMEOUT: float = 60.0
    MAX_NEW_TOKENS: int = 512
    REPETITION_PENALTY: float = 1.05

    TTS_URL: str = "http://tts:8001/synthesize"
    TTS_TIMEOUT: float = 180.0

    API_KEY: str = ""  # empty = auth disabled
    MAX_INPUT_CHARS: int = 1000


@lru_cache
def get_settings() -> Settings:
    return Settings()
