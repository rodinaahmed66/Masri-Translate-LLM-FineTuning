from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    VLLM_BASE_URL: str = "http://127.0.0.1:8001"
    SERVED_MODEL_NAME: str = "masri-translate"
    VLLM_API_KEY: str = ""
    VLLM_TIMEOUT: float = 120.0

    API_KEY: str = ""
    MAX_INPUT_CHARS: int = 4000
    MAX_NEW_TOKENS: int = 512


def get_settings():
    return Settings()
