from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    DATA_NAME: str
    BASE_MODEL_ID: str
    TOKENIZER_MAX_LENGTH: int
    WANDB_API_KEY: str
    PROJECT_NAME: str
    HF_TOKEN: str
    VAL_SIZE: float
    TEST_SIZE: float
    PREDICTIONS_AR: str
    PREDICTIONS_EN: str

    # LLM-as-judge. Optional so prepare/train/evaluate work without judge keys.
    GROQ_API_KEY: str 
    GROQ_BASE_URL: str 
    JUDGE_MODEL: str 
    JUDGE_N: int 
    JUDGE_TEMPERATURE: float 
    JUDGE_MAX_TOKENS: int 
    JUDGE_OUTPUT_DIR: str 
    MAX_RETRIES: int 
    CRITERIA: list[str]
    SEED: int 
    SLEEP_BETWEEN: int  


def get_settings():
    return Settings()
