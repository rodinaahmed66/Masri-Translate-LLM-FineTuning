from typing import Literal

from pydantic import BaseModel, Field, model_validator

Language = Literal["en", "ar"]
SourceLanguage = Literal["en", "ar", "auto"]


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=8000)
    source_lang: SourceLanguage = "auto"
    target_lang: Language
    stream: bool = False
    max_new_tokens: int = Field(default=512, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)

    @model_validator(mode="after")
    def validate_direction(self) -> "TranslateRequest":
        if self.source_lang != "auto" and self.source_lang == self.target_lang:
            raise ValueError("source_lang and target_lang must differ")
        return self


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    tokens_per_second: float | None = None
    total_ms: float = 0.0


class TranslateResponse(BaseModel):
    request_id: str
    translation: str
    source_lang: Language
    target_lang: Language
    model: str
    model_revision: str | None = None
    prompt_version: str
    usage: Usage


class ModelInfo(BaseModel):
    status: Literal["ok", "not_ready"]
    model: str
    revision: str
    device: str
    dtype: str
    prompt_version: str
    backend: str


class HealthResponse(BaseModel):
    status: Literal["ok", "not_ready"]
    version: str
    model_loaded: bool
    model: str
    revision: str
    device: str
    dtype: str
    prompt_version: str
    backend: str
    uptime_seconds: float
