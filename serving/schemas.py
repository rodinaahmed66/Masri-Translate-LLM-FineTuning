from typing import Literal

from pydantic import BaseModel, Field


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1)
    source_lang: Literal["auto", "en", "ar"] = "auto"
    target_lang: Literal["en", "ar"] = "ar"
    max_new_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False


class TranslateResponse(BaseModel):
    translation: str
    source_lang: str
    target_lang: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
