from typing import Literal

from pydantic import BaseModel, Field

Direction = Literal["en2ar", "ar2en"]


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1)
    direction: Direction = "en2ar"


class TranslateResponse(BaseModel):
    translation: str
    direction: Direction
    latency_ms: float
    output_tokens: int
    tokens_per_second: float


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1)
