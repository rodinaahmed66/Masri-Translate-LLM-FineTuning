from pydantic import BaseModel, Field

from .common import Direction


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1)
    direction: Direction = "en2ar"


class TranslateResponse(BaseModel):
    translation: str
    direction: Direction
    latency_ms: float
    ttft_ms: float = 0.0
    tokens_per_second: float = 0.0
