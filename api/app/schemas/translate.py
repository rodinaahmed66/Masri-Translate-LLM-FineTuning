from pydantic import BaseModel, Field

from .common import Direction


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1)
    direction: Direction = "en2ar"


class TranslateResponse(BaseModel):
    translation: str
    direction: Direction
    latency_ms: float
