from pydantic import BaseModel, Field


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1)
