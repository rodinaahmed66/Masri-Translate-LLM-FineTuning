from fastapi import HTTPException

from .config import Settings


def check_len(text: str, s: Settings, limit_attr: str = "MAX_INPUT_CHARS"):
    limit = getattr(s, limit_attr)
    if len(text) > limit:
        raise HTTPException(413, f"text longer than {limit} characters")
