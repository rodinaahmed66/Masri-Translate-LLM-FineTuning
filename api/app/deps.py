from fastapi import HTTPException

from .config import Settings


def check_len(text: str, s: Settings):
    if len(text) > s.MAX_INPUT_CHARS:
        raise HTTPException(413, f"text longer than {s.MAX_INPUT_CHARS} characters")
