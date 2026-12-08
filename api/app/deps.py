import secrets

from fastapi import Depends, Header, HTTPException

from .config import Settings, get_settings


def auth(x_api_key: str = Header(default=""), s: Settings = Depends(get_settings)):
    if not s.API_KEY or not secrets.compare_digest(x_api_key, s.API_KEY):
        raise HTTPException(401, "invalid API key")


def check_len(text: str, s: Settings):
    if len(text) > s.MAX_INPUT_CHARS:
        raise HTTPException(413, f"text longer than {s.MAX_INPUT_CHARS} characters")
