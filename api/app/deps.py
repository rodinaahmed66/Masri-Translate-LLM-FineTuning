import secrets

from fastapi import Depends, Header, HTTPException, Request, status
from httpx import AsyncClient

from .config import Settings, get_settings


def require_api_key(
    x_api_key: str = Header(default=""),
    s: Settings = Depends(get_settings),
) -> None:
    if s.API_KEY and not secrets.compare_digest(x_api_key, s.API_KEY):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid API key")


def enforce_input_length(text: str, s: Settings) -> None:
    if len(text) > s.MAX_INPUT_CHARS:
        raise HTTPException(
            status.HTTP_413_CONTENT_TOO_LARGE,
            f"text longer than {s.MAX_INPUT_CHARS} characters",
        )


def get_http_client(request: Request) -> AsyncClient:
    return request.app.state.http
