import logging

from fastapi import Request, status
from fastapi.responses import JSONResponse

log = logging.getLogger("api")


class UpstreamError(Exception):
    """Raised when vLLM or the TTS service cannot serve a request."""

    def __init__(self, service: str, message: str):
        self.service = service
        self.message = message
        super().__init__(message)


async def upstream_error_handler(_request: Request, exc: UpstreamError) -> JSONResponse:
    log.error("%s backend error: %s", exc.service, exc.__cause__)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": exc.message},
    )
