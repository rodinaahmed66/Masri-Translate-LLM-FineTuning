import time

from fastapi import APIRouter, Request, Response

from serving import __version__
from serving.prompts import PROMPT_VERSION
from serving.schemas import HealthResponse, ModelInfo

router = APIRouter(prefix="/health", tags=["health"])


def _info(request: Request) -> ModelInfo:
    settings = request.app.state.settings
    backend = request.app.state.translator
    loaded = backend.is_loaded
    return ModelInfo(
        status="ok" if loaded else "not_ready",
        model=backend.name,
        revision=settings.revision,
        device=backend.device,
        dtype=backend.dtype,
        prompt_version=PROMPT_VERSION,
        backend=settings.SERVE_BACKEND,
    )


@router.get("/live")
def live() -> dict[str, str]:
    return {"status": "alive"}


@router.get("/ready", response_model=HealthResponse)
def ready(response: Response, request: Request) -> HealthResponse:
    info = _info(request)
    backend = request.app.state.translator
    if not backend.is_loaded:
        response.status_code = 503
    return HealthResponse(
        status=info.status,
        version=__version__,
        model_loaded=backend.is_loaded,
        model=info.model,
        revision=info.revision,
        device=info.device,
        dtype=info.dtype,
        prompt_version=info.prompt_version,
        backend=info.backend,
        uptime_seconds=max(0.0, time.time() - request.app.state.started_at),
    )


@router.get("/model", response_model=ModelInfo)
def model(request: Request) -> ModelInfo:
    return _info(request)
