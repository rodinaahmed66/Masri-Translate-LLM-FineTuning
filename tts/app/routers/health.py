from fastapi import APIRouter, Request, Response

router = APIRouter()


@router.get("/health")
def health(request: Request):
    engine = request.app.state.engine
    return {"status": "ok", "backend": engine.backend.name}


@router.get("/ready")
def ready(request: Request):
    engine = request.app.state.engine
    if not engine.ready:
        return Response(
            content='{"status":"not ready"}',
            media_type="application/json",
            status_code=503,
        )
    return {"status": "ready", "backend": engine.backend.name}
