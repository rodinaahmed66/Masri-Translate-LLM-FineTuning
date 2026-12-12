import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


def _llm_health_url(llm_url: str) -> str:
    base = llm_url.split("/v1/", 1)[0].rstrip("/")
    return f"{base}/health"


@router.get("/health")
async def health(request: Request):
    settings = request.app.state.settings
    url = _llm_health_url(settings.LLM_URL)
    try:
        response = await request.app.state.http.get(url, timeout=5.0)
        response.raise_for_status()
    except httpx.HTTPError:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "llm": "unreachable"},
        )
    return {"status": "ok", "llm": "reachable"}
