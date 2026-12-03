from fastapi import APIRouter, Depends
from httpx import AsyncClient

from ..config import Settings, get_settings
from ..deps import enforce_input_length, get_http_client, require_api_key
from ..schemas import TranslateRequest, TranslateResponse
from ..services import translate_text

router = APIRouter()


@router.post(
    "/translate",
    response_model=TranslateResponse,
    dependencies=[Depends(require_api_key)],
)
async def translate(
    req: TranslateRequest,
    http: AsyncClient = Depends(get_http_client),
    s: Settings = Depends(get_settings),
) -> TranslateResponse:
    enforce_input_length(req.text, s)
    out, ms = await translate_text(http, s, req.text, req.direction)
    return TranslateResponse(
        translation=out,
        direction=req.direction,
        latency_ms=round(ms, 1),
    )
