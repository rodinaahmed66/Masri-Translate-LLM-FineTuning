import base64

from fastapi import APIRouter, Depends
from httpx import AsyncClient

from ..config import Settings, get_settings
from ..deps import enforce_input_length, get_http_client, require_api_key
from ..schemas import TranslateRequest, TranslateSpeakResponse
from ..services import synthesize, translate_text

router = APIRouter()


@router.post(
    "/translate-speak",
    response_model=TranslateSpeakResponse,
    dependencies=[Depends(require_api_key)],
)
async def translate_speak(
    req: TranslateRequest,
    http: AsyncClient = Depends(get_http_client),
    s: Settings = Depends(get_settings),
) -> TranslateSpeakResponse:
    enforce_input_length(req.text, s)
    result = await translate_text(http, s, req.text, req.direction)

    # The TTS speaks Egyptian Arabic, so only en2ar output is voiced.
    audio = await synthesize(http, s, result.text) if req.direction == "en2ar" else b""
    return TranslateSpeakResponse(
        translation=result.text,
        direction=req.direction,
        latency_ms=round(result.total_ms, 1),
        ttft_ms=round(result.ttft_ms, 1),
        tokens_per_second=round(result.tokens_per_second, 1),
        audio_base64=base64.b64encode(audio).decode(),
    )
