import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from ..config import Settings, get_settings
from ..deps import check_len
from ..observability import TTS_LATENCY, UPSTREAM_ERRORS
from ..schemas import SpeakRequest
from ..tts_engine import synthesize

log = logging.getLogger("api")
router = APIRouter()


@router.post("/speak")
async def speak(
    req: SpeakRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
):
    check_len(req.text, settings, "TTS_MAX_TEXT_LENGTH")
    start = time.perf_counter()
    try:
        audio, content_type = await synthesize(settings, req.text)
    except Exception as error:
        UPSTREAM_ERRORS.labels("tts").inc()
        log.error("tts error: %s", error)
        raise HTTPException(502, "tts backend unavailable")

    TTS_LATENCY.observe(time.perf_counter() - start)
    return Response(audio, media_type=content_type)
