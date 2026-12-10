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
        speech = await synthesize(settings, req.text)
    except Exception as error:
        # Failures are measured too, not just successful requests.
        TTS_LATENCY.labels(cache="error").observe(time.perf_counter() - start)
        UPSTREAM_ERRORS.labels("tts").inc()
        log.error("tts error: %s", error)
        raise HTTPException(502, "tts backend unavailable")

    TTS_LATENCY.labels(cache="hit" if speech.cached else "miss").observe(
        time.perf_counter() - start
    )
    return Response(speech.data, media_type=speech.media_type)
