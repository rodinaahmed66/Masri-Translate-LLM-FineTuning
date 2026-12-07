import logging
import time

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response

from .. import metrics, tts
from ..config import Settings, get_settings
from ..deps import auth, check_len
from ..schema.translation import SpeakRequest

log = logging.getLogger("api")
router = APIRouter()


@router.post("/speak", dependencies=[Depends(auth)])
async def speak(
    req: SpeakRequest,
    request: Request,
    s: Settings = Depends(get_settings),
):
    check_len(req.text, s)
    start = time.perf_counter()
    try:
        audio = await tts.synthesize(request.app.state.http, s, req.text)
    except httpx.HTTPError as e:
        metrics.UPSTREAM_ERRORS.labels("tts").inc()
        log.error("tts error: %s", e)
        raise HTTPException(502, "tts backend unavailable")

    metrics.TTS_LATENCY.observe(time.perf_counter() - start)
    return Response(audio, media_type="audio/wav")
