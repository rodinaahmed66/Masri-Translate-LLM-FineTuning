import time

import httpx

from . import llm, tracing, tts
from .config import Settings
from .errors import UpstreamError
from .metrics import OUTPUT_CHARS, TRANSLATE_LATENCY, TTS_LATENCY, UPSTREAM_ERRORS
from .schemas import Direction


async def translate_text(
    http: httpx.AsyncClient,
    s: Settings,
    text: str,
    direction: Direction,
) -> tuple[str, float]:
    t0 = time.perf_counter()

    with tracing.span("translate", {"text": text, "direction": direction}) as obs:
        try:
            out = await llm.translate(http, s, text, direction)
        except httpx.HTTPError as e:
            UPSTREAM_ERRORS.labels("llm").inc()
            raise UpstreamError("llm", "translation backend unavailable") from e

        elapsed_ms = (time.perf_counter() - t0) * 1000
        TRANSLATE_LATENCY.labels(direction).observe(elapsed_ms / 1000)
        OUTPUT_CHARS.labels(direction).inc(len(out))

        if obs is not None:
            obs.update(output={"translation": out})
        return out, elapsed_ms


async def synthesize(http: httpx.AsyncClient, s: Settings, text: str) -> bytes:
    t0 = time.perf_counter()

    with tracing.span("synthesize", {"text": text}) as obs:
        try:
            audio = await tts.synthesize(http, s, text)
        except httpx.HTTPError as e:
            UPSTREAM_ERRORS.labels("tts").inc()
            raise UpstreamError("tts", "tts backend unavailable") from e

        TTS_LATENCY.observe(time.perf_counter() - t0)

        if obs is not None:
            obs.update(output={"audio_bytes": len(audio)})
        return audio
