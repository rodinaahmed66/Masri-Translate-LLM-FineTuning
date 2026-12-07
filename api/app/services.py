import time
from dataclasses import dataclass

import httpx

from . import llm, tracing, tts
from .config import Settings
from .errors import UpstreamError
from .metrics import (
    LLM_INTER_TOKEN,
    LLM_OUTPUT_TOKENS,
    LLM_TTFT,
    OUTPUT_CHARS,
    TRANSLATE_LATENCY,
    TTS_LATENCY,
    UPSTREAM_ERRORS,
)
from .schemas import Direction


@dataclass
class TranslationResult:
    text: str
    total_ms: float
    ttft_ms: float
    tokens_per_second: float


async def translate_text(
    http: httpx.AsyncClient,
    s: Settings,
    text: str,
    direction: Direction,
) -> TranslationResult:
    t0 = time.perf_counter()
    first_at: float | None = None
    last_at: float | None = None
    tokens = 0
    parts: list[str] = []

    with tracing.span("translate", {"text": text, "direction": direction}) as obs:
        try:
            async for delta in llm.stream_translate(http, s, text, direction):
                now = time.perf_counter()
                if first_at is None:
                    first_at = now
                    LLM_TTFT.labels(direction).observe(now - t0)
                else:
                    LLM_INTER_TOKEN.labels(direction).observe(now - last_at)
                last_at = now
                tokens += 1
                parts.append(delta)
        except httpx.HTTPError as e:
            UPSTREAM_ERRORS.labels("llm").inc()
            raise UpstreamError("llm", "translation backend unavailable") from e

        out = "".join(parts).strip()
        if not out:
            UPSTREAM_ERRORS.labels("llm").inc()
            raise UpstreamError("llm", "empty response from translation backend")

        total = time.perf_counter() - t0
        ttft = first_at - t0 if first_at is not None else total
        generation = last_at - first_at if first_at is not None and last_at else 0.0
        tps = (tokens - 1) / generation if tokens > 1 and generation > 0 else 0.0

        TRANSLATE_LATENCY.labels(direction).observe(total)
        OUTPUT_CHARS.labels(direction).inc(len(out))
        LLM_OUTPUT_TOKENS.labels(direction).inc(tokens)

        if obs is not None:
            obs.update(
                output={
                    "translation": out,
                    "ttft_ms": round(ttft * 1000, 1),
                    "tokens_per_second": round(tps, 1),
                }
            )

        return TranslationResult(
            text=out,
            total_ms=total * 1000,
            ttft_ms=ttft * 1000,
            tokens_per_second=tps,
        )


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
