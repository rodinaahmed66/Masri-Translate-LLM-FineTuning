import logging
import time
from contextlib import nullcontext

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request

from ..clients import translate as translate_text
from ..config import Settings, get_settings
from ..deps import check_len
from ..observability import (
    LLM_OUTPUT_TOKENS,
    LLM_RESPONSE_LATENCY,
    LLM_TOKEN_GAP,
    LLM_TOKENS_PER_SECOND,
    LLM_TTFT,
    TRANSLATE_LATENCY,
    UPSTREAM_ERRORS,
    get_langfuse,
)
from ..schemas import TranslateRequest, TranslateResponse

log = logging.getLogger("api")
router = APIRouter()


def tokens_per_second(result, elapsed: float) -> float:
    decode_s = sum(result.token_gaps)
    if decode_s > 0 and result.tokens > 1:
        return (result.tokens - 1) / decode_s
    if elapsed > 0 and result.tokens > 0:
        return result.tokens / elapsed
    return 0.0


def record_translation(result, direction: str, elapsed: float, speed: float) -> None:
    LLM_RESPONSE_LATENCY.labels(direction).observe(elapsed)
    if result.ttft_s is not None:
        LLM_TTFT.labels(direction).observe(result.ttft_s)
    LLM_OUTPUT_TOKENS.labels(direction).inc(result.tokens)
    if speed > 0:
        LLM_TOKENS_PER_SECOND.labels(direction).observe(speed)
    for gap in result.token_gaps:
        LLM_TOKEN_GAP.labels(direction).observe(gap)


@router.post("/translate", response_model=TranslateResponse)
async def translate(
    req: TranslateRequest,
    request: Request,
    settings: Settings = Depends(get_settings),
):
    check_len(req.text, settings)
    langfuse = get_langfuse(request.app, settings)
    start = time.perf_counter()

    span_context = (
        langfuse.start_as_current_observation(
            as_type="span",
            name="translate",
            input={"text": req.text, "direction": req.direction},
        )
        if langfuse
        else nullcontext()
    )

    with span_context as span:
        generation_context = (
            langfuse.start_as_current_observation(
                as_type="generation",
                name="llm-response",
                model=settings.LLM_MODEL,
                input={"text": req.text, "direction": req.direction},
            )
            if langfuse
            else nullcontext()
        )

        with generation_context as generation:
            try:
                result = await translate_text(
                    request.app.state.http, settings, req.text, req.direction
                )
            except httpx.HTTPError as error:
                UPSTREAM_ERRORS.labels("llm").inc()
                log.error("llm error: %s", error)
                raise HTTPException(502, "translation backend unavailable")

            elapsed_so_far = time.perf_counter() - start
            speed = tokens_per_second(result, elapsed_so_far)

            if generation is not None:
                mean_gap = (
                    sum(result.token_gaps) / len(result.token_gaps)
                    if result.token_gaps
                    else 0.0
                )
                generation.update(
                    output=result.text,
                    usage_details={"output_tokens": result.tokens},
                    metadata={
                        "ttft_s": round(result.ttft_s, 3)
                        if result.ttft_s is not None
                        else None,
                        "mean_token_gap_s": round(mean_gap, 3),
                        "tokens_per_second": round(speed, 2),
                    },
                )

        if span is not None:
            span.update(output=result.text)

    elapsed = time.perf_counter() - start
    TRANSLATE_LATENCY.labels(req.direction).observe(elapsed)
    record_translation(result, req.direction, elapsed, speed)
    return TranslateResponse(
        translation=result.text,
        direction=req.direction,
        latency_ms=round(elapsed * 1000, 1),
        output_tokens=result.tokens,
        tokens_per_second=round(speed, 2),
    )
