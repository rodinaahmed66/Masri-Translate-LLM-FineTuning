import logging
import time
from contextlib import nullcontext

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request

from .. import llm, metrics, tracing
from ..config import Settings, get_settings
from ..deps import auth, check_len
from ..schema.translation import TranslateRequest, TranslateResponse

log = logging.getLogger("api")
router = APIRouter()


def record_translation(result: llm.Translation, direction: str, elapsed: float):
    metrics.LLM_RESPONSE_LATENCY.labels(direction).observe(elapsed)
    metrics.LLM_TTFT.labels(direction).observe(result.ttft_s)
    metrics.LLM_OUTPUT_TOKENS.labels(direction).inc(result.tokens)
    for gap in result.token_gaps:
        metrics.LLM_TOKEN_GAP.labels(direction).observe(gap)


@router.post("/translate", response_model=TranslateResponse, dependencies=[Depends(auth)])
async def translate(
    req: TranslateRequest,
    request: Request,
    s: Settings = Depends(get_settings),
):
    check_len(req.text, s)
    langfuse = tracing.get_client(request.app, s)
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
                model=s.LLM_MODEL,
                input={"text": req.text, "direction": req.direction},
            )
            if langfuse
            else nullcontext()
        )

        with generation_context as generation:
            try:
                result = await llm.translate(
                    request.app.state.http, s, req.text, req.direction
                )
            except httpx.HTTPError as e:
                metrics.UPSTREAM_ERRORS.labels("llm").inc()
                log.error("llm error: %s", e)
                raise HTTPException(502, "translation backend unavailable")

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
                        "ttft_s": round(result.ttft_s, 3),
                        "mean_token_gap_s": round(mean_gap, 3),
                    },
                )

        if span is not None:
            span.update(output=result.text)

    elapsed = time.perf_counter() - start
    metrics.TRANSLATE_LATENCY.labels(req.direction).observe(elapsed)
    record_translation(result, req.direction, elapsed)
    return TranslateResponse(
        translation=result.text,
        direction=req.direction,
        latency_ms=round(elapsed * 1000, 1),
    )
