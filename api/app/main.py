import logging
import time
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from . import llm, metrics, tracing, tts
from .config import Settings, get_settings
from .schemas import SpeakRequest, TranslateRequest, TranslateResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=100))
    app.state.langfuse = None
    yield
    tracing.shutdown(app)
    await app.state.http.aclose()


app = FastAPI(title="Masri Translate API", version="1.0.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, include_in_schema=False)


def auth(x_api_key: str = Header(default=""), s: Settings = Depends(get_settings)):
    if s.API_KEY and x_api_key != s.API_KEY:
        raise HTTPException(401, "invalid API key")


def check_len(text: str, s: Settings):
    if len(text) > s.MAX_INPUT_CHARS:
        raise HTTPException(413, f"text longer than {s.MAX_INPUT_CHARS} characters")


@app.get("/health")
def health():
    return {"status": "ok"}


def record_translation(result: llm.Translation, direction: str, elapsed: float):
    metrics.LLM_RESPONSE_LATENCY.labels(direction).observe(elapsed)
    metrics.LLM_TTFT.labels(direction).observe(result.ttft_s)
    metrics.LLM_OUTPUT_TOKENS.labels(direction).inc(result.tokens)
    for gap in result.token_gaps:
        metrics.LLM_TOKEN_GAP.labels(direction).observe(gap)


@app.post("/translate", response_model=TranslateResponse, dependencies=[Depends(auth)])
async def translate(req: TranslateRequest, s: Settings = Depends(get_settings)):
    check_len(req.text, s)
    langfuse = tracing.get_client(app, s)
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
                result = await llm.translate(app.state.http, s, req.text, req.direction)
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


@app.post("/speak", dependencies=[Depends(auth)])
async def speak(req: SpeakRequest, s: Settings = Depends(get_settings)):
    check_len(req.text, s)
    start = time.perf_counter()
    try:
        audio = await tts.synthesize(app.state.http, s, req.text)
    except httpx.HTTPError as e:
        metrics.UPSTREAM_ERRORS.labels("tts").inc()
        log.error("tts error: %s", e)
        raise HTTPException(502, "tts backend unavailable")

    metrics.TTS_LATENCY.observe(time.perf_counter() - start)
    return Response(audio, media_type="audio/wav")


ui_dir = Path(__file__).resolve().parents[2] / "ui"
if not ui_dir.is_dir():
    ui_dir = Path("ui")

if ui_dir.is_dir():
    app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
