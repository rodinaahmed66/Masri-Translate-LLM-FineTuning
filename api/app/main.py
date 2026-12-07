import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.staticfiles import StaticFiles

from . import llm, tts
from .config import Settings, get_settings
from .schemas import SpeakRequest, TranslateRequest, TranslateResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=100))
    yield
    await app.state.http.aclose()


app = FastAPI(title="Masri Translate API", version="1.0.0", lifespan=lifespan)


def auth(x_api_key: str = Header(default=""), s: Settings = Depends(get_settings)):
    if s.API_KEY and x_api_key != s.API_KEY:
        raise HTTPException(401, "invalid API key")


def check_len(text: str, s: Settings):
    if len(text) > s.MAX_INPUT_CHARS:
        raise HTTPException(413, f"text longer than {s.MAX_INPUT_CHARS} characters")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/translate", response_model=TranslateResponse, dependencies=[Depends(auth)])
async def translate(req: TranslateRequest, s: Settings = Depends(get_settings)):
    check_len(req.text, s)
    start = time.perf_counter()
    try:
        out = await llm.translate(app.state.http, s, req.text, req.direction)
    except httpx.HTTPError as e:
        log.error("llm error: %s", e)
        raise HTTPException(502, "translation backend unavailable")
    ms = (time.perf_counter() - start) * 1000
    return TranslateResponse(
        translation=out,
        direction=req.direction,
        latency_ms=round(ms, 1),
    )


@app.post("/speak", dependencies=[Depends(auth)])
async def speak(req: SpeakRequest, s: Settings = Depends(get_settings)):
    check_len(req.text, s)
    try:
        audio = await tts.synthesize(app.state.http, s, req.text)
    except httpx.HTTPError as e:
        log.error("tts error: %s", e)
        raise HTTPException(502, "tts backend unavailable")
    return Response(audio, media_type="audio/wav")


ui_dir = Path(__file__).resolve().parents[2] / "ui"
if not ui_dir.is_dir():
    ui_dir = Path("ui")

if ui_dir.is_dir():
    app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
