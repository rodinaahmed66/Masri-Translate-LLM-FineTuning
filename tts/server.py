"""TTS service.

Loads the TTS model once at startup and serves speech generation.
TTS_BACKEND=stub  -> returns 1 second of silence for local/testing use.
TTS_BACKEND=namaa -> NAMAA-Space/NAMAA-Egyptian-TTS (Chatterbox Multilingual).
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from engine import TTSEngine, load_config
from routers import health, speak


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = TTSEngine(load_config())
    engine.load()
    app.state.tts = engine
    yield


app = FastAPI(title="TTS service", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, include_in_schema=False)

app.include_router(health.router)
app.include_router(speak.router)
