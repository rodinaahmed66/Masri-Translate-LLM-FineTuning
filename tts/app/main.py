"""TTS service.

Loads the TTS backend once at startup and serves speech generation.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from .backends import get_backend
from .cache import AudioCache
from .config import get_settings
from .engine import TTSEngine
from .routers import health, speak


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    backend = get_backend(settings)
    cache = AudioCache(settings.TTS_CACHE_DIR, backend.name, backend.voice_id)
    engine = TTSEngine(backend, cache)
    engine.load()
    app.state.engine = engine
    app.state.settings = settings
    yield


app = FastAPI(title="TTS service", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, include_in_schema=False)

app.include_router(health.router)
app.include_router(speak.router)
