import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from .config import get_settings
from .observability import shutdown_langfuse
from .routers import health, speak, translate
from .tts_engine import load_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if not settings.API_KEY:
        log.warning("API_KEY is empty; protected endpoints will reject requests")
    app.state.settings = settings
    app.state.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=100))
    app.state.langfuse = None
    await load_model(settings)
    yield
    shutdown_langfuse(app)
    await app.state.http.aclose()


app = FastAPI(title="Masri Translate API", version="1.0.0", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, include_in_schema=False)

app.include_router(health.router)
app.include_router(translate.router)
app.include_router(speak.router)


ui_dir = Path(__file__).resolve().parents[2] / "ui"
if not ui_dir.is_dir():
    ui_dir = Path("ui")

if ui_dir.is_dir():
    app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
