import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from . import tracing
from .routers import health, speak, translate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.http = httpx.AsyncClient(limits=httpx.Limits(max_connections=100))
    app.state.langfuse = None
    yield
    tracing.shutdown(app)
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
