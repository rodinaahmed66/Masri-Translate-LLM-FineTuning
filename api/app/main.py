import logging
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from .errors import UpstreamError, upstream_error_handler
from .routers import health, speak, translate, translate_speak
from . import tracing

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

UI_DIR = os.getenv("UI_DIR", "")


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.http = httpx.AsyncClient(
            timeout=None,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        yield
        await app.state.http.aclose()
        tracing.flush()

    app = FastAPI(title="Masri Translate API", version="1.0.0", lifespan=lifespan)
    app.add_exception_handler(UpstreamError, upstream_error_handler)
    Instrumentator().instrument(app).expose(app, include_in_schema=False)

    app.include_router(health.router)
    app.include_router(translate.router)
    app.include_router(speak.router)
    app.include_router(translate_speak.router)

    has_ui = bool(UI_DIR) and os.path.isdir(UI_DIR)
    if has_ui:
        app.mount("/ui", StaticFiles(directory=UI_DIR, html=True), name="ui")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/ui/" if has_ui else "/docs")

    return app


app = create_app()
