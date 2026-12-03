import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from serving import __version__
from serving.backends.base import TranslatorBackend
from serving.config import ServeSettings, get_serve_settings

logger = logging.getLogger(__name__)


def build_backend(settings: ServeSettings) -> TranslatorBackend:
    if settings.SERVE_BACKEND == "fake":
        from serving.backends.fake import FakeTranslator

        return FakeTranslator()
    if settings.SERVE_BACKEND == "hf":
        from serving.backends.hf_translator import HFTranslator

        return HFTranslator(settings)
    if settings.SERVE_BACKEND == "vllm":
        from serving.backends.vllm import VLLMBackend

        return VLLMBackend(settings)
    raise ValueError(f"unknown SERVE_BACKEND: {settings.SERVE_BACKEND}")


def create_app(
    settings: ServeSettings | None = None,
    backend: TranslatorBackend | None = None,
) -> FastAPI:
    settings = settings or get_serve_settings()
    backend = backend or build_backend(settings)
    logging.getLogger("serving").setLevel(settings.LOG_LEVEL.upper())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.PRELOAD:
            await run_in_threadpool(backend.load)
            if settings.WARMUP:
                await run_in_threadpool(backend.warmup)
        yield
        await run_in_threadpool(backend.close)

    app = FastAPI(
        title="Masri Translate API",
        description="English <-> Egyptian Arabic translation service.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.translator = backend
    app.state.started_at = time.time()

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        raw_id = request.headers.get("X-Request-ID", "")
        request_id = (
            "".join(char for char in raw_id if char.isalnum() or char in "-_")[:64]
            or uuid.uuid4().hex
        )
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = (
            f"{(time.perf_counter() - started) * 1000:.1f}"
        )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = create_app()
