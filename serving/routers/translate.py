import asyncio
import json
import logging
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from serving.backends.base import (
    PromptTooLongError,
    StreamChunk,
    TranslatorBackend,
    collect_stream,
)
from serving.config import ServeSettings
from serving.prompts import PROMPT_VERSION, build_messages, resolve_direction
from serving.schemas import TranslateRequest, TranslateResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1", tags=["translate"])

_END = object()


def _next_or_end(iterator) -> StreamChunk | object:
    try:
        return next(iterator)
    except StopIteration:
        return _END


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _backend(request: Request) -> TranslatorBackend:
    return request.app.state.translator


def _settings(request: Request) -> ServeSettings:
    return request.app.state.settings


@router.post("/translate", response_model=None)
async def translate(
    payload: TranslateRequest,
    request: Request,
    backend: TranslatorBackend = Depends(_backend),
    settings: ServeSettings = Depends(_settings),
) -> TranslateResponse | StreamingResponse:
    request_id = getattr(request.state, "request_id", "unknown")

    if len(payload.text) > settings.MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"text exceeds the {settings.MAX_INPUT_CHARS} character limit",
        )

    try:
        source_lang, target_lang = resolve_direction(
            payload.text, payload.source_lang, payload.target_lang
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    messages = build_messages(payload.text, source_lang, target_lang)
    max_new_tokens = min(payload.max_new_tokens, settings.MAX_NEW_TOKENS)
    temperature = payload.temperature

    if payload.stream:
        cancel_event = threading.Event()
        parts: list[str] = []
        iterator = backend.stream(
            messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        )

        async def event_stream():
            try:
                while True:
                    chunk = await asyncio.to_thread(_next_or_end, iterator)
                    if chunk is _END:
                        break
                    if chunk.text:
                        parts.append(chunk.text)
                        yield _sse({"type": "token", "token": chunk.text})
                    if chunk.done:
                        yield _sse(
                            {
                                "type": "done",
                                "request_id": request_id,
                                "translation": "".join(parts),
                                "source_lang": source_lang,
                                "target_lang": target_lang,
                                "model": backend.name,
                                "model_revision": settings.MODEL_REVISION,
                                "prompt_version": PROMPT_VERSION,
                                "usage": (
                                    chunk.usage.model_dump()
                                    if chunk.usage is not None
                                    else None
                                ),
                            }
                        )
                        break
            except Exception:
                logger.exception(
                    "streaming translation failed request_id=%s", request_id
                )
                yield _sse(
                    {
                        "type": "error",
                        "request_id": request_id,
                        "detail": "generation failed",
                    }
                )
            finally:
                cancel_event.set()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    try:
        result = await run_in_threadpool(
            collect_stream,
            backend.stream(
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            ),
        )
    except PromptTooLongError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return TranslateResponse(
        request_id=request_id,
        translation=result.text,
        source_lang=source_lang,
        target_lang=target_lang,
        model=backend.name,
        model_revision=settings.MODEL_REVISION,
        prompt_version=PROMPT_VERSION,
        usage=result.usage,
    )
