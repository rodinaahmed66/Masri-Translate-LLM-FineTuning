import json
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from serving.client import VLLMClient, VLLMError
from serving.config import Settings, get_settings
from serving.prompt import build_messages
from serving.schemas import TranslateRequest, TranslateResponse

router = APIRouter()


def check_key(request: Request):
    key = request.app.state.settings.API_KEY
    if key and request.headers.get("authorization") != f"Bearer {key}":
        raise HTTPException(401, "Invalid or missing API key")


@router.get("/health")
async def health(request: Request):
    vllm: VLLMClient = request.app.state.vllm
    ok = await vllm.healthy()
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ok" if ok else "not_ready",
            "model": vllm.settings.SERVED_MODEL_NAME,
        },
    )


@router.post("/v1/translate", dependencies=[Depends(check_key)])
async def translate(body: TranslateRequest, request: Request):
    settings = request.app.state.settings
    if len(body.text) > settings.MAX_INPUT_CHARS:
        raise HTTPException(413, f"text exceeds {settings.MAX_INPUT_CHARS} characters")

    try:
        source_lang, messages = build_messages(
            body.text, body.source_lang, body.target_lang
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    max_tokens = min(
        body.max_new_tokens or settings.MAX_NEW_TOKENS, settings.MAX_NEW_TOKENS
    )
    vllm: VLLMClient = request.app.state.vllm

    if body.stream:
        return StreamingResponse(
            events(vllm, messages, max_tokens),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )

    try:
        translation, usage = await vllm.translate(messages, max_tokens)
    except VLLMError as exc:
        raise HTTPException(502, str(exc)) from exc

    return TranslateResponse(
        translation=translation,
        source_lang=source_lang,
        target_lang=body.target_lang,
        model=settings.SERVED_MODEL_NAME,
        prompt_tokens=usage.get("prompt_tokens", 0),
        completion_tokens=usage.get("completion_tokens", 0),
    )


async def events(vllm: VLLMClient, messages, max_tokens: int):
    try:
        async for token in vllm.stream(messages, max_tokens):
            yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
    except VLLMError as exc:
        yield f"data: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if app.state.vllm is None:
        app.state.vllm = VLLMClient(app.state.settings)
    yield
    await app.state.vllm.close()


def create_app(
    settings: Settings | None = None, vllm: VLLMClient | None = None
) -> FastAPI:
    app = FastAPI(title="Masri Translate", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings or get_settings()
    app.state.vllm = vllm
    app.include_router(router)
    return app


app = create_app()
