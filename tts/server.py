"""TTS service. One request at a time (CPU), results cached by text hash.

TTS_BACKEND=stub  -> returns 1 second of silence, so the whole stack, the tests
                     and the load tests run before the real model is wired.
TTS_BACKEND=namaa -> NAMAA-Space/NAMAA-Egyptian-TTS (Chatterbox Multilingual).
"""

import asyncio
import hashlib
import io
import os
import wave

from fastapi import FastAPI
from fastapi.responses import Response
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

BACKEND = os.getenv("TTS_BACKEND", "stub")
REF_AUDIO = os.getenv("TTS_REF_AUDIO", "/app/reference_egyptian.wav")
CACHE_DIR = os.getenv("TTS_CACHE_DIR", "/tmp/tts_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

app = FastAPI(title="TTS service")
Instrumentator().instrument(app).expose(app, include_in_schema=False)
lock = asyncio.Semaphore(1)
_model = None


def _silence_wav(seconds: float = 1.0, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


def load_namaa():
    """TODO: copy the loading code from the model card of
    https://huggingface.co/NAMAA-Space/NAMAA-Egyptian-TTS
    (ChatterboxMultilingualTTS.from_pretrained, then load the NAMAA safetensors
    into model.t3). Keep device="cpu": the GPU belongs to vLLM."""
    raise NotImplementedError("wire the NAMAA loading code from the model card")


def _generate_namaa(text: str) -> bytes:
    import torchaudio as ta

    wav = _model.generate(text, language_id="ar", audio_prompt_path=REF_AUDIO)
    buf = io.BytesIO()
    ta.save(buf, wav, _model.sr, format="wav")
    return buf.getvalue()


@app.on_event("startup")
def startup():
    global _model
    if BACKEND == "namaa":
        _model = load_namaa()


class Req(BaseModel):
    text: str


@app.post("/synthesize")
async def synthesize(r: Req):
    key = hashlib.sha256(f"{BACKEND}:{r.text}".encode()).hexdigest()
    path = os.path.join(CACHE_DIR, f"{key}.wav")
    if not os.path.exists(path):
        async with lock:
            if not os.path.exists(path):
                fn = _silence_wav if BACKEND == "stub" else (lambda: _generate_namaa(r.text))
                audio = await asyncio.to_thread(fn)
                with open(path, "wb") as f:
                    f.write(audio)
    with open(path, "rb") as f:
        return Response(f.read(), media_type="audio/wav")


@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND}
