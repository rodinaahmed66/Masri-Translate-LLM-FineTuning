"""Egyptian Arabic text-to-speech service.

TTS_BACKEND=stub  -> one second of silence, so the stack and tests run without a model.
TTS_BACKEND=namaa -> NAMAA-Space/NAMAA-Egyptian-TTS (Chatterbox Multilingual).
"""

import asyncio
import hashlib
import io
import logging
import os
import wave
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tts")

# An empty HF_TOKEN makes huggingface_hub send "Authorization: Bearer " and
# crash at startup. Treat an empty value as unset.
if not os.getenv("HF_TOKEN"):
    os.environ.pop("HF_TOKEN", None)

BACKEND = os.getenv("TTS_BACKEND", "stub").lower()
DEVICE = os.getenv("TTS_DEVICE", "cpu")
MODEL_ID = os.getenv("NAMAA_MODEL_ID", "NAMAA-Space/NAMAA-Egyptian-TTS")
REF_AUDIO = os.getenv("TTS_REF_AUDIO", "")
CACHE_DIR = os.getenv("TTS_CACHE_DIR", "/tmp/tts_cache")
SAMPLE_RATE = 24000

if BACKEND not in {"stub", "namaa"}:
    raise ValueError(f"TTS_BACKEND must be 'stub' or 'namaa', got {BACKEND!r}")

os.makedirs(CACHE_DIR, exist_ok=True)

# Chatterbox is not safe for concurrent calls on one model instance.
lock = asyncio.Semaphore(1)
model = None


def silence_wav(seconds: float = 1.0) -> bytes:
    """Return a valid mono WAV file filled with silence."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(b"\x00\x00" * int(SAMPLE_RATE * seconds))
    return buf.getvalue()


def load_namaa():
    """Load the NAMAA checkpoint into a Chatterbox Multilingual model."""
    from chatterbox import mtl_tts
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    ckpt_dir = snapshot_download(repo_id=MODEL_ID, revision="main")
    tts_model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=DEVICE)
    state = load_file(f"{ckpt_dir}/t3_mtl23ls_v2.safetensors", device=DEVICE)
    tts_model.t3.load_state_dict(state)
    tts_model.t3.to(DEVICE).eval()
    return tts_model


def generate_namaa(text: str) -> bytes:
    """Generate Egyptian Arabic speech and return it as WAV bytes."""
    import torchaudio

    options = {"language_id": "ar"}
    if REF_AUDIO:
        options["audio_prompt_path"] = REF_AUDIO
    wav = model.generate(text, **options)

    buf = io.BytesIO()
    torchaudio.save(buf, wav, model.sr, format="wav")
    return buf.getvalue()


def synthesize_blocking(text: str) -> bytes:
    if BACKEND == "stub":
        return silence_wav()
    return generate_namaa(text)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global model
    if BACKEND == "namaa":
        log.info("loading %s on %s", MODEL_ID, DEVICE)
        model = load_namaa()
    yield


app = FastAPI(title="Masri TTS", version="1.0.0", lifespan=lifespan)


class SynthesizeRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok", "backend": BACKEND, "device": DEVICE}


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "text is empty")

    key = hashlib.sha256(f"{BACKEND}:{REF_AUDIO}:{text}".encode()).hexdigest()
    path = os.path.join(CACHE_DIR, f"{key}.wav")

    if not os.path.exists(path):
        async with lock:
            if not os.path.exists(path):
                audio = await asyncio.to_thread(synthesize_blocking, text)
                with open(path, "wb") as f:
                    f.write(audio)

    with open(path, "rb") as f:
        return Response(f.read(), media_type="audio/wav")
