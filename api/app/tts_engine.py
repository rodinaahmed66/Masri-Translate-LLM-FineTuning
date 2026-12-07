import asyncio
import hashlib
import io
import os
import wave
from pathlib import Path

from .config import Settings

_lock = asyncio.Semaphore(1)


def _cache_path(settings: Settings, text: str) -> Path:
    cache_dir = Path(settings.TTS_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{settings.TTS_BACKEND}:{text}".encode()).hexdigest()
    return cache_dir / f"{key}.wav"


def _silence_wav(seconds: float = 1.0, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


def _generate(text: str, settings: Settings) -> bytes:
    if settings.TTS_BACKEND == "stub":
        return _silence_wav()
    if settings.TTS_BACKEND == "namaa":
        # TODO: wire NAMAA model loading/generation.
        raise NotImplementedError("wire the NAMAA loading code from the model card")
    raise ValueError(f"unknown TTS_BACKEND: {settings.TTS_BACKEND}")


async def load_model(settings: Settings) -> None:
    Path(settings.TTS_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    if settings.TTS_BACKEND == "namaa":
        # TODO: load the real TTS model once and keep it in memory.
        raise NotImplementedError("wire the NAMAA loading code from the model card")


async def synthesize(settings: Settings, text: str) -> bytes:
    path = _cache_path(settings, text)
    if path.exists():
        return path.read_bytes()

    async with _lock:
        if path.exists():
            return path.read_bytes()

        audio = await asyncio.to_thread(_generate, text, settings)
        path.write_bytes(audio)
        return audio
