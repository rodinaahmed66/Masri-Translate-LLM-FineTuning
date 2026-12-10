import asyncio
import hashlib
import io
import os
import tempfile
import wave
from pathlib import Path

from .config import Settings

_lock = asyncio.Semaphore(1)
MAX_CACHE_FILES = 256

AUDIO_EXT = {"stub": ".wav", "edge": ".mp3"}
AUDIO_MEDIA_TYPE = {"stub": "audio/wav", "edge": "audio/mpeg"}


def media_type(settings: Settings) -> str:
    return AUDIO_MEDIA_TYPE.get(settings.TTS_BACKEND, "audio/wav")


def _cache_path(settings: Settings, text: str) -> Path:
    cache_dir = Path(settings.TTS_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{settings.TTS_BACKEND}:{text}".encode()).hexdigest()
    ext = AUDIO_EXT.get(settings.TTS_BACKEND, ".wav")
    return cache_dir / f"{key}{ext}"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _prune_cache(cache_dir: Path, max_files: int) -> None:
    if max_files <= 0:
        return
    files = sorted(
        (
            p
            for p in cache_dir.iterdir()
            if p.is_file() and p.suffix in set(AUDIO_EXT.values())
        ),
        key=lambda p: p.stat().st_mtime,
    )
    extra = len(files) - max_files
    for old in files[: max(0, extra)]:
        try:
            old.unlink()
        except FileNotFoundError:
            pass


def _silence_wav(seconds: float = 1.0, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


async def _edge_tts(text: str, settings: Settings) -> bytes:
    # Imported lazily so the stub backend works without the optional dependency.
    from edge_tts import Communicate

    audio = bytearray()
    async for chunk in Communicate(text, settings.TTS_VOICE).stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    if not audio:
        raise RuntimeError("edge-tts returned no audio")
    return bytes(audio)


async def _generate(text: str, settings: Settings) -> bytes:
    if settings.TTS_BACKEND == "stub":
        return _silence_wav()
    if settings.TTS_BACKEND == "edge":
        return await _edge_tts(text, settings)
    if settings.TTS_BACKEND == "namaa":
        # TODO: wire NAMAA model loading/generation.
        raise NotImplementedError("wire the NAMAA loading code from the model card")
    raise ValueError(f"unknown TTS_BACKEND: {settings.TTS_BACKEND}")


async def load_model(settings: Settings) -> None:
    Path(settings.TTS_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    if settings.TTS_BACKEND == "namaa":
        # TODO: load the real TTS model once and keep it in memory.
        raise NotImplementedError("wire the NAMAA loading code from the model card")


async def synthesize(settings: Settings, text: str) -> tuple[bytes, str]:
    path = _cache_path(settings, text)
    if path.exists():
        return path.read_bytes(), media_type(settings)

    async with _lock:
        if path.exists():
            return path.read_bytes(), media_type(settings)

        audio = await _generate(text, settings)
        _write_atomic(path, audio)
        _prune_cache(
            path.parent, getattr(settings, "TTS_CACHE_MAX_FILES", MAX_CACHE_FILES)
        )
        return audio, media_type(settings)
