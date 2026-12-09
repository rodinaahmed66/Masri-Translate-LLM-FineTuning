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


def _cache_path(settings: Settings, text: str) -> Path:
    cache_dir = Path(settings.TTS_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{settings.TTS_BACKEND}:{text}".encode()).hexdigest()
    return cache_dir / f"{key}.wav"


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
        (p for p in cache_dir.glob("*.wav") if p.is_file()),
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
        _write_atomic(path, audio)
        _prune_cache(
            path.parent, getattr(settings, "TTS_CACHE_MAX_FILES", MAX_CACHE_FILES)
        )
        return audio
