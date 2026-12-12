import asyncio
import hashlib
import io
import logging
import os
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .observability import TTS_CACHE_EVENTS, TTS_RTF, TTS_TTFA

log = logging.getLogger("api")

# Backends that are implemented and safe to select at startup.
SUPPORTED_BACKENDS = frozenset({"stub", "edge", "tinyvoca"})

# Local model backends share one CPU/GPU, so they run one at a time. Network
# backends are bounded by their own timeout instead of a global lock.
LOCAL_BACKENDS = frozenset({"tinyvoca"})

EDGE_TIMEOUT_SECONDS = 15.0
MAX_CACHE_FILES = 256

AUDIO_EXT = {"stub": ".wav", "edge": ".mp3", "tinyvoca": ".wav"}
AUDIO_MEDIA_TYPE = {
    "stub": "audio/wav",
    "edge": "audio/mpeg",
    "tinyvoca": "audio/wav",
}

local_lock = asyncio.Semaphore(1)

# Loaded once by load_model(); None until then.
_tinyvoca: dict[str, object] = {"module": None, "model": None}


@dataclass(frozen=True)
class Speech:
    data: bytes
    media_type: str
    cached: bool
    ttfa_s: float | None = None
    rtf: float | None = None


def media_type(settings: Settings) -> str:
    return AUDIO_MEDIA_TYPE.get(settings.TTS_BACKEND, "audio/wav")


def voice_for(settings: Settings) -> str:
    if settings.TTS_BACKEND == "tinyvoca":
        return settings.TINYVOCA_VOICE
    return settings.TTS_VOICE


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


def _cache_path(settings: Settings, text: str) -> Path:
    # The voice changes the audio, so it must be part of the key. Normalizing
    # whitespace lets "hello  world" and " hello world\n" share one entry.
    key = hashlib.sha256(
        f"{settings.TTS_BACKEND}:{voice_for(settings)}:{_normalize_text(text)}".encode()
    ).hexdigest()
    ext = AUDIO_EXT.get(settings.TTS_BACKEND, ".wav")
    return Path(settings.TTS_CACHE_DIR) / f"{key}{ext}"


def _read_cached(path: Path, settings: Settings) -> Speech | None:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    # LRU instead of FIFO: pruning sorts by mtime, so a hit must look fresh.
    try:
        os.utime(path)
    except FileNotFoundError:
        pass
    TTS_CACHE_EVENTS.labels(result="hit").inc()
    return Speech(data, media_type(settings), cached=True)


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


def _wav_duration_seconds(data: bytes) -> float | None:
    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
    except (wave.Error, EOFError):
        return None
    if rate <= 0:
        return None
    return frames / float(rate)


async def _edge_tts(text: str, settings: Settings) -> tuple[bytes, float | None]:
    # Imported lazily so the offline backends work without the optional dependency.
    from edge_tts import Communicate

    start = time.perf_counter()
    ttfa_s = None
    audio = bytearray()
    async for chunk in Communicate(text, settings.TTS_VOICE).stream():
        if chunk["type"] == "audio":
            if ttfa_s is None:
                ttfa_s = time.perf_counter() - start
            audio.extend(chunk["data"])
    if not audio:
        raise RuntimeError("edge-tts returned no audio")
    return bytes(audio), ttfa_s


def _load_tinyvoca(settings: Settings) -> None:
    """Load the offline Egyptian model once at startup.

    Raises RuntimeError (fail fast) when the checkpoint, front end data or the
    arz espeak build is missing, instead of failing every /speak at runtime.
    """
    model_dir = Path(settings.TINYVOCA_MODEL_DIR)
    checkpoint = model_dir / "tiny-voca-neural-egyptian-code-switching.pt"
    phonemizer_data = model_dir / "phonemizer"

    if not checkpoint.is_file():
        raise RuntimeError(f"tinyvoca checkpoint not found: {checkpoint}")
    if not (phonemizer_data / "g2p.json").is_file():
        raise RuntimeError(f"tinyvoca phonemizer data not found: {phonemizer_data}")

    os.environ.setdefault("ARZ_ESPEAK_ROOT", str(model_dir / "espeak-arz" / "build"))
    os.environ.setdefault("DIZIONE_DATA", str(phonemizer_data))

    code_dir = str(model_dir / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)

    import torch

    torch.set_num_threads(max(1, settings.TINYVOCA_THREADS))

    import tiny_voca_neural as tvn
    from arz_frontend.phonemize import verify_arz_voice

    verify_arz_voice()
    _tinyvoca["module"] = tvn
    _tinyvoca["model"] = tvn.load(str(checkpoint))
    log.info(
        "tinyvoca loaded from %s (voice=%s, threads=%d)",
        checkpoint,
        settings.TINYVOCA_VOICE,
        settings.TINYVOCA_THREADS,
    )


def _tinyvoca_wav(text: str, settings: Settings) -> bytes:
    module = _tinyvoca["module"]
    model = _tinyvoca["model"]
    if module is None or model is None:
        raise RuntimeError("tinyvoca model is not loaded")

    samples = module.speak(model, text, settings.TINYVOCA_VOICE)
    sr = int(getattr(model.config, "sample_rate", 24000))

    # float32 [-1, 1] -> 16-bit PCM without needing libsndfile.
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sr)
        wav_file.writeframes(pcm.tobytes())
    return buf.getvalue()


async def _generate(
    text: str, settings: Settings
) -> tuple[bytes, float | None, float | None]:
    start = time.perf_counter()
    if settings.TTS_BACKEND == "stub":
        audio = _silence_wav()
        elapsed = time.perf_counter() - start
        duration = _wav_duration_seconds(audio)
        rtf = (elapsed / duration) if duration else None
        return audio, elapsed, rtf
    if settings.TTS_BACKEND == "edge":
        # A stalled connection must not pin the request (and the endpoint) open.
        audio, ttfa_s = await asyncio.wait_for(
            _edge_tts(text, settings), timeout=EDGE_TIMEOUT_SECONDS
        )
        # Edge returns MP3; audio duration is not parsed here.
        return audio, ttfa_s, None
    if settings.TTS_BACKEND == "tinyvoca":
        # CPU-bound: keep the event loop free.
        audio = await asyncio.to_thread(_tinyvoca_wav, text, settings)
        elapsed = time.perf_counter() - start
        duration = _wav_duration_seconds(audio)
        rtf = (elapsed / duration) if duration else None
        return audio, elapsed, rtf
    raise ValueError(f"unknown TTS_BACKEND: {settings.TTS_BACKEND}")


async def load_model(settings: Settings) -> None:
    """Validate configuration at startup instead of failing inside /speak."""
    if settings.TTS_BACKEND not in SUPPORTED_BACKENDS:
        supported = ", ".join(sorted(SUPPORTED_BACKENDS))
        raise RuntimeError(
            f"unsupported TTS_BACKEND {settings.TTS_BACKEND!r}; supported: {supported}"
        )
    Path(settings.TTS_CACHE_DIR).mkdir(parents=True, exist_ok=True)
    if settings.TTS_BACKEND == "tinyvoca":
        await asyncio.to_thread(_load_tinyvoca, settings)


def _record_metrics(settings: Settings, speech: Speech) -> Speech:
    cache = "hit" if speech.cached else "miss"
    if speech.ttfa_s is not None:
        TTS_TTFA.labels(settings.TTS_BACKEND, cache).observe(speech.ttfa_s)
    if speech.rtf is not None:
        TTS_RTF.labels(settings.TTS_BACKEND).observe(speech.rtf)
    return speech


async def _render(path: Path, settings: Settings, text: str) -> Speech:
    cached = _read_cached(path, settings)
    if cached is not None:
        return _record_metrics(settings, cached)

    TTS_CACHE_EVENTS.labels(result="miss").inc()
    audio, ttfa_s, rtf = await _generate(text, settings)
    _write_atomic(path, audio)
    _prune_cache(path.parent, settings.TTS_CACHE_MAX_FILES)
    return _record_metrics(
        settings,
        Speech(audio, media_type(settings), cached=False, ttfa_s=ttfa_s, rtf=rtf),
    )


async def synthesize(settings: Settings, text: str) -> Speech:
    start = time.perf_counter()
    path = _cache_path(settings, text)
    cached = _read_cached(path, settings)
    if cached is not None:
        ttfa_s = time.perf_counter() - start
        return _record_metrics(
            settings,
            Speech(cached.data, cached.media_type, cached=True, ttfa_s=ttfa_s),
        )

    if settings.TTS_BACKEND in LOCAL_BACKENDS:
        async with local_lock:
            return await _render(path, settings, text)
    return await _render(path, settings, text)
