import asyncio
import hashlib
import io
import os
import wave
from dataclasses import dataclass

import anyio

BACKEND = os.getenv("TTS_BACKEND", "stub")
REF_AUDIO = os.getenv("TTS_REF_AUDIO", "/app/reference_egyptian.wav")
CACHE_DIR = os.getenv("TTS_CACHE_DIR", "/tmp/tts_cache")


@dataclass
class TTSConfig:
    backend: str
    ref_audio: str
    cache_dir: str


def load_config() -> TTSConfig:
    return TTSConfig(backend=BACKEND, ref_audio=REF_AUDIO, cache_dir=CACHE_DIR)


def ensure_cache_dir(config: TTSConfig):
    os.makedirs(config.cache_dir, exist_ok=True)


def load_model(config: TTSConfig):
    """Load the TTS model once at startup.

    Stub returns None. The NAMAA backend is a TODO until the model card code is wired.
    """
    if config.backend == "stub":
        return None
    if config.backend == "namaa":
        # TODO: copy loading code from
        # https://huggingface.co/NAMAA-Space/NAMAA-Egyptian-TTS
        # (ChatterboxMultilingualTTS.from_pretrained, then load NAMAA safetensors
        # into model.t3). Keep device="cpu": the GPU belongs to vLLM.
        raise NotImplementedError("wire the NAMAA loading code from the model card")
    raise ValueError(f"unknown TTS_BACKEND: {config.backend}")


def _silence_wav(seconds: float = 1.0, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()


def _generate_namaa(text: str, model, ref_audio: str) -> bytes:
    import torchaudio as ta

    wav = model.generate(text, language_id="ar", audio_prompt_path=ref_audio)
    buf = io.BytesIO()
    ta.save(buf, wav, model.sr, format="wav")
    return buf.getvalue()


def _cache_path(config: TTSConfig, text: str) -> str:
    key = hashlib.sha256(f"{config.backend}:{text}".encode()).hexdigest()
    return os.path.join(config.cache_dir, f"{key}.wav")


class TTSEngine:
    def __init__(self, config: TTSConfig):
        self.config = config
        self.model = None
        self.lock = asyncio.Semaphore(1)

    def load(self):
        ensure_cache_dir(self.config)
        self.model = load_model(self.config)

    def _generate(self, text: str) -> bytes:
        if self.config.backend == "stub":
            return _silence_wav()
        return _generate_namaa(text, self.model, self.config.ref_audio)

    async def speak(self, text: str) -> bytes:
        path = _cache_path(self.config, text)
        if os.path.exists(path):
            return await anyio.Path(path).read_bytes()

        async with self.lock:
            if os.path.exists(path):
                return await anyio.Path(path).read_bytes()

            audio = await asyncio.to_thread(self._generate, text)
            await anyio.Path(path).write_bytes(audio)
            return audio
