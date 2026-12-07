from ..config import Settings
from .namaa import NamaaBackend
from .stub import StubBackend

BACKENDS = {
    "stub": StubBackend,
    "namaa": NamaaBackend,
}


def get_backend(settings: Settings):
    if settings.TTS_BACKEND == "stub":
        return StubBackend()
    if settings.TTS_BACKEND == "namaa":
        return NamaaBackend(settings.TTS_REF_AUDIO)
    raise ValueError(f"unknown TTS_BACKEND: {settings.TTS_BACKEND}")
