import asyncio

from .backends.base import TTSBackend
from .cache import AudioCache


class TTSEngine:
    def __init__(self, backend: TTSBackend, cache: AudioCache):
        self.backend = backend
        self.cache = cache
        self.lock = asyncio.Semaphore(1)
        self.ready = False

    def load(self) -> None:
        self.cache.ensure_dir()
        self.backend.load()
        self.ready = True

    async def speak(self, text: str) -> bytes:
        cached = await self.cache.get(text)
        if cached is not None:
            return cached

        async with self.lock:
            cached = await self.cache.get(text)
            if cached is not None:
                return cached

            audio = await asyncio.to_thread(self.backend.generate, text)
            await self.cache.put(text, audio)
            return audio
