import hashlib
import os
from pathlib import Path

import anyio


class AudioCache:
    def __init__(self, cache_dir: str, backend_name: str, voice_id: str):
        self.cache_dir = Path(cache_dir)
        self.backend_name = backend_name
        self.voice_id = voice_id

    def ensure_dir(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def key(self, text: str) -> str:
        raw = f"{self.backend_name}:{self.voice_id}:{text}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def _path(self, text: str) -> Path:
        return self.cache_dir / f"{self.key(text)}.wav"

    async def get(self, text: str) -> bytes | None:
        path = self._path(text)
        if path.exists():
            return await anyio.Path(path).read_bytes()
        return None

    async def put(self, text: str, audio: bytes) -> None:
        path = self._path(text)
        tmp = path.with_suffix(".tmp")
        await anyio.Path(tmp).write_bytes(audio)
        os.replace(tmp, path)
