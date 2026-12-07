from typing import Protocol


class TTSBackend(Protocol):
    name: str
    voice_id: str

    def load(self) -> None: ...

    def generate(self, text: str) -> bytes: ...
