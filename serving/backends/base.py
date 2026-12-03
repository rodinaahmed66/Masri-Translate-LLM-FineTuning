from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Iterator, Protocol, Sequence

from serving.schemas import Usage


class PromptTooLongError(ValueError):
    """The prompt plus requested output does not fit the context window."""


class BackendNotReadyError(RuntimeError):
    """Generation was attempted before the backend finished loading."""


@dataclass
class StreamChunk:
    text: str = ""
    done: bool = False
    usage: Usage | None = None


@dataclass
class GenerationResult:
    text: str
    usage: Usage


class TranslatorBackend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def is_loaded(self) -> bool: ...

    @property
    def device(self) -> str: ...

    @property
    def dtype(self) -> str: ...

    def load(self) -> None: ...

    def warmup(self) -> None: ...

    def close(self) -> None: ...

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamChunk]: ...


def collect_stream(chunks: Iterator[StreamChunk]) -> GenerationResult:
    """Consume a stream and return the complete text plus final usage."""

    parts: list[str] = []
    usage: Usage | None = None
    for chunk in chunks:
        if chunk.text:
            parts.append(chunk.text)
        if chunk.done:
            usage = chunk.usage
    return GenerationResult(text="".join(parts), usage=usage or Usage())
