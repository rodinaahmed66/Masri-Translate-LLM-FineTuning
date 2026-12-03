from __future__ import annotations

import threading
import time
from typing import Iterator, Sequence

from serving.backends.base import StreamChunk
from serving.prompts import INSTR_AR2EN, INSTR_EN2AR
from serving.schemas import Usage


class FakeTranslator:
    """Deterministic backend for tests and no-GPU local development."""

    def __init__(self, delay: float = 0.0):
        self._loaded = False
        self._delay = delay

    @property
    def name(self) -> str:
        return "fake"

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def dtype(self) -> str:
        return "float32"

    def load(self) -> None:
        self._loaded = True

    def warmup(self) -> None:
        return None

    def close(self) -> None:
        self._loaded = False

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        del max_new_tokens, temperature

        content = messages[-1]["content"] if messages else ""
        source_text = content.split("\n\n", 1)[-1] if "\n\n" in content else content
        if content.startswith(INSTR_EN2AR):
            target = "ar"
        elif content.startswith(INSTR_AR2EN):
            target = "en"
        else:
            target = "?"

        output = f"[{target}] {source_text}".strip()
        words = output.split(" ")
        start = time.perf_counter()
        first: float | None = None
        emitted = 0

        for index, word in enumerate(words):
            if cancel_event is not None and cancel_event.is_set():
                break
            if self._delay:
                time.sleep(self._delay)
            now = time.perf_counter()
            if first is None:
                first = now
            emitted += 1
            yield StreamChunk(text=("" if index == 0 else " ") + word)

        total_ms = (time.perf_counter() - start) * 1000
        ttft_ms = (first - start) * 1000 if first is not None else None
        tpot_ms = (
            (total_ms - ttft_ms) / (emitted - 1)
            if ttft_ms is not None and emitted > 1
            else 0.0
        )
        yield StreamChunk(
            done=True,
            usage=Usage(
                prompt_tokens=len(source_text.split()),
                completion_tokens=emitted,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                tokens_per_second=(
                    emitted / (total_ms / 1000) if emitted and total_ms > 0 else None
                ),
                total_ms=total_ms,
            ),
        )
