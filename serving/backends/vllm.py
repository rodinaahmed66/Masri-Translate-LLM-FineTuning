from __future__ import annotations

import json
import logging
import threading
import time
from typing import Iterator, Sequence

import httpx

from serving.backends.base import BackendNotReadyError, StreamChunk
from serving.config import ServeSettings
from serving.schemas import Usage

logger = logging.getLogger(__name__)


class VLLMBackend:
    """Gateway to a vLLM OpenAI-compatible server.

    vLLM owns the GPU and continuous batching. This process only builds the
    translation messages, streams the response, and records TTFT/TPOT.
    """

    def __init__(
        self,
        settings: ServeSettings,
        client: httpx.Client | None = None,
    ):
        self.settings = settings
        self._loaded = False
        self._last_check = 0.0
        self._last_ok = False
        self._lock = threading.Lock()
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(
                connect=10.0,
                read=settings.VLLM_TIMEOUT_S,
                write=30.0,
                pool=10.0,
            )
        )

    @property
    def name(self) -> str:
        return self.settings.VLLM_MODEL or self.settings.MODEL_ID

    @property
    def is_loaded(self) -> bool:
        self._check_health()
        return self._loaded and self._last_ok

    @property
    def device(self) -> str:
        return "vllm"

    @property
    def dtype(self) -> str:
        return "server"

    def load(self) -> None:
        deadline = time.monotonic() + self.settings.VLLM_STARTUP_TIMEOUT_S
        while True:
            if self._check_health(force=True):
                self._loaded = True
                logger.info("vLLM is ready at %s", self.settings.VLLM_BASE_URL)
                return
            if time.monotonic() >= deadline:
                break
            time.sleep(2.0)

        raise BackendNotReadyError(
            f"vLLM did not become ready at {self.settings.VLLM_BASE_URL} "
            f"within {self.settings.VLLM_STARTUP_TIMEOUT_S:.0f}s"
        )

    def warmup(self) -> None:
        if not self._loaded:
            return
        try:
            list(
                self.stream(
                    [
                        {
                            "role": "user",
                            "content": (
                                "Translate the following English text into "
                                "Egyptian Arabic\n\nhello"
                            ),
                        }
                    ],
                    max_new_tokens=4,
                    temperature=0.0,
                )
            )
        except Exception:
            logger.exception("vLLM warmup failed; serving continues")

    def close(self) -> None:
        self._client.close()

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[StreamChunk]:
        if not self._loaded:
            self.load()

        payload = {
            "model": self.name,
            "messages": list(messages),
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        url = f"{self.settings.VLLM_BASE_URL.rstrip('/')}/v1/chat/completions"
        start = time.perf_counter()
        first: float | None = None
        last: float | None = None
        parts: list[str] = []
        usage_obj: dict | None = None

        try:
            with self._client.stream(
                "POST", url, json=payload, headers=self._headers()
            ) as response:
                if response.status_code != 200:
                    body = response.read().decode("utf-8", errors="replace")[:500]
                    raise BackendNotReadyError(
                        f"vLLM returned HTTP {response.status_code}: {body}"
                    )

                for raw_line in response.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if not raw_line:
                        continue
                    line = (
                        raw_line.decode("utf-8")
                        if isinstance(raw_line, bytes)
                        else raw_line
                    )
                    if not line.startswith("data: "):
                        continue
                    data = line[len("data: ") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    if event.get("usage"):
                        usage_obj = event["usage"]

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content")
                    if not delta:
                        continue

                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    parts.append(delta)
                    yield StreamChunk(text=delta)
        except httpx.HTTPError as exc:
            raise BackendNotReadyError(f"vLLM request failed: {exc}") from exc

        total_ms = (time.perf_counter() - start) * 1000
        prompt_tokens = int(usage_obj.get("prompt_tokens", 0)) if usage_obj else 0
        completion_tokens = (
            int(usage_obj.get("completion_tokens", 0)) if usage_obj else 0
        )
        if completion_tokens <= 0:
            completion_tokens = len(parts)

        ttft_ms = (first - start) * 1000 if first is not None else None
        tpot_ms = 0.0
        if first is not None and last is not None and completion_tokens > 1:
            tpot_ms = (last - first) * 1000 / (completion_tokens - 1)
        tokens_per_second = None
        if first is not None and last is not None and last > first:
            tokens_per_second = completion_tokens / (last - first)

        yield StreamChunk(
            done=True,
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                tokens_per_second=tokens_per_second,
                total_ms=total_ms,
            ),
        )

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.VLLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.settings.VLLM_API_KEY}"
        return headers

    def _check_health(self, force: bool = False) -> bool:
        now = time.monotonic()
        with self._lock:
            if (
                not force
                and self._last_check > 0
                and now - self._last_check < self.settings.VLLM_HEALTH_CACHE_S
            ):
                return self._last_ok

            url = (
                f"{self.settings.VLLM_BASE_URL.rstrip('/')}"
                f"{self.settings.VLLM_HEALTH_PATH}"
            )
            try:
                response = self._client.get(url, headers=self._headers(), timeout=2.0)
                ok = response.status_code == 200
            except httpx.HTTPError:
                ok = False

            self._last_check = now
            self._last_ok = ok
            return ok
