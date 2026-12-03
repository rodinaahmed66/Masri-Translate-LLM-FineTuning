import json
from collections.abc import AsyncIterator

import httpx

from serving.config import Settings


class VLLMError(Exception):
    pass


class VLLMClient:
    """Thin async client for the vLLM OpenAI-compatible server."""

    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None):
        self.settings = settings
        self.http = http or httpx.AsyncClient(
            base_url=settings.VLLM_BASE_URL.rstrip("/"),
            timeout=settings.VLLM_TIMEOUT,
            headers=self._headers(settings),
        )

    @staticmethod
    def _headers(settings: Settings) -> dict[str, str]:
        if settings.VLLM_API_KEY:
            return {"Authorization": f"Bearer {settings.VLLM_API_KEY}"}
        return {}

    async def close(self):
        await self.http.aclose()

    async def healthy(self) -> bool:
        try:
            return (await self.http.get("/health")).status_code == 200
        except httpx.HTTPError:
            return False

    def _payload(self, messages, max_tokens: int, stream: bool) -> dict:
        return {
            "model": self.settings.SERVED_MODEL_NAME,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": stream,
        }

    async def translate(self, messages, max_tokens: int) -> tuple[str, dict]:
        try:
            response = await self.http.post(
                "/v1/chat/completions",
                json=self._payload(messages, max_tokens, False),
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise VLLMError(f"vLLM request failed: {exc}") from exc

        data = response.json()
        return data["choices"][0]["message"]["content"].strip(), data.get("usage", {})

    async def stream(self, messages, max_tokens: int) -> AsyncIterator[str]:
        try:
            async with self.http.stream(
                "POST",
                "/v1/chat/completions",
                json=self._payload(messages, max_tokens, True),
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        return
                    choices = json.loads(data).get("choices") or []
                    if choices and (token := choices[0]["delta"].get("content")):
                        yield token
        except httpx.HTTPError as exc:
            raise VLLMError(f"vLLM request failed: {exc}") from exc
