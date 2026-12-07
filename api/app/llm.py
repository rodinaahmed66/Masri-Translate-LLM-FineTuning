import json
from collections.abc import AsyncIterator

import httpx

from .config import Settings
from .prompts import build_messages
from .schemas import Direction


async def stream_translate(
    client: httpx.AsyncClient,
    s: Settings,
    text: str,
    direction: Direction,
) -> AsyncIterator[str]:
    """Yield translation text as vLLM streams it."""
    payload = {
        "model": s.LLM_MODEL,
        "messages": build_messages(text, direction),
        "temperature": 0,
        "max_tokens": s.MAX_NEW_TOKENS,
        "repetition_penalty": s.REPETITION_PENALTY,  # vLLM extra sampling param
        "stream": True,
    }

    async with client.stream(
        "POST", s.LLM_URL, json=payload, timeout=s.LLM_TIMEOUT
    ) as response:
        response.raise_for_status()

        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue

            data = line[6:].strip()
            if data == "[DONE]":
                break

            try:
                delta = json.loads(data)["choices"][0]["delta"].get("content")
            except (KeyError, IndexError, TypeError, ValueError):
                continue  # ignore keep-alive and malformed chunks

            if delta:
                yield delta
