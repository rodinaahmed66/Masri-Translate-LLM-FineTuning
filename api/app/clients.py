import json
import re
import time
from dataclasses import dataclass, field

import httpx

from .config import Settings

INSTRUCTIONS = {
    "en2ar": "Translate the following English text into Egyptian Arabic",
    "ar2en": "Translate the following Egyptian Arabic text into English",
}

WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


@dataclass
class Translation:
    text: str
    ttft_s: float
    token_gaps: list[float] = field(default_factory=list)
    tokens: int = 0


def build_messages(text: str, direction: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": f"{INSTRUCTIONS[direction]}\n{normalize(text)}",
        }
    ]


async def translate(
    client: httpx.AsyncClient, settings: Settings, text: str, direction: str
) -> Translation:
    payload = {
        "model": settings.LLM_MODEL,
        "messages": build_messages(text, direction),
        "temperature": 0,
        "max_tokens": settings.MAX_NEW_TOKENS,
        "repetition_penalty": settings.REPETITION_PENALTY,
        "stream": True,
    }

    start = time.perf_counter()
    first_token_at = None
    last_token_at = None
    parts: list[str] = []
    gaps: list[float] = []

    async with client.stream(
        "POST", settings.LLM_URL, json=payload, timeout=settings.LLM_TIMEOUT
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue

            data = line[5:].strip()
            if data == "[DONE]":
                break

            chunk = json.loads(data)
            choices = chunk.get("choices") or []
            if not choices:
                continue

            content = (choices[0].get("delta") or {}).get("content")
            if not content:
                continue

            now = time.perf_counter()
            if first_token_at is None:
                first_token_at = now
            else:
                gaps.append(now - last_token_at)
            last_token_at = now
            parts.append(content)

    ttft = first_token_at - start if first_token_at else 0.0
    return Translation(
        text="".join(parts).strip(),
        ttft_s=ttft,
        token_gaps=gaps,
        tokens=len(parts),
    )
