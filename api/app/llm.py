import json
import time
from dataclasses import dataclass, field

import httpx

from .config import Settings
from .prompts import build_messages


@dataclass
class Translation:
    text: str
    ttft_s: float
    token_gaps: list[float] = field(default_factory=list)
    tokens: int = 0


async def translate(client: httpx.AsyncClient, s: Settings, text: str, direction: str) -> Translation:
    payload = {
        "model": s.LLM_MODEL,
        "messages": build_messages(text, direction),
        "temperature": 0,
        "max_tokens": s.MAX_NEW_TOKENS,
        "repetition_penalty": s.REPETITION_PENALTY,
        "stream": True,
    }

    start = time.perf_counter()
    first_token_at = None
    last_token_at = None
    parts: list[str] = []
    gaps: list[float] = []

    async with client.stream("POST", s.LLM_URL, json=payload, timeout=s.LLM_TIMEOUT) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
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
