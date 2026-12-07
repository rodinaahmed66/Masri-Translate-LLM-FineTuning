import httpx

from .config import Settings
from .prompts import build_messages


async def translate(client: httpx.AsyncClient, s: Settings, text: str, direction: str) -> str:
    payload = {
        "model": s.LLM_MODEL,
        "messages": build_messages(text, direction),
        "temperature": 0,
        "max_tokens": s.MAX_NEW_TOKENS,
        "repetition_penalty": s.REPETITION_PENALTY,
    }
    r = await client.post(s.LLM_URL, json=payload, timeout=s.LLM_TIMEOUT)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()
