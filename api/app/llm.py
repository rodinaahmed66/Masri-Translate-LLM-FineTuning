import httpx

from .config import Settings
from .errors import UpstreamError
from .prompts import build_messages
from .schemas import Direction


async def translate(
    client: httpx.AsyncClient,
    s: Settings,
    text: str,
    direction: Direction,
) -> str:
    payload = {
        "model": s.LLM_MODEL,
        "messages": build_messages(text, direction),
        "temperature": 0,
        "max_tokens": s.MAX_NEW_TOKENS,
        "repetition_penalty": s.REPETITION_PENALTY,  # vLLM extra sampling param
    }
    response = await client.post(s.LLM_URL, json=payload, timeout=s.LLM_TIMEOUT)
    response.raise_for_status()

    try:
        return response.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise UpstreamError("llm", "invalid response from translation backend") from exc
