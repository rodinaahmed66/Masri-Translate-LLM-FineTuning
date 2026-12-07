import httpx

from .config import Settings


async def synthesize(client: httpx.AsyncClient, s: Settings, text: str) -> bytes:
    r = await client.post(s.TTS_URL, json={"text": text}, timeout=s.TTS_TIMEOUT)
    r.raise_for_status()
    return r.content
