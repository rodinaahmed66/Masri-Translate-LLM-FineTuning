from fastapi import APIRouter, Depends, Response
from httpx import AsyncClient

from ..config import Settings, get_settings
from ..deps import enforce_input_length, get_http_client, require_api_key
from ..schemas import SpeakRequest
from ..services import synthesize

router = APIRouter()


@router.post(
    "/speak",
    dependencies=[Depends(require_api_key)],
    responses={200: {"content": {"audio/wav": {}}}},
)
async def speak(
    req: SpeakRequest,
    http: AsyncClient = Depends(get_http_client),
    s: Settings = Depends(get_settings),
) -> Response:
    enforce_input_length(req.text, s)
    return Response(await synthesize(http, s, req.text), media_type="audio/wav")
