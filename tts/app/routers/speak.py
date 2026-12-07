from fastapi import APIRouter, Request, Response

from ..schemas import SpeakRequest

router = APIRouter()


@router.post("/speak")
async def speak(req: SpeakRequest, request: Request):
    audio = await request.app.state.engine.speak(req.text)
    return Response(audio, media_type="audio/wav")
