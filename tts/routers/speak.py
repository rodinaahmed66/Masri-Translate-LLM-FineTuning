from fastapi import APIRouter, Request, Response
from pydantic import BaseModel

router = APIRouter()


class SpeakRequest(BaseModel):
    text: str


@router.post("/speak")
async def speak(req: SpeakRequest, request: Request):
    audio = await request.app.state.tts.speak(req.text)
    return Response(audio, media_type="audio/wav")
