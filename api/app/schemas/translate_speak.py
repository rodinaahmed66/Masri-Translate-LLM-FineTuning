from .translate import TranslateResponse


class TranslateSpeakResponse(TranslateResponse):
    audio_base64: str  # WAV bytes, base64 (empty for ar2en)
