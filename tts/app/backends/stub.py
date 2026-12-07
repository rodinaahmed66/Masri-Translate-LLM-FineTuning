import io
import wave


class StubBackend:
    name = "stub"
    voice_id = "stub"

    def load(self) -> None:
        return None

    def generate(self, text: str) -> bytes:
        return _silence_wav()


def _silence_wav(seconds: float = 1.0, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(b"\x00\x00" * int(sr * seconds))
    return buf.getvalue()
