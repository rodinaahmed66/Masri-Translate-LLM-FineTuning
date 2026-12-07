import hashlib
import io
from pathlib import Path


class NamaaBackend:
    name = "namaa"

    def __init__(self, ref_audio: str):
        self.ref_audio = ref_audio
        self.voice_id = self._voice_id(ref_audio)
        self.model = None

    def load(self) -> None:
        # TODO: copy loading code from
        # https://huggingface.co/NAMAA-Space/NAMAA-Egyptian-TTS
        # (ChatterboxMultilingualTTS.from_pretrained, then load NAMAA safetensors
        # into model.t3). Keep device="cpu": the GPU belongs to vLLM.
        raise NotImplementedError("wire the NAMAA loading code from the model card")

    def generate(self, text: str) -> bytes:
        if self.model is None:
            raise RuntimeError("TTS model is not loaded")

        import torchaudio as ta

        wav = self.model.generate(text, language_id="ar", audio_prompt_path=self.ref_audio)
        buf = io.BytesIO()
        ta.save(buf, wav, self.model.sr, format="wav")
        return buf.getvalue()

    @staticmethod
    def _voice_id(ref_audio: str) -> str:
        path = Path(ref_audio)
        if path.is_file():
            data = path.read_bytes()
        else:
            data = ref_audio.encode()
        return hashlib.sha256(data).hexdigest()[:12]
