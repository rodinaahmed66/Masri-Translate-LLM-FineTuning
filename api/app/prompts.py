"""Prompt format. It must match the format used during training."""

INSTRUCTIONS = {
    "en2ar": "Translate the following English text into Egyptian Arabic",
    "ar2en": "Translate the following Egyptian Arabic text into English",
}


def build_messages(text: str, direction: str) -> list[dict]:
    return [{"role": "user", "content": f"{INSTRUCTIONS[direction]}\n{text}"}]
