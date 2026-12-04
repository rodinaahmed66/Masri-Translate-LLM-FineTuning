"""Prompt format. It MUST match what LLaMA-Factory used in training.

LLaMA-Factory (alpaca format) builds the user turn as `instruction + "\\n" + input`,
and the qwen template adds the default Qwen system prompt. vLLM applies the chat
template of the served model, so only the user turn is built here.
Verify against the `prompt` field of one line in
saves/exp10/eval_*/generated_predictions.jsonl.
"""

from .schemas import Direction

INSTRUCTIONS: dict[Direction, str] = {
    "en2ar": "Translate the following English text into Egyptian Arabic",
    "ar2en": "Translate the following Egyptian Arabic text into English",
}


def build_messages(text: str, direction: Direction) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"{INSTRUCTIONS[direction]}\n{text}"}]
