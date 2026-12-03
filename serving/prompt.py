import re

AR = re.compile(r"[\u0600-\u06FF]")
LAT = re.compile(r"[A-Za-z]")

INSTR = {
    ("en", "ar"): "Translate the following English text into Egyptian Arabic",
    ("ar", "en"): "Translate the following Egyptian Arabic text into English",
}


def detect_language(text: str) -> str:
    arabic = len(AR.findall(text))
    latin = len(LAT.findall(text))
    return "ar" if arabic > 0 and arabic >= latin else "en"


def build_messages(text: str, source_lang: str, target_lang: str):
    source_lang = detect_language(text) if source_lang == "auto" else source_lang
    instruction = INSTR.get((source_lang, target_lang))
    if instruction is None:
        raise ValueError(f"unsupported direction: {source_lang} -> {target_lang}")

    # Same user turn the model was fine-tuned on (Alpaca: instruction + input).
    messages = [{"role": "user", "content": f"{instruction}\n\n{text}"}]
    return source_lang, messages
