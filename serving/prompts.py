import re

PROMPT_VERSION = "v1"

INSTR_EN2AR = "Translate the following English text into Egyptian Arabic"
INSTR_AR2EN = "Translate the following Egyptian Arabic text into English"

_ARABIC = re.compile(r"[\u0600-\u06FF]")
_LATIN = re.compile(r"[A-Za-z]")


def detect_language(text: str) -> str:
    """Return ``ar`` for Arabic-heavy text, otherwise ``en``.

    This is deliberately simple and deterministic. It is only used for the
    ``source_lang="auto"`` convenience path, never for training or evaluation.
    """

    arabic = len(_ARABIC.findall(text))
    latin = len(_LATIN.findall(text))
    return "ar" if arabic > 0 and arabic >= latin else "en"


def resolve_direction(text: str, source_lang: str, target_lang: str) -> tuple[str, str]:
    source = detect_language(text) if source_lang == "auto" else source_lang
    if source == target_lang:
        raise ValueError(
            "source_lang and target_lang must differ; "
            "use source_lang='auto' or pick the other language"
        )
    return source, target_lang


def build_messages(
    text: str, source_lang: str, target_lang: str
) -> list[dict[str, str]]:
    """Build the exact user turn used during fine-tuning."""

    if source_lang == "en" and target_lang == "ar":
        instruction = INSTR_EN2AR
    elif source_lang == "ar" and target_lang == "en":
        instruction = INSTR_AR2EN
    else:
        raise ValueError(f"unsupported direction: {source_lang} -> {target_lang}")

    return [{"role": "user", "content": f"{instruction}\n\n{text}"}]
