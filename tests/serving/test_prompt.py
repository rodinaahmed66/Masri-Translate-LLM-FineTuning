from serving.prompt import build_messages, detect_language


def test_detect_language():
    assert detect_language("hello there") == "en"
    assert detect_language("انا رايح البيت") == "ar"


def test_build_messages_uses_training_prompt():
    source_lang, messages = build_messages("hello", "en", "ar")

    assert source_lang == "en"
    assert messages == [
        {
            "role": "user",
            "content": (
                "Translate the following English text into Egyptian Arabic\n\nhello"
            ),
        }
    ]


def test_build_messages_rejects_unknown_direction():
    try:
        build_messages("hello", "fr", "ar")
    except ValueError as exc:
        assert "unsupported direction" in str(exc)
    else:
        raise AssertionError("expected ValueError")
