import pytest

from serving.prompts import (
    INSTR_AR2EN,
    INSTR_EN2AR,
    build_messages,
    detect_language,
    resolve_direction,
)


def test_detect_english():
    assert detect_language("I am going home") == "en"


def test_detect_arabic():
    assert detect_language("انا رايح البيت") == "ar"


def test_detect_mixed_arabic():
    assert detect_language("انا رايح البيت OK") == "ar"


def test_resolve_auto():
    assert resolve_direction("hello", "auto", "ar") == ("en", "ar")
    assert resolve_direction("ازيك", "auto", "en") == ("ar", "en")


def test_resolve_same_direction():
    with pytest.raises(ValueError):
        resolve_direction("hello", "en", "en")


def test_build_en2ar_messages():
    messages = build_messages("hello", "en", "ar")
    assert messages == [{"role": "user", "content": f"{INSTR_EN2AR}\n\nhello"}]


def test_build_ar2en_messages():
    messages = build_messages("ازيك", "ar", "en")
    assert messages == [{"role": "user", "content": f"{INSTR_AR2EN}\n\nازيك"}]


def test_build_unsupported_direction():
    with pytest.raises(ValueError):
        build_messages("hello", "ar", "ar")
