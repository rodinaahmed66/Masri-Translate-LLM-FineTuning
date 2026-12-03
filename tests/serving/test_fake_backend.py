import threading

from serving.backends.base import collect_stream
from serving.backends.fake import FakeTranslator
from serving.prompts import build_messages


def test_fake_backend_collects_stream():
    backend = FakeTranslator()
    backend.load()
    result = collect_stream(
        backend.stream(
            build_messages("hello there", "en", "ar"),
            max_new_tokens=16,
            temperature=0.0,
        )
    )
    assert result.text == "[ar] hello there"
    assert result.usage.completion_tokens == 3
    assert result.usage.prompt_tokens == 2
    assert result.usage.ttft_ms is not None


def test_fake_backend_can_be_cancelled():
    backend = FakeTranslator(delay=0.01)
    backend.load()
    cancel = threading.Event()
    cancel.set()
    result = collect_stream(
        backend.stream(
            build_messages("hello", "en", "ar"),
            max_new_tokens=16,
            temperature=0.0,
            cancel_event=cancel,
        )
    )
    assert result.text == ""
    assert result.usage.completion_tokens == 0
