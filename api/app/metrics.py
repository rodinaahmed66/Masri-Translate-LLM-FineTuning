from prometheus_client import Counter, Histogram

BUCKETS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 21, 34, 60, 120)

TRANSLATE_LATENCY = Histogram(
    "translate_latency_seconds",
    "LLM translation latency",
    ["direction"],
    buckets=BUCKETS,
)
TTS_LATENCY = Histogram("tts_latency_seconds", "TTS latency", buckets=BUCKETS)
UPSTREAM_ERRORS = Counter(
    "upstream_errors_total", "Errors from LLM/TTS services", ["service"]
)
OUTPUT_CHARS = Counter(
    "translation_output_chars_total", "Characters generated", ["direction"]
)
