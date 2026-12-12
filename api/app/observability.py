from langfuse import Langfuse
from prometheus_client import Counter, Histogram

from .config import Settings

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 21, 34, 60)
TOKEN_BUCKETS = (
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.08,
    0.12,
    0.2,
    0.3,
    0.5,
    1,
)

TRANSLATE_LATENCY = Histogram(
    "translate_request_latency_seconds",
    "End-to-end latency of the translate endpoint",
    ["direction"],
    buckets=LATENCY_BUCKETS,
)
LLM_RESPONSE_LATENCY = Histogram(
    "llm_response_latency_seconds",
    "Time from the LLM request to the final token",
    ["direction"],
    buckets=LATENCY_BUCKETS,
)
LLM_TTFT = Histogram(
    "llm_time_to_first_token_seconds",
    "Time from the LLM request to the first generated token",
    ["direction"],
    buckets=LATENCY_BUCKETS,
)
LLM_TOKEN_GAP = Histogram(
    "llm_time_between_tokens_seconds",
    "Time between generated tokens",
    ["direction"],
    buckets=TOKEN_BUCKETS,
)
LLM_OUTPUT_TOKENS = Counter(
    "llm_output_tokens_total",
    "Number of generated tokens",
    ["direction"],
)
LLM_TOKENS_PER_SECOND = Histogram(
    "llm_tokens_per_second",
    "Token generation speed",
    ["direction"],
    buckets=(1, 2, 5, 10, 20, 30, 40, 60, 80, 120, 160, 240),
)
TTS_LATENCY = Histogram(
    "tts_latency_seconds",
    "Latency of TTS requests handled by the API, by cache result",
    ["cache"],
    buckets=LATENCY_BUCKETS,
)
TTS_TTFA = Histogram(
    "tts_time_to_first_audio_seconds",
    "Time until the TTS backend produced the first audio",
    ["backend", "cache"],
    buckets=LATENCY_BUCKETS,
)
TTS_RTF = Histogram(
    "tts_real_time_factor",
    "TTS synthesis time divided by generated audio duration",
    ["backend"],
    buckets=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5),
)
TTS_CACHE_EVENTS = Counter(
    "tts_cache_events_total",
    "TTS cache lookups by result",
    ["result"],
)
UPSTREAM_ERRORS = Counter(
    "upstream_errors_total",
    "Errors returned by the LLM or TTS service",
    ["service"],
)


def get_langfuse(app, settings: Settings) -> Langfuse | None:
    client = getattr(app.state, "langfuse", None)
    if client is not None:
        return client

    if not settings.LANGFUSE_PUBLIC_KEY or not settings.LANGFUSE_SECRET_KEY:
        return None

    client = Langfuse(
        public_key=settings.LANGFUSE_PUBLIC_KEY,
        secret_key=settings.LANGFUSE_SECRET_KEY,
        base_url=settings.LANGFUSE_BASE_URL,
    )
    app.state.langfuse = client
    return client


def shutdown_langfuse(app) -> None:
    client = getattr(app.state, "langfuse", None)
    if client is not None:
        client.shutdown()
        app.state.langfuse = None
