from prometheus_client import Counter, Histogram

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 21, 34, 60)
TOKEN_BUCKETS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5, 1)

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
TTS_LATENCY = Histogram(
    "tts_latency_seconds",
    "Latency of the TTS service",
    buckets=LATENCY_BUCKETS,
)
UPSTREAM_ERRORS = Counter(
    "upstream_errors_total",
    "Errors returned by the LLM or TTS service",
    ["service"],
)
