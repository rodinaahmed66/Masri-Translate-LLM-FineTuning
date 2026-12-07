from prometheus_client import Counter, Histogram

BUCKETS = (0.1, 0.25, 0.5, 1, 2, 3, 5, 8, 13, 21, 34, 60, 120)
TTFT_BUCKETS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 21)
TOKEN_BUCKETS = (
    0.002,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.1,
    0.15,
    0.2,
    0.3,
    0.5,
    1,
)

TRANSLATE_LATENCY = Histogram(
    "translate_latency_seconds",
    "LLM translation latency",
    ["direction"],
    buckets=BUCKETS,
)
LLM_TTFT = Histogram(
    "llm_ttft_seconds",
    "Time from request to the first streamed token",
    ["direction"],
    buckets=TTFT_BUCKETS,
)
LLM_INTER_TOKEN = Histogram(
    "llm_inter_token_seconds",
    "Time between two streamed tokens",
    ["direction"],
    buckets=TOKEN_BUCKETS,
)
LLM_OUTPUT_TOKENS = Counter(
    "llm_output_tokens_total",
    "Tokens streamed from vLLM",
    ["direction"],
)
TTS_LATENCY = Histogram("tts_latency_seconds", "TTS latency", buckets=BUCKETS)
UPSTREAM_ERRORS = Counter(
    "upstream_errors_total", "Errors from LLM/TTS services", ["service"]
)
OUTPUT_CHARS = Counter(
    "translation_output_chars_total", "Characters generated", ["direction"]
)
