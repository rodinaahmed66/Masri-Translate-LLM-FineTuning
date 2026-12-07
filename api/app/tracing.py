"""Optional Langfuse tracing.

Tracing is enabled only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.
Without the keys, or without the langfuse package, every helper does nothing.
"""

import logging
import os
from contextlib import nullcontext

log = logging.getLogger("api")

PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
# Langfuse 5.x reads LANGFUSE_BASE_URL; keep LANGFUSE_HOST as a fallback.
HOST = os.getenv("LANGFUSE_BASE_URL") or os.getenv(
    "LANGFUSE_HOST", "https://cloud.langfuse.com"
)

try:
    from langfuse import get_client
except ImportError:  # tracing is optional
    get_client = None

enabled = bool(PUBLIC_KEY and SECRET_KEY and get_client)

client = None
if enabled:
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", PUBLIC_KEY)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", SECRET_KEY)
    os.environ.setdefault("LANGFUSE_BASE_URL", HOST)
    client = get_client()


def span(name: str, input_data: dict):
    """Return a Langfuse span, or a no-op context when tracing is disabled."""
    if client is None:
        return nullcontext()
    return client.start_as_current_observation(
        as_type="span",
        name=name,
        input=input_data,
    )


def flush() -> None:
    """Send buffered traces before the process exits."""
    if client is not None:
        client.flush()
