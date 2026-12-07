from langfuse import Langfuse

from .config import Settings


def get_client(app, settings: Settings) -> Langfuse | None:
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


def shutdown(app):
    client = getattr(app.state, "langfuse", None)
    if client is not None:
        client.shutdown()
        app.state.langfuse = None
