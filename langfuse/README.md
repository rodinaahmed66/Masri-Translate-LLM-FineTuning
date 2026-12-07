# Langfuse tracing

The API sends traces to [Langfuse Cloud](https://cloud.langfuse.com). Tracing is
off by default and turns on only when both keys are set.

## 1. Create a project

1. Sign in at <https://cloud.langfuse.com>.
2. Create a project, for example `masri-translate`.
3. Open **Settings → API Keys** and copy the public and secret keys.

## 2. Configure the API

Add the keys to `docker/.env` (see `docker/.env.example`):

```dotenv
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

Restart the API container:

```bash
docker compose up -d api
```

## 3. What gets traced

Every `/translate` and `/speak` request creates one span with its input and
output:

| Span | Input | Output |
|---|---|---|
| `translate` | `text`, `direction` | `translation`, `ttft_ms`, `tokens_per_second` |
| `synthesize` | `text` | `audio_bytes` |

Open **Tracing** in Langfuse to inspect latency and payloads.

## Notes

- Without the keys the API runs normally and sends nothing.
- Keys live only in the environment; they are never committed.
- Langfuse Cloud removed the v3 `GET /api/public/traces` endpoint on
  2026-11-16. Traces are still ingested over OTLP; read them with
  `GET /api/public/v2/observations` (or the Langfuse UI).
