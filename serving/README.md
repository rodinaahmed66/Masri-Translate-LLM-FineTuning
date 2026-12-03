# Serving API

FastAPI service for the merged Qwen translation model. It is deployment
agnostic: the same code runs locally with a fake backend, on Kaggle with a GPU,
or on any container host.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/translate` | Translate English <-> Egyptian Arabic |
| `GET` | `/health/live` | Process liveness |
| `GET` | `/health/ready` | Model readiness (`503` until loaded) |
| `GET` | `/health/model` | Model, revision, device, dtype |
| `GET` | `/docs` | OpenAPI UI |

`POST /v1/translate` accepts:

```json
{
  "text": "I am going home now",
  "source_lang": "auto",
  "target_lang": "ar",
  "stream": false,
  "max_new_tokens": 512,
  "temperature": 0.0
}
```

Set `"stream": true` to receive Server-Sent Events:

```text
data: {"type":"token","token":"انا"}

data: {"type":"done","translation":"انا رايح البيت دلوقتي","usage":{...}}
```

The final `usage` object contains `ttft_ms`, `tpot_ms`,
`tokens_per_second`, `prompt_tokens`, and `completion_tokens`.

## Local run (no GPU)

```bash
pip install -e ".[dev,serve]"
SERVE_BACKEND=fake uvicorn serving.main:app --reload
```

```bash
curl -X POST http://127.0.0.1:8000/v1/translate \
  -H "Content-Type: application/json" \
  -d '{"text":"I am going home","target_lang":"ar"}'
```

## Real model (GPU)

```bash
pip install -e ".[serve,ml]"

export SERVE_BACKEND=hf
export MODEL_ID=rodinaahmed30/qwen2.5-1.5b-masri-translation
export MODEL_REVISION=41c031f51062447bf727e15bb60d85dfa24952b2
export DEVICE=cuda
export DTYPE=float16          # T4/P100; use bfloat16 on L4/A100
export API_KEY=change-me

uvicorn serving.main:app --host 0.0.0.0 --port 8000
```

If the model repository is private, set `HF_TOKEN` in `.env`; never commit it.

## Configuration

All settings are environment variables and are documented in `.env.example`
under the `Serving API` section. The important ones:

| Variable | Default | Meaning |
|---|---|---|
| `SERVE_BACKEND` | `fake` | `fake` or `hf` |
| `MODEL_ID` | merged model repo | HF model repository |
| `MODEL_REVISION` | empty | Commit SHA or branch |
| `ADAPTER_ID` | empty | Optional LoRA adapter on top of base |
| `DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:0` |
| `DTYPE` | `auto` | `auto`, `float16`, `bfloat16`, `float32` |
| `MAX_CONTEXT_TOKENS` | `2048` | Prompt + output limit |
| `MAX_NEW_TOKENS` | `512` | Server-side cap per request |
| `API_KEY` | empty | Bearer token for `/v1/*` |
| `PRELOAD` | `true` | Load model during startup |
| `WARMUP` | `true` | Run a tiny generation after loading |

## Tests

```bash
pytest tests/serving -q
ruff check serving tests/serving
ruff format --check serving tests/serving
```

Tests never download a model or require a GPU; they use `FakeTranslator`.
