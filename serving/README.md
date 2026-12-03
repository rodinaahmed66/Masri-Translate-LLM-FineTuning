# Serving foundation

FastAPI application, runtime configuration, and model backends for the merged
Qwen translation checkpoint. This package is deployment agnostic: the same code
runs locally with a fake backend, on Kaggle with a GPU, or in a container.

HTTP routers (`/v1/translate`, `/health/*`) are added in the next branch on top
of this foundation.

## Layout

```text
serving/
  main.py          # app factory, lifespan, request IDs, CORS
  config.py        # env-driven settings
  schemas.py       # shared usage model
  prompts.py       # versioned translation instructions
  backends/
    base.py        # backend protocol + stream collector
    fake.py        # no-GPU backend for local/CI
    hf_translator.py  # lazy transformers backend for GPU
```

## Local run (no GPU)

```bash
pip install -e ".[dev,serve]"
SERVE_BACKEND=fake uvicorn serving.main:app --reload
```

The app starts even before routers exist; use this branch to verify startup and
model loading. The API endpoints arrive in `feat/api`.

## Real model (GPU)

```bash
pip install -e ".[serve,ml]"

export SERVE_BACKEND=hf
export MODEL_ID=rodinaahmed30/qwen2.5-1.5b-masri-translation
export MODEL_REVISION=41c031f51062447bf727e15bb60d85dfa24952b2
export DEVICE=cuda
export DTYPE=float16          # T4/P100; use bfloat16 on L4/A100

uvicorn serving.main:app --host 0.0.0.0 --port 8000
```

If the model repository is private, set `HF_TOKEN` in `.env`; never commit it.

## Tests

```bash
pytest tests/serving -q
ruff check serving tests/serving
ruff format --check serving tests/serving
```

Tests never download a model or require a GPU; they use `FakeTranslator`.
