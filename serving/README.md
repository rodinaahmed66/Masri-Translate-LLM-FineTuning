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
    hf_translator.py  # in-process transformers fallback
    vllm.py        # gateway to a vLLM OpenAI-compatible server
```

## Local run (no GPU)

```bash
pip install -e ".[dev,serve]"
SERVE_BACKEND=fake uvicorn serving.main:app --reload
```

The app starts even before routers exist; use this branch to verify startup and
model loading. The API endpoints arrive in `feat/api`.

## vLLM (recommended on GPU)

vLLM owns the GPU and does continuous batching. The FastAPI process is a thin
gateway that builds translation prompts, streams tokens, and measures TTFT/TPOT.

Terminal 1 — model server:

```bash
pip install -e ".[serve,vllm]"

vllm serve rodinaahmed30/qwen2.5-1.5b-masri-translation \
  --revision 41c031f51062447bf727e15bb60d85dfa24952b2 \
  --served-model-name masri-translate \
  --host 127.0.0.1 --port 8001 \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.80
```

Use `--dtype bfloat16` on L4/A100. Recent vLLM releases do not support the
P100 (compute capability 6.0); use T4, L4, or A100.

Terminal 2 — API gateway:

```bash
export SERVE_BACKEND=vllm
export VLLM_BASE_URL=http://127.0.0.1:8001
export VLLM_MODEL=masri-translate
export VLLM_STARTUP_TIMEOUT_S=600

uvicorn serving.main:app --host 0.0.0.0 --port 8000 --workers 1
```

If TTS will share the same GPU, lower `--gpu-memory-utilization` (for example
`0.65`) or put vLLM and TTS on separate Kaggle GPUs.

## In-process HF (fallback)

```bash
pip install -e ".[serve,ml]"

export SERVE_BACKEND=hf
export MODEL_ID=rodinaahmed30/qwen2.5-1.5b-masri-translation
export MODEL_REVISION=41c031f51062447bf727e15bb60d85dfa24952b2
export DEVICE=cuda
export DTYPE=float16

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
