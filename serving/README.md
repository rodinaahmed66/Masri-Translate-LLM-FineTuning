# Serving

FastAPI gateway in front of **vLLM** for the merged Masri translation model.
vLLM owns the GPU and batching; this service builds the fine-tuning prompt and
exposes one small translation endpoint.

```text
serving/
  main.py       # routes: /health, /v1/translate
  client.py     # async client for vLLM (JSON + SSE)
  prompt.py     # language detection and training prompt
  schemas.py    # request / response models
  config.py     # settings from environment
```

## 1. Start vLLM (Kaggle)

```bash
pip install -q "vllm>=0.6"

nohup vllm serve rodinaahmed30/qwen2.5-1.5b-masri-translation \
  --revision 41c031f51062447bf727e15bb60d85dfa24952b2 \
  --served-model-name masri-translate \
  --host 127.0.0.1 --port 8001 \
  --dtype float16 --max-model-len 2048 \
  --gpu-memory-utilization 0.85 < /dev/null > vllm.log 2>&1 &
```

Wait until it answers: `curl http://127.0.0.1:8001/health`.
Use `--dtype bfloat16` on L4/A100. P100 is not supported by recent vLLM.

## 2. Start the API

```bash
pip install -e ".[serve]"

export VLLM_BASE_URL=http://127.0.0.1:8001
export SERVED_MODEL_NAME=masri-translate
export API_KEY=change-me

uvicorn serving.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Keep one worker: vLLM already batches, extra workers only duplicate clients.

## 3. Call it

```bash
curl -X POST http://127.0.0.1:8000/v1/translate \
  -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -d '{"text":"Where are you going tonight?","target_lang":"ar"}'
```

```json
{
  "translation": "رايح فين الليلة؟",
  "source_lang": "en",
  "target_lang": "ar",
  "model": "masri-translate",
  "prompt_tokens": 24,
  "completion_tokens": 6
}
```

`source_lang` defaults to `auto`. Add `"stream": true` to receive SSE token
events (`data: {"token": "..."}`) ending with `data: [DONE]`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/translate` | Translate English <-> Egyptian Arabic |
| `GET` | `/health` | `200` when vLLM is reachable, `503` otherwise |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `VLLM_BASE_URL` | `http://127.0.0.1:8001` | vLLM server URL |
| `SERVED_MODEL_NAME` | `masri-translate` | Must match `--served-model-name` |
| `VLLM_API_KEY` | empty | Bearer token for vLLM itself |
| `VLLM_TIMEOUT` | `120` | Read timeout in seconds |
| `API_KEY` | empty | Optional bearer token for `/v1/translate` |
| `MAX_INPUT_CHARS` | `4000` | Request text limit |
| `MAX_NEW_TOKENS` | `512` | Server-side generation cap |

Tests never start vLLM: `pytest tests/serving -q`
