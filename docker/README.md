# Docker stack: Masri translation

```text
Client ─► FastAPI gateway ─► vLLM (W4A16 model, GPU)     /v1/chat/completions
              │          └─► TTS service (CPU)            /synthesize
              └─ /metrics ─► Prometheus ─► Grafana        Locust ─► gateway
```

Target hardware: RTX 3050 with 4 GB VRAM. bf16 does not fit, so the model is
quantized to 4-bit weights (W4A16, GPTQ) and vLLM is limited with
`--max-model-len 1024 --max-num-seqs 8 --gpu-memory-utilization 0.75 --enforce-eager`.
TTS runs on the CPU because the GPU is reserved for vLLM.

## 1. Quantize (Kaggle / Colab T4)

```bash
pip install llmcompressor
python serving/scripts/quantize_w4a16.py --push rodinaahmed30/qwen2.5-1.5b-masri-W4A16
```

## 2. Check the quality (compare with your bf16 results)

```bash
# vLLM must be running, see step 3
python serving/scripts/eval_vllm.py --base-url http://localhost:8080
PREDICTIONS_AR=saves/vllm/eval_en2ar/generated_predictions.jsonl \
PREDICTIONS_EN=saves/vllm/eval_ar2en/generated_predictions.jsonl python -m src.evaluate
```

## 3. Run the stack (Linux or WSL2 + NVIDIA Container Toolkit)

```bash
cd docker
cp .env.example .env        # set HF_TOKEN, API_KEY, VLLM_MODEL
docker compose up --build
```

First start downloads the model and the vLLM image (several GB). Services:

- API: <http://localhost:8000/docs>
- vLLM: <http://localhost:8080>
- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000> (`admin` / `admin`)

```bash
curl -s localhost:8000/translate \
  -H "x-api-key: change-me" \
  -H "content-type: application/json" \
  -d '{"text":"Where is the nearest pharmacy?","direction":"en2ar"}'
```

## 4. Load test

```bash
# from the docker/ folder
docker compose --profile load up locust      # UI on :8089

# or headless from the repo root
locust -f locust/locustfile.py --host http://localhost:8000 \
  --headless -u 10 -r 2 -t 3m --csv results/u10
```

Test with 1, 5, 10 and 20 users and record RPS, p95 latency and failures. Set
`ENABLE_TTS=1` to include `/translate-speak`; the CPU TTS is the bottleneck, so
test it with 1–2 users.

## 5. TTS

`TTS_BACKEND=stub` returns silence so everything works end to end. For the real
voice set `TTS_BACKEND=namaa` and finish `load_namaa()` in `tts/server.py` with
the loading code from the NAMAA-Egyptian-TTS model card, plus a reference voice
clip.

## Notes

- The prompt format in `api/app/prompts.py` must match training. Compare it with
  the `prompt` field in `saves/exp10/eval_*/generated_predictions.jsonl`.
- The vLLM metric names in the Grafana dashboard vary by version. Check
  `curl localhost:8080/metrics` and edit
  `monitoring/grafana/dashboards/masri.json`.
- Run the API tests with:
  `pip install -r api/requirements.txt pytest && pytest api/tests`.
  Without those packages the tests skip.
