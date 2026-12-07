# Docker stack

```text
Browser ─► API + UI (:8000) ─► vLLM (:8080 or remote)   /v1/chat/completions
                │           └─► TTS (:8001)             /synthesize
                └─ /metrics ─► Prometheus (:9090) ─► Grafana (:3000)
                                                    Locust (:8089, profile load)
```

| Service | Port | Purpose |
|---|---|---|
| `api` | 8000 | FastAPI gateway and the web UI |
| `tts` | internal 8001 | Egyptian Arabic speech (NAMAA) |
| `llm` | 8080 | vLLM, only with `--profile local-gpu` |
| `prometheus` | 9090 | metrics |
| `grafana` | 3000 | dashboards |
| `locust` | 8089 | load test, only with `--profile load` |

## 1. Configure

```bash
cd docker
cp .env.example .env
```

Open `.env` and set the vLLM endpoint:

```dotenv
# remote vLLM, for example Kaggle
LLM_URL=https://your-public-url/v1/chat/completions
```

`SERVED_MODEL_NAME` must match `--served-model-name` on the vLLM side
(default `masri`).

## 2. Run

Remote vLLM (Kaggle):

```bash
docker compose up --build
```

Local NVIDIA GPU:

```bash
docker compose --profile local-gpu up --build
```

The first TTS start downloads the NAMAA model, so it can take a few minutes.

## 3. Open the app

<http://localhost:8000>

Type text, press **Translate**, and use the speaker icon to hear the Arabic
translation. The two arrows switch between English → Arabic and Arabic →
English.

## API

```bash
curl -s localhost:8000/translate \
  -H "content-type: application/json" \
  -d '{"text":"Where is the nearest pharmacy?","direction":"en2ar"}'
```

```bash
curl -s localhost:8000/speak \
  -H "content-type: application/json" \
  -d '{"text":"فين أقرب صيدلية؟"}' --output speech.wav
```

Interactive docs: <http://localhost:8000/docs>

If you set `API_KEY` in `.env`, add `-H "x-api-key: <key>"`.

## Load test

```bash
docker compose --profile load up locust      # UI at http://localhost:8089
```

Or headless from the repo root:

```bash
locust -f locust/locustfile.py --host http://localhost:8000 \
  --headless -u 10 -r 2 -t 3m --csv results/u10
```

Set `ENABLE_TTS=1` to include `/translate-speak`. CPU TTS is slow, so test it
with 1–2 users.

## Monitoring

- Prometheus: <http://localhost:9090>
- Grafana: <http://localhost:3000> (`admin` / `GRAFANA_PASSWORD`, default `admin`)

The dashboard is provisioned automatically. The vLLM panels only have data when
Prometheus can reach the `llm` target; when vLLM runs remotely, use the API and
TTS panels.

### TTFT and time between tokens

The API streams from vLLM, so it records two extra metrics per direction:

| Metric | Meaning |
|---|---|
| `llm_ttft_seconds` | time from request to the first token |
| `llm_inter_token_seconds` | gap between two streamed tokens |
| `llm_output_tokens_total` | tokens received |

They appear in the dashboard panels **Time to first token p50 / p95** and
**Time between tokens p50 / p95**, and in the UI status line after a
translation. To measure raw vLLM on Kaggle, run:

```bash
python serving/scripts/bench_stream.py
```

See [`../RUNBOOK.md`](../RUNBOOK.md) for details.

## Langfuse

Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` to send traces to
Langfuse Cloud. See [`../langfuse/README.md`](../langfuse/README.md).

## TTS

`TTS_BACKEND=namaa` uses `NAMAA-Space/NAMAA-Egyptian-TTS` on CPU. To use a
reference voice, put a WAV file in `tts/` and set `TTS_REF_AUDIO` to its path
inside the container, for example `/app/reference_egyptian.wav`.

`TTS_BACKEND=stub` returns one second of silence, which is useful for tests.

## Troubleshooting

| Problem | Fix |
|---|---|
| `502 translation backend unavailable` | vLLM is not reachable; check `LLM_URL` |
| `502 tts backend unavailable` | TTS is still loading; check `docker compose logs tts` |
| Empty audio in the UI | only Arabic output is voiced; English uses the browser voice |
| Grafana has no vLLM data | vLLM runs remotely; the `llm` target is down |
| Out of memory on a 4 GB GPU | lower `--gpu-memory-utilization` in the compose file |
