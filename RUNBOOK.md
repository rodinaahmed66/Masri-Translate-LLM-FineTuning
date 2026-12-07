# Runbook

End-to-end steps to run the translator: vLLM on Kaggle, then the API, UI, TTS and
monitoring locally with Docker.

## 1. Serve vLLM on Kaggle

1. Open <https://kaggle.com> and create a notebook with a GPU
   (**Settings → Accelerator → GPU T4 x2** or **P100**).
2. Install vLLM:

   ```bash
   pip install vllm
   ```

3. Start the server (this repository's script, or the command directly):

   ```bash
   bash serving/scripts/serve_vllm.sh rodinaahmed30/qwen2.5-1.5b-masri-translation
   ```

   vLLM listens on port `8080` and exposes `/v1/chat/completions` and
   `/health`.

4. Kaggle does not accept inbound connections, so open a tunnel. With ngrok:

   ```bash
   pip install pyngrok
   ngrok config add-authtoken <your-token>
   ngrok http 8080
   ```

   Copy the public URL, for example `https://abcd-1234.ngrok-free.app`.

5. Test it from the notebook:

   ```bash
   curl -s https://abcd-1234.ngrok-free.app/health
   ```

## 2. Run the stack locally

```bash
cd docker
cp .env.example .env
```

Edit `.env`:

```dotenv
LLM_URL=https://abcd-1234.ngrok-free.app/v1/chat/completions
SERVED_MODEL_NAME=masri
```

Start everything except vLLM:

```bash
docker compose up --build
```

First start downloads the NAMAA TTS model, so wait a few minutes.

## 3. Use it

- App: <http://localhost:8000>
- API docs: <http://localhost:8000/docs>
- Grafana: <http://localhost:3000> (`admin` / `admin`)
- Prometheus: <http://localhost:9090>

Type in the left box, press **Translate**, read the right box, press the speaker
icon. The arrows switch the direction.

## 4. Load test (optional)

```bash
docker compose --profile load up locust
```

Open <http://localhost:8089> and start a test with 1, 5, 10 and 20 users.
Record RPS, p95 latency and failures.

## 5. Measure TTFT and time between tokens

The API reads vLLM's streamed response, so it can measure both values on every
`/translate` request:

- **TTFT** — time from sending the request to the first token.
- **Time between tokens** — gap between two streamed tokens (also called
  inter-token latency). Tokens per second is derived from the same gaps.

Where to see them:

- The UI status line after **Translate** shows total time, first token time and
  tokens per second.
- Grafana has two panels: **Time to first token p50 / p95** and **Time between
  tokens p50 / p95**.
- Prometheus exposes `llm_ttft_seconds`, `llm_inter_token_seconds` and
  `llm_output_tokens_total`, labelled by `direction`.

To measure raw vLLM on Kaggle (without the gateway), run this after vLLM is
ready:

```bash
python serving/scripts/bench_stream.py
```

Example output:

```text
run 1: ttft=   142 ms  gap= 21.3 ms  speed= 46.9 tok/s  total=1.03 s  tokens=43
...
TTFT p50=142 ms
TTFT p95=151 ms
time between tokens p50=21.3 ms
time between tokens p95=23.8 ms
mean speed=46.9 tok/s
```

Run it against the public tunnel with:

```bash
python serving/scripts/bench_stream.py --url https://<your-url>/v1/chat/completions
```

## 6. Stop

```bash
docker compose down
```

## Notes

- Kaggle sessions expire; when the URL changes, update `LLM_URL` and run
  `docker compose up -d api`.
- To use a local NVIDIA GPU instead of Kaggle, run
  `docker compose --profile local-gpu up --build`.
- Langfuse tracing is optional; set the keys in `.env` to enable it.
