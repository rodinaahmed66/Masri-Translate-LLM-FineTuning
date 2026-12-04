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

## 5. Stop

```bash
docker compose down
```

## Notes

- Kaggle sessions expire; when the URL changes, update `LLM_URL` and run
  `docker compose up -d api`.
- To use a local NVIDIA GPU instead of Kaggle, run
  `docker compose --profile local-gpu up --build`.
- Langfuse tracing is optional; set the keys in `.env` to enable it.
