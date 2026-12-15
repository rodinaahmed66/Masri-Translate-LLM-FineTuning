# Masri Translate

Fine-tune **Qwen2.5-1.5B-Instruct** with **LoRA** for bidirectional **English ↔ Egyptian Arabic (Masri)** translation, then evaluate it, serve it, and run the full production-style stack.

## Overview

Masri Translate is an end-to-end LLM project that covers the full lifecycle of a translation system: data preparation, fine-tuning, evaluation, serving, and production-style operation.

- **Translate both ways:** English → Egyptian Arabic and Arabic → English.
- **Fine-tuned with LoRA:** lightweight adaptation of `Qwen2.5-1.5B-Instruct` using LLaMA-Factory.
- **Measured quality:** sacreBLEU and chrF++ on held-out test sets, with an optional LLM-as-judge pass.
- **Ready to serve:** vLLM backend + FastAPI API + web UI.
- **Production-style run:** Docker Compose stack with Prometheus, Grafana, Alertmanager, and Locust.

| | |
|---|---|
| **Base model** | `Qwen/Qwen2.5-1.5B-Instruct` |
| **Task** | English ↔ Egyptian Arabic (Masri) translation |
| **Method** | LoRA SFT (`r=64`, `alpha=128`, `dropout=0.1`, `target=all`) |
| **Dataset** | `oddadmix/egyptian-arabic-english-translation-50k` |
| **Hardware** | **2x T4 GPUs** (training and vLLM serving) |
| **Evaluation** | 3,000 held-out samples per direction (BLEU / chrF++) |
| **Serving** | vLLM (OpenAI-compatible) + FastAPI + static UI |
| **TTS** | TinyVoca (offline Egyptian Arabic, default), Edge TTS, or stub |
| **Observability** | Prometheus, Grafana, Alertmanager |
| **Load testing** | Locust (`/translate`, `/speak`) |

## Pipeline (4 Phases)

```mermaid
flowchart LR
    A[Phase 1<br/>Training] --> B[Phase 2<br/>Evaluation]
    B --> C[Phase 3<br/>Serving]
    C --> D[Phase 4<br/>Production Run<br/>All Services]
```

| Phase | Purpose | Main outputs |
|---|---|---|
| **1. Training** | Prepare data and fine-tune the LoRA adapter | `data/*.json`, `saves/<exp>/lora/` |
| **2. Evaluation** | Generate predictions and score quality | `generated_predictions.jsonl`, `metrics.json` |
| **3. Serving** | Serve the model through an API and web UI | vLLM endpoint, FastAPI app, UI |
| **4. Production run** | Run the full stack with monitoring and load tests | Docker services, dashboards, alerts, load-test results |

## Results

Evaluated on **3,000 held-out samples per direction** (greedy decoding, `max_new_tokens=512`, `repetition_penalty=1.05`).

| Model | EN → AR BLEU | EN → AR chrF++ | AR → EN BLEU | AR → EN chrF++ |
|---|---:|---:|---:|---:|
| Base Qwen2.5-1.5B-Instruct | 1.91 | 15.21 | 18.41 | 44.26 |
| **Fine-tuned LoRA (exp10)** | **35.53** | **58.42** | **47.88** | **66.21** |

## System Components

- **Data & training (`src/`, `configs/`, `data/`)**
  - `src/prepare.py`: download, clean, validate, deduplicate, filter, split, and export dataset files.
  - `configs/train.yaml`: LLaMA-Factory LoRA training config.
  - `data/dataset_info.json`: dataset registry for LLaMA-Factory.
- **Evaluation (`src/evaluate.py`, `src/judge.py`)**
  - BLEU/chrF++ scoring for EN→AR and AR→EN.
  - Optional LLM-as-judge scoring (meaning, fluency, dialect, overall).
- **Model serving (`serving/`)**
  - `serving/run_vllm.sh`: starts vLLM with an OpenAI-compatible API.
- **Application (`api/`, `ui/`)**
  - FastAPI endpoints for translation, speech, health, and metrics.
  - Static web UI served by the same API.
- **Production/ops (`docker/`, `monitoring/`, `loadtest/`)**
  - Docker Compose for the full stack.
  - Prometheus/Grafana/Alertmanager monitoring.
  - Locust load testing.
- **Automation (`dvc.yaml`, `tests/`, CI)**
  - Optional DVC pipeline for end-to-end reproduction.
  - Pytest + Ruff checks (CI runs lint and tests on pushes/PRs to main branches).

## Project Structure

```text
.
├── api/                      # FastAPI app (translate, speak, health, metrics)
├── ui/                       # Static web UI
├── src/                      # Data prep, evaluation, judge
├── configs/                  # Training/eval/merge configs
├── serving/                  # vLLM startup script
├── monitoring/               # Prometheus, Grafana, Alertmanager config
├── docker/                   # Docker Compose + env example
├── loadtest/                 # Locust load test
├── data/                     # Dataset registry / generated data files
├── tests/                    # Pytest suite
├── dvc.yaml                  # Optional end-to-end DVC pipeline
├── params.yaml               # Experiment/model IDs for pipeline/commands
├── pyproject.toml            # Package + dependency extras
└── README.md
```

## Prerequisites

- Python 3.10+
- GPU recommended for training and vLLM serving (this project used **2x T4 GPUs**)
- Docker + Docker Compose (for the full production-style stack)
- Hugging Face token (dataset/model access/push) and W&B API key (training logs), as needed

## Setup

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate

# Training + evaluation + dev tools
pip install -e ".[dev,train,metrics]"

# API/serving only
# pip install -e ".[serve]"
```

### 2. Configure environment

```bash
cp .env.example .env
```

Set values in `.env`:

```dotenv
DATA_NAME="oddadmix/egyptian-arabic-english-translation-50k"
BASE_MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
MAX_SEQUENCE_LENGTH=1024

WANDB_API_KEY="your-wandb-key"
HF_TOKEN="your-huggingface-token"
PROJECT_NAME="masri-translation"
JUDGE_MODEL="your-judge-model"

VAL_SIZE=0.03
TEST_SIZE=0.1
```

Set experiment values in `params.yaml`:

```yaml
exp: exp10
hub_model_id: your-hf-username/qwen2.5-1.5b-masri-translation-lora
merged_hub_model_id: your-hf-username/qwen2.5-1.5b-masri-translation
```

> [!NOTE]
> `params.yaml` contains placeholder model IDs for public use. Replace them with your own Hugging Face model IDs when training/pushing/merging.

## Phase 1 — Training

**Goal:** turn raw parallel data into a fine-tuned LoRA adapter.

### What happens
- **Data preparation** (`python -m src.prepare`)
  - Downloads the dataset from Hugging Face.
  - Cleans text (normalizes whitespace, removes sound tags like `[music]`).
  - Validates rows (non-empty English/Arabic, real Arabic script).
  - Deduplicates with normalized English/Arabic keys.
  - Filters examples that exceed the token limit after chat-template formatting.
  - Splits into train/validation/test.
  - Exports both translation directions (EN→AR and AR→EN).
- **LoRA fine-tuning** (`configs/train.yaml`)
  - Fine-tunes `Qwen2.5-1.5B-Instruct` with LLaMA-Factory on **2x T4 GPUs**.
  - Key settings: 2 epochs, `lr=2e-4`, cosine scheduler, effective batch 16 (`4 x 4` grad accumulation), `fp16`.
  - Evaluates every 400 steps and selects the best checkpoint by `eval_loss`.
  - Logs to Weights & Biases.

### Run

```bash
# 1) Prepare data
python -m src.prepare
```

```bash
# 2) Train LoRA adapter
llamafactory-cli train configs/train.yaml \
  output_dir=saves/${exp}/lora \
  run_name=${exp} \
  hub_model_id=${hub_model_id}
```

**Outputs:**
- `data/train.json`
- `data/val.json`
- `data/test_en2ar.json`
- `data/test_ar2en.json`
- `saves/<exp>/lora/`

## Phase 2 — Evaluation

**Goal:** measure translation quality on held-out data.

### What happens
- **Prediction generation** (`configs/eval_en2ar.yaml`, `configs/eval_ar2en.yaml`)
  - Runs base model + LoRA adapter on 3,000 samples per direction.
  - Decoding aligned with serving: `num_beams=1`, `do_sample=false`, `max_new_tokens=512`, `repetition_penalty=1.05`.
- **Metric scoring** (`src/evaluate.py`)
  - Computes sacreBLEU and chrF++ (`word_order=2`).
  - Applies Arabic normalization for EN→AR scoring.
  - Writes `metrics.json` next to predictions.
- **Optional LLM-as-judge** (`src/judge.py`)
  - Scores sampled outputs for meaning, fluency, dialect, and overall quality.
  - Resumable; writes JSONL results under `saves/judge/<exp>/`.

### Run

```bash
# 1) Generate predictions
llamafactory-cli train configs/eval_en2ar.yaml \
  adapter_name_or_path=saves/${exp}/lora \
  output_dir=saves/${exp}/eval_en2ar

llamafactory-cli train configs/eval_ar2en.yaml \
  adapter_name_or_path=saves/${exp}/lora \
  output_dir=saves/${exp}/eval_ar2en
```

```bash
# 2) Compute BLEU / chrF++
python -m src.evaluate --exp ${exp}
```

```bash
# 3) Optional: LLM-as-judge (requires GROQ_API_KEY in .env)
python -m src.judge fine --exp ${exp}
```

**Outputs:**
- `saves/<exp>/eval_en2ar/generated_predictions.jsonl`
- `saves/<exp>/eval_en2ar/metrics.json`
- `saves/<exp>/eval_ar2en/generated_predictions.jsonl`
- `saves/<exp>/eval_ar2en/metrics.json`

## Phase 3 — Serving

**Goal:** make the model usable through an API and web UI.

### What happens
- **vLLM model server** (`serving/run_vllm.sh`)
  - Serves the model as an OpenAI-compatible endpoint: `/v1/chat/completions`.
  - Exposes the model name as `masri` on port `8080`.
  - Runs on a GPU machine (this project used **2x T4 GPUs**).
- **FastAPI app + UI** (`api/`, `ui/`)
  - Web UI for translation and TTS playback.
  - API endpoints for translation, speech, health, and metrics.
- **Optional merge** (`configs/merge.yaml`)
  - Exports a LoRA adapter into a standalone model for deployment.

> [!NOTE]
> Merging is optional. For evaluation, loading the base model + LoRA adapter is enough. Do not apply a LoRA adapter on top of an already-merged model.

### Run

```bash
# 1) Optional: merge LoRA into a standalone model
llamafactory-cli export configs/merge.yaml \
  export_dir=saves/qwen2.5-1.5b-masri-translation \
  export_hub_model_id=${merged_hub_model_id}
```

```bash
# 2) Start vLLM (GPU machine)
bash serving/run_vllm.sh your-hf-username/qwen2.5-1.5b-masri-translation
```

```bash
# 3) Configure the API
cp api/.env.example api/.env
# Set at minimum:
# LLM_URL=http://localhost:8080/v1/chat/completions
LLM_MODEL=masri
```

```bash
# 4) Run API + UI locally
pip install -e ".[serve]"
cd api
PYTHONPATH=.. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open:
- UI: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- Metrics: `http://localhost:8000/metrics`

### API endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Web UI |
| `/health` | GET | Checks LLM backend reachability |
| `/translate` | POST | Translates text (`en2ar` / `ar2en`), returns text + latency/token stats |
| `/speak` | POST | Synthesizes Egyptian Arabic speech (`mp3`) |
| `/metrics` | GET | Prometheus metrics |

## Phase 4 — Production Run (All Services)

**Goal:** run the complete system together with monitoring, alerts, and load testing.

### What happens
- **Docker Compose stack** (`docker/docker-compose.yml`)
  - `api`: FastAPI + UI
  - `prometheus`: scrapes API metrics
  - `grafana`: dashboards
  - `alertmanager`: alert routing
  - `alert-sink`: local webhook receiver (dev default)
  - `locust`: optional load generator (`--profile load`)
- **Monitoring** (`monitoring/`)
  - Tracks request volume, errors, latency, TTFT, token timing/speed, and TTS performance.
  - Includes alert rules for API down, 5xx rate, high latency, TTFT spikes, token gaps, and upstream errors.
- **Load testing** (`loadtest/locustfile.py`)
  - Simulates mixed traffic to `/translate` (EN→AR and AR→EN) and `/speak`.

### Run

```bash
# 1) Start the full stack
cp api/.env.example api/.env
cp docker/.env.example docker/.env   # optional

docker compose -f docker/docker-compose.yml up --build
```

| Service | URL |
|---|---|
| UI + API | `http://localhost:8000` |
| Prometheus | `http://localhost:9090` |
| Alertmanager | `http://localhost:9093` |
| Grafana | `http://localhost:3000` (admin / `GRAFANA_ADMIN_PASSWORD`, default `admin`) |

```bash
# 2) Run load test (local)
pip install -r loadtest/requirements.txt
locust -f loadtest/locustfile.py --host http://localhost:8000
```

```bash
# Headless example
locust -f loadtest/locustfile.py --host http://localhost:8000 \
  --headless -u 3 -r 1 -t 3m --csv results/u3_3m
```

```bash
# Optional: include Locust in Docker
docker compose -f docker/docker-compose.yml --profile load up --build
```

## DVC Pipeline (Optional End-to-End)

The DVC pipeline wires the main stages together:

`prepare -> train -> merge_lora -> predict_en2ar/predict_ar2en -> metrics -> judge`

```bash
dvc repro
```

Configure `params.yaml` before running.

## Configuration Reference

### Root `.env` (training/eval/judge)

- `DATA_NAME`, `BASE_MODEL_ID`, `MAX_SEQUENCE_LENGTH`
- `HF_TOKEN`, `WANDB_API_KEY`, `PROJECT_NAME`
- `VAL_SIZE`, `TEST_SIZE`
- `GROQ_API_KEY`, `JUDGE_MODEL` (for judge)

### `api/.env` (serving)

- `LLM_URL`, `LLM_MODEL` (OpenAI-compatible vLLM endpoint)
- `LLM_TIMEOUT`, `MAX_NEW_TOKENS`, `REPETITION_PENALTY`
- `TTS_BACKEND` (`tinyvoca` / `edge` / `stub`), `TTS_VOICE`, `TTS_CACHE_DIR`, `TTS_MAX_TEXT_LENGTH`
- `TINYVOCA_MODEL_DIR`, `TINYVOCA_VOICE`, `TINYVOCA_THREADS`
- `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`

## Development

Run tests and lint:

```bash
pytest -v
ruff check .
ruff format --check .
```

CI runs Ruff and pytest on pushes and pull requests to `main`/`master`.

> [!TIP]
> If you use the TinyVoca backend outside Docker, install the optional extra: `pip install -e ".[serve,tinyvoca]"`.

## Notes

- The API expects an OpenAI-compatible LLM endpoint (`/v1/chat/completions`).
- For evaluation, base model + LoRA adapter is sufficient; merging is only needed for a standalone deployed model.
- TTS defaults to **TinyVoca** for offline Egyptian Arabic speech. Use `TTS_BACKEND=edge` for Microsoft Edge TTS or `TTS_BACKEND=stub` for silent audio.
