# Masri Translate

Fine-tune **Qwen2.5-1.5B-Instruct** to translate between **English** and **Egyptian Arabic** using LLaMA-Factory.

---

## 1. Quick summary

| Item | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Method | LoRA SFT (`r=64`, `alpha=128`, dropout `0.1`) |
| Dataset | `oddadmix/egyptian-arabic-english-translation-50k` |
| Directions | English → Egyptian Arabic, Egyptian Arabic → English |
| Evaluation size | 3000 held-out examples per direction |
| Reported metrics | sacreBLEU and chrF++ |

The fine-tuned adapter clearly outperforms the base model in both directions. See [Results](#6-results).

---

## 2. What this repo does

1. Downloads and cleans the parallel dataset.
2. Removes duplicates, invalid pairs and overly long examples.
3. Creates train, validation and two test files.
4. Converts training pairs into Alpaca format for LLaMA-Factory.
5. Trains a LoRA adapter.
6. Generates translations for both directions.
7. Scores them with BLEU and chrF++.

---

## 3. Setup

### 3.1 Install dependencies

Python **3.10+** is required. A CUDA GPU is strongly recommended.

```bash
python -m venv .venv
source .venv/bin/activate

pip install -e ".[dev,train,metrics]"
```

If you only want to run tests or read the code, this lighter install is enough:

```bash
pip install -e ".[dev]"
```

### 3.2 Create your `.env` file

```bash
cp .env.example .env
```

Then fill it in:

```dotenv
DATA_NAME="oddadmix/egyptian-arabic-english-translation-50k"
BASE_MODEL_ID="Qwen/Qwen2.5-1.5B-Instruct"
TOKENIZER_MAX_LENGTH=1024

WANDB_API_KEY="your-wandb-key"
HF_TOKEN="your-huggingface-token"
PROJECT_NAME="masri-translation"

VAL_SIZE=0.03
TEST_SIZE=0.1
```

Set the experiment in `params.yaml` (used by DVC):

```yaml
exp: exp11
hub_model_id: your-hf-username/qwen2.5-1.5b-masri-translation
```

---

## 4. Run the pipeline

### Step 1 — Prepare the data

```bash
python -m src.prepare
```

This creates:

```text
data/train.json
data/val.json
data/test_en2ar.json
data/test_ar2en.json
```

These files are gitignored because they are generated locally.

### Step 2 — Train the LoRA adapter

```bash
llamafactory-cli train configs/train.yaml output_dir=saves/${exp}/lora run_name=${exp} hub_model_id=${hub_model_id}
```

The adapter is saved to:

```text
saves/${exp}/lora
```

### Step 3 — Generate translations

```bash
llamafactory-cli train configs/eval_en2ar.yaml adapter_name_or_path=saves/${exp}/lora output_dir=saves/${exp}/eval_en2ar
llamafactory-cli train configs/eval_ar2en.yaml adapter_name_or_path=saves/${exp}/lora output_dir=saves/${exp}/eval_ar2en
```

> Prediction also uses `llamafactory-cli train` because the eval configs contain `do_predict: true`. This is normal for LLaMA-Factory.

Both commands load:

```text
base model: Qwen/Qwen2.5-1.5B-Instruct
adapter:    saves/${exp}/lora
```

Decoding settings are identical for both directions:

```yaml
max_samples: 3000
do_sample: false
num_beams: 4
max_new_tokens: 1024
repetition_penalty: 1.05
fp16: true
```

### Step 4 — Compute BLEU and chrF++

```bash
python -m src.evaluate --exp ${exp}
```

This reads predictions from `saves/${exp}/eval_*/generated_predictions.jsonl`, prints the scores, and writes `metrics.json` next to each prediction file.

---

## 5. How to compare fine-tuned vs base fairly

Use the same test data and same decoding settings. The only difference should be the adapter.

| | Fine-tuned run | Base run |
|---|---|---|
| Model | base + LoRA adapter | base only |
| Config | `configs/eval_en2ar.yaml` / `eval_ar2en.yaml` | copy of those configs **without** `adapter_name_or_path` |
| Adapter line | `adapter_name_or_path=saves/${exp}/lora` | delete this line |
| Output folder | `saves/${exp}/eval_*` | e.g. `saves/base/eval_*` |
| Samples | 3000 | 3000 |
| Decoding | beams=4, no sampling | beams=4, no sampling |

Example for the base run:

```bash
cp configs/eval_en2ar.yaml configs/base_eval_en2ar.yaml
cp configs/eval_ar2en.yaml configs/base_eval_ar2en.yaml
```

Then in both new files:

1. delete the `adapter_name_or_path: ...` line
2. change `output_dir` to a new folder, e.g. `saves/base/eval_en2ar`

Then run:

```bash
python -m src.evaluate --exp base
```

### Do I need to merge LoRA weights?

**No, not for evaluation.** Your fine-tuned model is already `base + adapter`, which LLaMA-Factory loads automatically.

Merging is only useful if you want a standalone model folder that can be loaded without LLaMA-Factory. If you merge, evaluate the merged model **alone** and remove `adapter_name_or_path`. Do not apply the adapter again on top of merged weights.

---

## 6. Results

Evaluated on the held-out test sets with `max_samples=3000` per direction.

| Model | English → Egyptian Arabic BLEU | English → Egyptian Arabic chrF++ | Egyptian Arabic → English BLEU | Egyptian Arabic → English chrF++ |
|---|---:|---:|---:|---:|
| Base `Qwen/Qwen2.5-1.5B-Instruct` | 1.91 | 15.21 | 18.41 | 44.26 |
| Fine-tuned LoRA (`saves/exp10/lora`) | **36.39** | **59.75** | **48.72** | **67.20** |

### Extra LLaMA-Factory prediction metrics

These are printed during prediction. They are useful diagnostics, but the table above is the main result.

| Run | Direction | `predict_bleu-4` | ROUGE-1 | ROUGE-2 | ROUGE-L | Runtime |
|---|---|---:|---:|---:|---:|---:|
| Fine-tuned | Egyptian Arabic → English | 73.09 | 77.44 | 59.42 | 75.23 | 2:09:48 |
| Base | Egyptian Arabic → English | 44.70 | 50.34 | 28.26 | 46.06 | 2:53:36 |

> For final reported numbers, update these tables after each new run and consider evaluating the full test set instead of only 3000 samples.

---

## 7. Project structure

```text
configs/
  config.py          # reads settings from .env
  train.yaml         # LoRA training config
  eval_en2ar.yaml    # English -> Egyptian Arabic prediction
  eval_ar2en.yaml    # Egyptian Arabic -> English prediction
  merge.yaml         # merge LoRA into a standalone model

src/
  prepare.py         # builds train/val/test JSON files
  data.py            # cleaning, deduplication, splitting
  scheme.py          # converts pairs to Alpaca rows
  models.py          # tokenizer helpers
  evaluate.py        # BLEU and chrF++ scoring
  judge.py           # LLM-as-judge scoring

api/                 # FastAPI service (translate + speak) that also serves the UI
  app/               # config, routers, clients, TTS, observability
ui/                  # static single-page UI (HTML/CSS/JS), served by the API
serving/run_vllm.sh  # starts vLLM locally or on Kaggle
monitoring/          # Prometheus rules, Alertmanager config, Grafana dashboard
docker/              # docker-compose stack (api, prometheus, alertmanager, grafana)
loadtest/            # Locust load-test script

data/
  dataset_info.json  # LLaMA-Factory dataset registry

dvc.yaml             # optional DVC pipeline
tests/               # pytest tests
```

---

## 8. Run the API and UI

The UI is a static page served by the FastAPI app at `/`, so one process serves
both. The API also exposes `/health`, `/translate`, `/speak`, `/metrics` (for
Prometheus), and `/docs` (OpenAPI).

### 8.1 Prerequisite: a running LLM endpoint

The API talks to an OpenAI-compatible endpoint. Start vLLM (locally or on Kaggle)
and note its URL:

```bash
# serve the merged model, or point at a tunnel from Kaggle
serving/run_vllm.sh your-hf-username/qwen2.5-1.5b-masri-translation
```

`serving/run_vllm.sh` exposes the model as `masri`, which matches `LLM_MODEL` in
`api/.env.example`.

### 8.2 Configure the API

```bash
cp api/.env.example api/.env
```

Then set `LLM_URL` (and `LLM_MODEL` if you renamed the served model):

```dotenv
LLM_URL=https://your-tunnel.trycloudflare.com/v1/chat/completions
LLM_MODEL=masri
```

`TTS_BACKEND=tinyvoca` (the default) runs the offline
[`oddadmix/tiny-voca-neural-egyptian-code-switching`](https://huggingface.co/oddadmix/tiny-voca-neural-egyptian-code-switching)
model inside the API container: 23 MB, CPU-only, Egyptian Cairene with English
code-switching. The Docker image builds the `arz` espeak-ng fork and downloads
the checkpoint, so the first `docker compose up --build` needs internet; later
builds reuse the layer cache. `TINYVOCA_VOICE` selects `arzcs_male` (default)
or `arzcs_male`.

The speaker button in the UI works in both directions: English output is spoken
by the same Egyptian voice, so it is intelligible but carries an Egyptian accent
(Latin words are mapped to Egyptian phonemes).

`TTS_BACKEND=edge` uses Microsoft Edge's Arabic voices instead (online, no API
key, but an unofficial endpoint with no SLA). `TTS_BACKEND=stub` returns a silent
WAV for offline tests. Langfuse is optional — leave the keys blank to disable it.

### 8.3 Run locally

```bash
pip install -e ".[serve]"

cd api
PYTHONPATH=.. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open <http://localhost:8000> for the UI and
<http://localhost:8000/docs> for the API docs.

> `PYTHONPATH=..` lets the API import the shared prompts from `src/` when it is
> started from `api/`. Without it you get `ModuleNotFoundError: No module named
> 'prompts'`.

### 8.4 Run with Docker

```bash
cp api/.env.example api/.env        # required by docker/docker-compose.yml
cp docker/.env.example docker/.env  # optional: Grafana/Alertmanager overrides

docker compose -f docker/docker-compose.yml up --build
```

| Service | URL |
|---|---|
| UI + API | <http://localhost:8000> |
| Prometheus | <http://localhost:9090> |
| Alertmanager | <http://localhost:9093> |
| Alert webhook sink | <http://localhost:8081> |
| Grafana | <http://localhost:3000> (admin / `GRAFANA_ADMIN_PASSWORD`, default `admin`) |

Prometheus scrapes the API and routes firing rules to Alertmanager. By default
alerts go to the bundled `alert-sink`; set `ALERTMANAGER_WEBHOOK_URL` in
`docker/.env` (Slack/PagerDuty/generic webhook) to deliver them somewhere real.

---

## 9. Tests and linting

```bash
pytest -v
ruff check .
ruff format --check .
```

CI runs the same lint and test checks on pushes and pull requests to `main` / `master`.
