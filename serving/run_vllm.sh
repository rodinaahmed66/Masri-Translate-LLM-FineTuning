#!/usr/bin/env bash
# Run vLLM directly (local or Kaggle), without Docker.
set -euo pipefail
MODEL="${1:-your-hf-username/qwen2.5-1.5b-masri-translation}"
vllm serve "$MODEL" \
  --served-model-name masri \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.75 \
  --max-num-seqs 8 \
  --enforce-eager \
  --port 8080
