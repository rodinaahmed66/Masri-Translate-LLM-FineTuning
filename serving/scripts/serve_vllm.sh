#!/usr/bin/env bash
# Run vLLM directly (Kaggle, WSL2 or Linux), without Docker.
set -euo pipefail
MODEL="${1:-rodinaahmed30/qwen2.5-1.5b-masri-translation}"
vllm serve "$MODEL" \
  --served-model-name masri \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.75 \
  --max-num-seqs 8 \
  --enforce-eager \
  --port 8080
