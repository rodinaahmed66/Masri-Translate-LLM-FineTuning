#!/usr/bin/env bash
# Run vLLM directly (WSL2/Linux), without Docker. Tune flags for a 4 GB GPU.
set -euo pipefail
MODEL="${1:-rodinaahmed30/qwen2.5-1.5b-masri-W4A16}"
vllm serve "$MODEL" \
  --served-model-name masri \
  --dtype float16 \
  --max-model-len 1024 \
  --gpu-memory-utilization 0.75 \
  --max-num-seqs 8 \
  --enforce-eager \
  --port 8080
