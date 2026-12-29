#!/usr/bin/env bash
# Starts vLLM with every setting that matters written down. Leave it running in its own terminal.
set -euo pipefail
exec vllm serve "${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
  --host 127.0.0.1 --port 8000 \
  --dtype bfloat16 \
  --max-model-len 2048 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 2048 \
  --gpu-memory-utilization "${GPU_MEM:-0.80}" \
  --no-enable-prefix-caching \
  --generation-config vllm \
  --seed 0
