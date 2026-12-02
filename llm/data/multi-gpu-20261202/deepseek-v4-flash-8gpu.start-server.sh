#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"
python3 -m sglang.launch_server \
  --model-path /mnt/deepseek/models/6821d6ad3681a4b137b066b76094fa82ebd0a380 \
  --served-model-name deepseek-v4-flash-vision-exp \
  --weight-loader-prefetch-checkpoints \
  --model-loader-extra-config '{"enable_multithread_load": true}' \
  --tp 8 \
  --context-length 524288 \
  --moe-runner-backend flashinfer_mxfp4 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 4 \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.80 \
  --chunked-prefill-size 8192 \
  --max-running-requests 256 \
  --reasoning-parser deepseek-v4 \
  --tool-call-parser deepseekv4 \
  --enable-metrics \
  --host 0.0.0.0 \
  --port 8000
