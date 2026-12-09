#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 on 1x RTX PRO 6000 (96 GB), flags from recipes.vllm.ai (rtx_pro_6000, FP8)
set -euo pipefail
source .venv/bin/activate
# FlashInfer kernels were fetched once with `flashinfer download-kernels` before the first start.
export VLLM_USE_RUST_FRONTEND=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
exec vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len auto \
  --disable-flashinfer-autotune \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --host 0.0.0.0 --port 8000
