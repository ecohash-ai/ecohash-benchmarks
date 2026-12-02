#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
exec vllm serve /mnt/qwen/models/236dfdf285828023ca3bcd3f37366c58a3469b13 \
  --served-model-name qwen3.8-flash-next \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --max-model-len 524288 \
  --hf-overrides '{"text_config":{"rope_parameters":{"mrope_interleaved":true,"mrope_section":[11,11,10],"rope_type":"yarn","rope_theta":10000000,"partial_rotary_factor":0.25,"factor":2.0,"original_max_position_embeddings":262144}}}' \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 256 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --engram-config '{"cpu_offload":true}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"max_model_len":524288}' \
  --mamba-ssm-cache-dtype bfloat16 \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --host 0.0.0.0 \
  --port 8000
