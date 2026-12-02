# Qwen3.8 Flash Next on 4 and DeepSeek V4 Flash Vision on 8 RTX PRO 6000 cards

Measured on 2026-12-02 on EcoHash GPU instances in the Atlanta region, using the public GPU templates as shipped. Unlike the single-card tables in the README, these runs use several cards with tensor parallelism, and the load client ran on the same instance as the server, so network and gateway latency are excluded. These are speed tests; model quality was not evaluated.

EcoHash rents the GPUs these numbers were measured on. They are our own measurements, not an independent review.

## Setup

| | Qwen3.8 Flash Next | DeepSeek V4 Flash Vision |
|---|---|---|
| Model | `Qwen/Qwen3.8-Flash-Next-FP8` | `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` |
| Cards | 4 × RTX PRO 6000 Blackwell Server Edition (96 GB, 95.6 GiB reported) | 8 × the same card |
| Engine | vLLM 0.34.1rc1 (`vllm/vllm-openai:nightly`) | SGLang dev build `g40b3e15dd` (`lmsysorg/sglang:dev-dsv4-flash-vision`) |
| Parallelism | tensor parallel 4 | tensor parallel 8 |
| Speculative decoding | MTP, 3 draft tokens | DSPARK, block size 4 |
| KV cache | FP8 | FP8 |
| Memory setting | `--gpu-memory-utilization 0.90` | `--mem-fraction-static 0.80` |
| Context length | 524,288 tokens | 524,288 tokens |
| Memory used per card (`nvidia-smi`) | 84.4 GiB after load, 85.9 GiB at peak | 83.1 GiB after load, 91.8 GiB at peak |
| First response after instance start | 4 min 13 s | 6 min 36 s |
| Server command | [start script](data/multi-gpu-20261202/qwen38-flash-next-4gpu.start-server.sh) | [start script](data/multi-gpu-20261202/deepseek-v4-flash-8gpu.start-server.sh) |

The container image was already cached on the node in both runs, and the weights were on shared storage. The cards have no NVLink; they communicate over PCIe.

## Load profile

[`bench_llm_openai_compat.py`](bench_llm_openai_compat.py), Python standard library only. Streaming chat completions, temperature 0, `ignore_eos` so every request returns exactly 256 output tokens. Each prompt is a unique list of random words, so prefix caching does not help. Two target prompt sizes (1,024 and 8,192 tokens) at 1, 4, 16 and 64 concurrent requests. Across the measured rounds, Qwen averaged about 1.0K and 7.7K input tokens; DeepSeek averaged about 1.0K and 8.2K. The tables label the target sizes. Each profile has one warmup pass and three measured rounds; the tables report the median round. DeepSeek V4 Flash Vision was tested with text input only.

Random-word text is easy to predict, so speculative decoding may accept more draft tokens here than on real prompts.

## Qwen3.8 Flash Next, 4 cards

| Input token target | Concurrency | Output tok/s (aggregate) | TTFT p50 | Per-stream decode tok/s | OK / total |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1 | 195 | 102 ms | 208 | 24 / 24 |
| 1,024 | 4 | 460 | 166 ms | 133 | 24 / 24 |
| 1,024 | 16 | 996 | 330 ms | 77 | 96 / 96 |
| 1,024 | 64 | 1,659 | 754 ms | 33 | 384 / 384 |
| 8,192 | 1 | 150 | 548 ms | 224 | 24 / 24 |
| 8,192 | 4 | 255 | 1.1 s | 97 | 24 / 24 |
| 8,192 | 16 | 353 | 1.7 s | 33 | 96 / 96 |
| 8,192 | 64 | 407 | 4.8 s | 8 | 384 / 384 |

## DeepSeek V4 Flash Vision, 8 cards

| Input token target | Concurrency | Output tok/s (aggregate) | TTFT p50 | Per-stream decode tok/s | OK / total |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 1 | 148 | 152 ms | 164 | 24 / 24 |
| 1,024 | 4 | 436 | 393 ms | 132 | 24 / 24 |
| 1,024 | 16 | 803 | 733 ms | 66 | 96 / 96 |
| 1,024 | 64 | 1,301 | 1.9 s | 26 | 384 / 384 |
| 8,192 | 1 | 85 | 945 ms | 162 | 24 / 24 |
| 8,192 | 4 | 194 | 2.5 s | 89 | 24 / 24 |
| 8,192 | 16 | 246 | 5.1 s | 27 | 96 / 96 |
| 8,192 | 64 | 274 | 13.6 s | 6 | 384 / 384 |

The accompanying benchmark write-up reports **1,152 requests per model, with zero failures**. The round-level files linked below account for **1,056 successful measured requests per model**, excluding calibration and warmup. Those files do not account for the difference, and do not include individual request traces.

## Reading the numbers

- Aggregate output tok/s is total output tokens divided by wall time for the round, so it includes time spent on prefill. Per-stream decode tok/s excludes time to first token.
- Long prompts cost throughput. At 64 concurrent, moving from the short to the long prompt profile took Qwen3.8 Flash Next from 1,659 to 407 tok/s and DeepSeek V4 Flash Vision from 1,301 to 274 tok/s.
- The two tables are different models on different engines and card counts. They are not a scaling comparison.

## Limitations

- One run per configuration, with the template's default settings. Neither was tuned for peak throughput.
- Memory figures include each engine's KV-cache reservation, so they are not the minimum the model needs.
- Both engines were development builds. Newer builds will differ.
- Image input was not tested.

## Reproduce

Run on the instance, after the server answers on port 8000:

```bash
python3 llm/bench_llm_openai_compat.py --port 8000 --out results.json
```

The script needs `nvidia-smi` on the path for the memory and power samples.

## Data

- [Qwen3.8 Flash Next raw results](data/multi-gpu-20261202/qwen38-flash-next-4gpu.json) and [run log](data/multi-gpu-20261202/qwen38-flash-next-4gpu.bench.log)
- [DeepSeek V4 Flash Vision raw results](data/multi-gpu-20261202/deepseek-v4-flash-8gpu.json) and [run log](data/multi-gpu-20261202/deepseek-v4-flash-8gpu.bench.log)
