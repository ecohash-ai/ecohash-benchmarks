# Ming-Image-0.2-Design on one RTX PRO 6000

EcoHash tested the native BF16 pipeline on one NVIDIA RTX PRO 6000 Blackwell Server Edition in Atlanta on December 2, 2026. The model files and inference code are MIT licensed. [Model license](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design/blob/0d203f806e99f4979d26ea3d19f60a7bd4f2292b/LICENSE) · [Code license](https://github.com/inclusionAI/Ming-Image/blob/041945f5c36d20cbf0fc6debc0a810a747e19644/LICENSE)

| Output | Median latency | Range | Peak reserved VRAM | Completed |
| --- | ---: | ---: | ---: | ---: |
| 1024 × 1024 | 3.71 s | 3.704–3.794 s | 51.9 GiB | 12/12 |
| 2048 × 2048 | 25.54 s | 25.475–25.611 s | 66.2 GiB | 12/12 |

Timings cover one request inside the instance, from prompt processing to a decoded image at the requested size. They exclude downloads, model load, PNG file writes, and HTTP. The same BF16 pipeline stayed loaded for both sizes. Each size used two warmups and 12 measured requests with seeds 42–53, one request at a time. The prompt was “A red apple on a weathered wooden table, soft window light, photorealistic.” The run used 12 denoising steps, guidance 1, and eager attention for the language model. Peak reserved memory comes from PyTorch.

- [Per-request CSV](requests.csv)
- [Run metadata](run.json)
- [1024 × 1024 sample](apple-1024.png) · [2048 × 2048 sample](apple-2048.png)

The older image benchmark table uses end-to-end timing. These results use the local native pipeline only.

A separate reference-edit smoke test turned the red apple green but also changed the table texture. The edit is outside the timing table. [Input](apple-1024.png) · [Edited output](apple-edit-1024.png)

## Reproduce the run

Use one RTX PRO 6000 instance with the EcoHash GPU Base image for CUDA 12.8. Our run used Python 3.12.3, driver 580.105.08, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, transformers 4.57.1, and diffusers 0.36.0. The image tag was `public.ecr.aws/a2b7e2y7/ecolink/gpu-base:v0.1.2`. The registry’s Linux amd64 manifest for that tag when checked was `sha256:5f5d20229eb2f77e5230bc0196d73033b4975e8e1ff17d56bd2242aabc9b7b7e`.

Open the [EcoHash GPU Instance template](https://console.ecohash.com/templates/155) and launch a single card. The template automatically installs the runtime and runs an untimed 1024 × 1024 demo. Open the instance terminal and wait for `/workspace/ming-image/READY`. Alternatively, on the same base image, run `bash template-init.sh` from this directory.

Copy `benchmark.py` to the instance and run it once with a new output directory.

```sh
CUDA_VISIBLE_DEVICES=0 python benchmark.py --out /workspace/ming-run
```

The pinned [weight snapshot](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design/tree/0d203f806e99f4979d26ea3d19f60a7bd4f2292b) is about 53 GB. The template uses temporary instance storage, so copy out the results before ending the instance.

[Template demo image](template-demo-1024.png) · [2K product image](product-2048.png)
