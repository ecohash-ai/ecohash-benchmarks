#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0
work=/workspace/ming-image
mkdir -p "$work"
cd "$work"
exec > >(tee -a "$work/setup.log") 2>&1
code_rev=041945f5c36d20cbf0fc6debc0a810a747e19644
weights_rev=0d203f806e99f4979d26ea3d19f60a7bd4f2292b
python -m pip install --break-system-packages 'huggingface-hub==0.34.0'
HF_XET_HIGH_PERFORMANCE=1 python - "$weights_rev" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download("inclusionAI/Ming-Image-0.2-Design", revision=sys.argv[1],
                  local_dir="weights", ignore_patterns=["assets/*", "*.webp", "*.jpg", "*.png", "*.gif", "*.mp4"])
PY
if [[ ! -d upstream/.git ]]; then
    git init -q upstream
    git -C upstream remote add origin https://github.com/inclusionAI/Ming-Image.git
fi
git -C upstream sparse-checkout set --no-cone '/*.py' '/diffusion/' '/requirements.txt' '/LICENSE'
git -C upstream fetch --depth 1 --filter=blob:none origin "$code_rev"
git -C upstream checkout --detach "$code_rev"
sed -E '/^(torch|torchvision|transformer-engine\[pytorch\]|numpy)==/d' upstream/requirements.txt > runtime-requirements.txt
python -m pip install --break-system-packages -r runtime-requirements.txt 'numpy==1.26.4'
if [[ ! -s demo/image_00.png ]]; then
    python upstream/infer.py --model weights --task text-to-image --width 1024 --height 1024 --seed 42 \
        --prompt 'A museum poster titled NIGHT GARDEN in clean white text, a single purple iris against a deep midnight-blue background.' --output-dir demo
fi
python - <<'PY'
from PIL import Image
with Image.open('demo/image_00.png') as image:
    assert image.size == (1024, 1024), image.size
    image.verify()
PY
printf '%s\n' 'Ming-Image ready. First image: /workspace/ming-image/demo/image_00.png'
touch READY