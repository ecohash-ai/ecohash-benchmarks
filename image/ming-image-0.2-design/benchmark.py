"""Benchmark one warm BF16 Ming-Image pipeline using its native inference code."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace


PROMPTS = {
    "apple": "A red apple on a weathered wooden table, soft window light, photorealistic.",
    "poster": (
        "A print-ready portrait-style exhibition poster centered on a square canvas. "
        "Top left, the exact title 'NIGHT GARDEN' in clean white uppercase type. "
        "Under the title, the exact smaller line 'BOTANICAL STUDIES'. A single oversized "
        "purple iris crosses the lower half against a deep blue background. Crisp, restrained "
        "museum typography and generous margins. No other lettering."
    ),
    "product": (
        "E-commerce hero image for a matte lavender reusable water bottle. Three-quarter "
        "product view from slightly above, on a pale lilac plinth with a hard studio light "
        "from the upper left. Clean pale gray backdrop, realistic shadows and condensation. "
        "The bottle has no text or logos."
    ),
}
FIELDS = (
    "phase", "request", "prompt_id", "seed", "output_size", "seconds",
    "peak_allocated_mib", "peak_reserved_mib", "mode", "status", "error",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("/workspace/ming-image"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, choices=(1024, 2048), default=[1024, 2048])
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--prompt", choices=tuple(PROMPTS), default="apple")
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    if options.warmups < 0 or options.requests < 1:
        parser.error("use zero or more warmups and at least one measured request")
    if len(set(options.sizes)) != len(options.sizes):
        parser.error("specify each size at most once")

    sys.path.insert(0, str(options.work.resolve() / "upstream"))
    import torch
    import infer

    options.out.mkdir(parents=True, exist_ok=False)
    model_dir = options.work.resolve() / "weights"
    config = SimpleNamespace(
        dtype="bfloat16", attn_implementation="eager", device="cuda:0",
        device_map="balanced", num_gpus=1, processor=None,
    )
    profile = infer.load_checkpoint_capabilities(model_dir)
    sampling = profile.resolve_sampling_parameters(steps=None, cfg=None)
    prompt_hash = hashlib.sha256(PROMPTS[options.prompt].encode()).hexdigest()

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model, processor = infer.load_model_and_processor(model_dir, config)
    model.eval()
    torch.cuda.synchronize()
    metadata = {
        "gpu": torch.cuda.get_device_name(),
        "gpu_capacity_mib": torch.cuda.get_device_properties(0).total_memory // 2**20,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "dtype": config.dtype,
        "attention": config.attn_implementation,
        "steps": sampling.steps,
        "cfg": sampling.cfg,
        "load_seconds": round(time.perf_counter() - start, 3),
        "load_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "load_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "prompt": PROMPTS[options.prompt],
        "prompt_sha256": prompt_hash,
        "warmups_per_size": options.warmups,
        "planned_measured_requests_per_size": options.requests,
    }
    (options.out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)

    with (options.out / "requests.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for size in options.sizes:
            for index in range(-options.warmups, options.requests):
                phase = "warmup" if index < 0 else "measured"
                seed = options.seed + index
                row = {
                    "phase": phase, "request": index + 1, "prompt_id": options.prompt,
                    "seed": seed, "output_size": size, "status": "ok",
                }
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                try:
                    with torch.inference_mode():
                        images = infer.run_generation(
                            model, processor, profile, task="text-to-image",
                            prompt=PROMPTS[options.prompt], input_image=None,
                            resolution=size, width=size, height=size, sampling=sampling,
                            seed=seed, num_layers=1, dtype=torch.bfloat16,
                        )
                    torch.cuda.synchronize()
                    row["seconds"] = round(time.perf_counter() - start, 3)
                    image, = images
                    if image.size != (size, size):
                        raise ValueError(f"expected {size}x{size}, got {image.size}")
                    row["mode"] = image.mode
                    if index == 0:
                        image.save(options.out / f"{options.prompt}-{size}.png")
                except (RuntimeError, ValueError) as error:
                    row.update(status="error", error=str(error))
                row["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
                row["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
                writer.writerow(row)
                file.flush()
                print(json.dumps(row), flush=True)
                if row["status"] == "error":
                    return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
