"""Aligned screen-space surface normals for Direct3D 1.1 from an RGBA prep version.

params: {seed: 7, steps: 4, resolution: 768}. Preserves the original image size and
foreground alpha. Direct3D reads this sibling version through params.reference.
The original colour reference remains the input to the coarse 3D generator.
Requires the optional normals group. Model CPU offload keeps only the active module on CUDA.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from steps._common import StepError, main, progress

MODEL = "prs-eth/marigold-normals-v1-1"
REVISION = "09cfdd258cb281fa006cf1afcd2284376d16687d"
FOLDER = "marigold-normals-v1-1"


def _load():
    import torch
    from diffusers import MarigoldNormalsPipeline

    root = Path(os.environ.get("EFFIGY_MODELS", Path(__file__).resolve().parents[1] / "models"))
    folder = root / FOLDER
    required = [
        "model_index.json",
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors",
        "text_encoder/model.fp16.safetensors",
    ]
    if not all((folder / f).is_file() for f in required):
        raise StepError("missing_input", "Install Surface normals for Direct3D in Setup.")
    cuda = torch.cuda.is_available()
    pipe = MarigoldNormalsPipeline.from_pretrained(
        str(folder),
        variant="fp16",
        torch_dtype=torch.float16 if cuda else torch.float32,
        use_safetensors=True,
        local_files_only=True,
    )
    if cuda:
        pipe.enable_model_cpu_offload()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def run(op, in_dir, out_dir, params):
    import torch

    seed, count, resolution = (
        params.get(k, v) for k, v in (("seed", 7), ("steps", 4), ("resolution", 768))
    )
    if (
        op != "run"
        or not all(type(v) is int for v in (seed, count, resolution))
        or not 0 <= seed < 2**32
        or not 1 <= count <= 20
        or resolution not in (512, 768)
    ):
        raise StepError(
            "bad_params", "Use resolution 512 or 768, 1–20 steps and an unsigned 32-bit seed."
        )
    src = Path(in_dir or "")
    if not in_dir or not (src / "meta.json").is_file() or not (src / "image.png").is_file():
        raise StepError("missing_input", "Surface normals need an RGBA prep version.")
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    with Image.open(src / "image.png") as im:
        if meta.get("step") != "prep" or im.mode != "RGBA" or im.width * im.height > 16_777_216:
            raise StepError("missing_input", "Use a prepared RGBA image of at most 16 megapixels.")
        image = im.copy()
    alpha = image.getchannel("A")
    if alpha.getbbox() is None:
        raise StepError("missing_input", "The prepared image has no foreground.")
    rgb = Image.new("RGBA", image.size, (255, 255, 255, 255))
    rgb.alpha_composite(image)
    started = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    progress(0.05, "Loading Marigold Normals 1.1")
    pipe = _load()
    try:
        progress(0.2, f"Predicting surface normals, {count} steps")
        with torch.inference_mode():
            result = pipe(
                image=rgb.convert("RGB"),
                num_inference_steps=count,
                ensemble_size=1,
                processing_resolution=resolution,
                match_input_resolution=True,
                batch_size=1,
                generator=torch.Generator("cpu").manual_seed(seed),
                output_type="np",
            ).prediction
        normals = np.asarray(result)
        w, h = image.size
        if normals.shape != (1, h, w, 3) or not np.isfinite(normals).all():
            raise StepError("failed", "The normals model returned an invalid or misaligned image.")
        normals = normals[0]
        length = np.linalg.norm(normals, axis=-1, keepdims=True)
        if np.any((length[..., 0] < 1e-6) & (np.asarray(alpha) > 0)):
            raise StepError("failed", "The normals model returned undefined foreground normals.")
        normals = normals / np.maximum(length, 1e-6)
        pixels = np.rint((normals * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
        output = Image.fromarray(pixels).convert("RGBA")
        output.putalpha(alpha)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        output.save(out / "image.png")
        metrics = {
            "reference_prep": src.name,
            "size": [w, h],
            "processing_resolution": resolution,
            "steps": count,
            "seed": seed,
            "seconds": round(time.monotonic() - started, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)
            if torch.cuda.is_available()
            else 0,
            "offload": torch.cuda.is_available(),
        }
    finally:
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    progress(1, "Aligned surface normals ready")
    return {
        "outputs": {"image": "image.png"},
        "metrics": metrics,
        "models": [{"id": MODEL, "revision": REVISION}],
        "licenses": [MODEL],
    }


if __name__ == "__main__":
    main(run)
