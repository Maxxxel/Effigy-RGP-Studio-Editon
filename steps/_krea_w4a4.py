"""Optional Krea 2 Turbo W4A4, in its pinned Windows Nunchaku environment.

Encode all prompts, release Qwen, sample one image at a time, release the
transformer, then decode with the tiled VAE. Only embeddings and latents cross
these stages, on the CPU. The child exits before foreground extraction starts.
"""

import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from subprocess import DEVNULL, PIPE, STDOUT, run
from tempfile import TemporaryDirectory

from PIL import Image

from tools import install_krea_w4a4 as runtime


def generate_many(
    prompts: list[str],
    seed: int,
    width: int = 1024,
    height: int = 1024,
    steps: int = 8,
    *,
    work_dir: Path,
) -> tuple[list[Image.Image], dict]:
    """Generate up to four candidates in one child; no ML imports in the caller."""
    from steps._common import StepError, budget_gb

    if (
        not isinstance(prompts, list)
        or not 1 <= len(prompts) <= 4
        or any(not isinstance(p, str) or not p.strip() or "\0" in p for p in prompts)
        or type(seed) is not int
        or not 0 <= seed <= 2**53 - len(prompts)
        or any(type(n) is not int or not 256 <= n <= 1024 or n % 64 for n in (width, height))
        or type(steps) is not int
        or not 1 <= steps <= 50
    ):
        raise StepError(
            "bad_params", "Invalid W4A4 prompts, seed, size (256–1024, multiples of 64) or steps."
        )
    models = Path(os.environ.get("EFFIGY_MODELS") or runtime.ROOT / "models").resolve()
    base = models / runtime.BASE
    model = models / runtime.MODEL
    required = [model] + [base / path for path in runtime._BASE_FILES if path != "LICENSE.pdf"]
    if not runtime.ready() or not all(path.is_file() for path in required):
        raise StepError("missing_input", "Install Krea 2 Turbo W4A4 in Setup.")
    # The outer worker has its own CUDA context. Reserve space for it; the child
    # must receive the per-job cap even when --serve changed it after launch.
    limits = [14.0]
    try:
        for cap in (budget_gb(), os.environ.get("EFFIGY_VRAM_BUDGET_GB")):
            if cap is not None:
                value = float(cap)
                if not math.isfinite(value) or value <= 0.5:
                    raise ValueError
                limits.append(value - 0.5)
    except (TypeError, ValueError) as exc:
        raise StepError("bad_params", "Invalid W4A4 VRAM budget.") from exc
    request = {
        "base": str(base),
        "model": str(model),
        "prompts": prompts,
        "seed": seed,
        "width": width,
        "height": height,
        "steps": steps,
    }
    env = os.environ | {
        "EFFIGY_VRAM_BUDGET_GB": str(min(limits)),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        with TemporaryDirectory(dir=work_dir) as folder:
            spec = Path(folder).resolve() / "request.json"
            spec.write_text(json.dumps(request), encoding="utf-8")
            proc = run(
                [runtime.python_path(), "-m", "steps._krea_w4a4", spec],
                cwd=runtime.ROOT,
                env=env,
                stdin=DEVNULL,
                stdout=PIPE,
                stderr=STDOUT,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode:
                log = proc.stdout.strip()
                if "out of memory" in log.lower() or "OutOfMemoryError" in log:
                    raise StepError(
                        "oom",
                        "Krea W4A4 exceeded the VRAM budget. Try 512 px or Q6 with SSD offload.",
                    )
                detail = log.splitlines()[-1][-360:] if log else f"exit {proc.returncode}"
                raise StepError("failed", f"Krea W4A4 failed. {detail}")
            images = []
            for i in range(len(prompts)):
                with Image.open(spec.parent / f"image_{i}.png") as image:
                    if image.size != (width, height):
                        raise StepError("failed", "Krea W4A4 returned an image of the wrong size.")
                    images.append(image.convert("RGB"))
            metrics = json.loads(spec.with_suffix(".metrics.json").read_text(encoding="utf-8"))
            if not isinstance(metrics, dict) or any(
                type(v) not in (int, float) or not math.isfinite(v) or v < 0
                for v in metrics.values()
            ):
                raise StepError("failed", "Krea W4A4 returned invalid runtime metrics.")
    except (OSError, ValueError) as exc:
        raise StepError("failed", f"Krea W4A4 could not produce images. {exc}") from exc
    return images, metrics


def _release(torch) -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _encode(base, prompts, torch, pipeline_class):
    # None overrides prevent loading the full 24 GB transformer or the VAE.
    pipe = pipeline_class.from_pretrained(
        base, transformer=None, vae=None, local_files_only=True, torch_dtype=torch.bfloat16
    )
    pipe.text_encoder.to("cuda")
    embeddings = []
    for prompt in prompts:
        hidden, mask = pipe.encode_prompt(prompt=[prompt], device="cuda", num_images_per_prompt=1)
        embeddings.append((hidden.cpu(), mask.cpu()))
        del hidden, mask
    # Deleting the pipeline also removes its references to Qwen/tokenizer.
    del pipe
    _release(torch)
    return embeddings


def _sample(
    base, model, embeddings, seed, width, height, steps, torch, pipeline_class, quant_class
):
    start = time.perf_counter()
    transformer = quant_class.from_pretrained(
        model, device="cuda", torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe = pipeline_class.from_pretrained(
        base,
        transformer=transformer,
        text_encoder=None,
        tokenizer=None,
        vae=None,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    )
    # The pinned base's index sets is_distilled=True, which chooses Turbo's fixed
    # timestep shift. Fail rather than silently apply the base-model schedule.
    if not pipe.config.is_distilled:
        raise ValueError("The installed Krea base config is not the Turbo checkpoint.")
    pipe.set_progress_bar_config(disable=True)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    start = time.perf_counter()
    latents = []
    for i, (hidden, mask) in enumerate(embeddings):
        result = pipe(
            prompt_embeds=hidden.to("cuda"),
            prompt_embeds_mask=mask.to("cuda"),
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=torch.Generator("cpu").manual_seed(seed + i),
            output_type="latent",
        )
        latents.append(result.images.cpu())
        del result
    # Keeping only the image processor/unpacking helpers avoids a second heavy
    # model load. Clear BOTH references before the decoder is constructed.
    pipe.transformer = None
    del transformer
    _release(torch)
    return latents, pipe, load_seconds, time.perf_counter() - start


def _decode(base, latents, pipe, width, height, folder, torch, vae_class) -> None:
    vae = vae_class.from_pretrained(
        Path(base) / "vae", local_files_only=True, torch_dtype=torch.bfloat16
    )
    vae.enable_tiling()
    vae.to("cuda")
    if 2 ** len(vae.temperal_downsample) != pipe.vae_scale_factor:
        raise ValueError("Krea VAE scale does not match the sampled latent grid.")
    # Same latent denormalization as diffusers 0.40.0 Krea2Pipeline; the VAE is
    # deliberately loaded after the transformer's GPU allocations are released.
    mean = torch.tensor(vae.config.latents_mean, device="cuda", dtype=vae.dtype).view(
        1, vae.config.z_dim, 1, 1, 1
    )
    std = 1.0 / torch.tensor(vae.config.latents_std, device="cuda", dtype=vae.dtype).view(
        1, vae.config.z_dim, 1, 1, 1
    )
    for i, packed in enumerate(latents):
        latent = pipe._unpack_latents(packed.to(device="cuda", dtype=vae.dtype), height, width)
        decoded = vae.decode(latent / std + mean, return_dict=False)[0][:, :, 0]
        image = pipe.image_processor.postprocess(decoded, output_type="pil")[0]
        image.save(folder / f"image_{i}.png")
        del latent, decoded, image
    del vae, mean, std
    _release(torch)


def _peak_ram_gb() -> float:
    import psutil

    memory = psutil.Process().memory_info()
    if hasattr(memory, "peak_wset"):
        return memory.peak_wset / 2**30
    # Windows is the supported backend; keep CPU tests/research runnable on Linux.
    import resource

    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**30


def _infer(spec: Path) -> dict:
    import torch
    from diffusers import AutoencoderKLQwenImage, Krea2Pipeline
    from nunchaku.models.transformers.transformer_krea2 import NunchakuKrea2Transformer2DModel

    from steps._common import _cap_vram

    start = time.perf_counter()
    if (
        not torch.cuda.is_available()
        or torch.version.hip
        or torch.cuda.get_device_capability()[0] < 8
    ):
        raise RuntimeError("Krea W4A4 requires an NVIDIA Ampere or newer CUDA GPU.")
    _cap_vram()
    torch.cuda.reset_peak_memory_stats()
    request = json.loads(spec.read_text(encoding="utf-8"))
    base, model = request["base"], request["model"]
    width, height = request["width"], request["height"]
    with torch.inference_mode():
        phase = time.perf_counter()
        embeddings = _encode(base, request["prompts"], torch, Krea2Pipeline)
        encode_seconds = time.perf_counter() - phase
        latents, pipe, load_seconds, sample_seconds = _sample(
            base,
            model,
            embeddings,
            request["seed"],
            width,
            height,
            request["steps"],
            torch,
            Krea2Pipeline,
            NunchakuKrea2Transformer2DModel,
        )
        del embeddings
        phase = time.perf_counter()
        _decode(base, latents, pipe, width, height, spec.parent, torch, AutoencoderKLQwenImage)
        decode_seconds = time.perf_counter() - phase
    return {
        "seconds_encode": encode_seconds,
        "seconds_load": load_seconds,
        "seconds_sample": sample_seconds,
        "seconds_decode": decode_seconds,
        "seconds_total": time.perf_counter() - start,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_vram_gb": torch.cuda.max_memory_reserved() / 2**30,
        "peak_ram_gb": _peak_ram_gb(),
    }


if __name__ == "__main__":
    request_path = Path(sys.argv[1])
    request_path.with_suffix(".metrics.json").write_text(
        json.dumps(_infer(request_path), allow_nan=False), encoding="utf-8"
    )
