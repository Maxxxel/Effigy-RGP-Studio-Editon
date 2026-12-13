"""Local Krea 2 Turbo via the pinned stable-diffusion.cpp CUDA executable."""

import os
from pathlib import Path
from subprocess import DEVNULL, PIPE, STDOUT, run
from tempfile import TemporaryDirectory

from PIL import Image

from steps._common import StepError, budget_gb
from tools import install_krea


def generate(
    prompt: str,
    seed: int,
    width: int = 1024,
    height: int = 1024,
    steps: int = 8,
    *,
    work_dir: Path | None = None,
    disk: bool = False,
) -> Image.Image:
    """Produce one reference. Each candidate has its own prompt and reproducible seed."""
    if type(disk) is not bool:
        raise StepError("bad_params", "Krea disk offload must be a boolean.")
    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or "\x00" in prompt
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(steps) is not int
        or not 1 <= steps <= 50
        or not all(type(s) is int and 256 <= s <= 2048 and s % 64 == 0 for s in (width, height))
    ):
        raise StepError(
            "bad_params",
            "Krea needs a prompt, unsigned seed, 1–50 steps and sizes 256–2048 in multiples of 64.",
        )
    root = Path(
        os.environ.get("EFFIGY_MODELS") or Path(__file__).resolve().parents[1] / "models"
    ).resolve()
    model, encoder, vae = (
        root / p for p in (install_krea.MODEL, install_krea.ENCODER, install_krea.VAE)
    )
    for path in (model, encoder, vae):
        if not path.is_file():
            raise StepError("missing_input", f"Missing {path.name}. Install Krea 2 Turbo in Setup.")
    try:
        exe = install_krea.ensure_runtime(root)
    except (OSError, ValueError) as e:
        raise StepError("missing_input", f"Repair Krea 2 Turbo in Setup. {e}") from e

    # The torch cap covers the parent only. Leave space for the second CUDA context.
    budget = min(14.0, (budget_gb() or 14.5) - 0.5)
    if budget <= 0:
        raise StepError("oom", "No GPU memory available for Krea 2 Turbo.")
    # Disk mode rereads the installed weights on demand. Leave mmap to the
    # default path, where cached pages can be reused between candidate runs.
    with TemporaryDirectory(dir=work_dir) as tmp:
        folder = Path(tmp).resolve()
        text, image = folder / "prompt.txt", folder / "result.png"
        text.write_bytes(prompt.encode("utf-8"))
        cmd = [
            exe,
            "--diffusion-model",
            model,
            "--llm",
            encoder,
            "--vae",
            vae,
            "--backend",
            "cuda0",
            *(["--params-backend", "disk"] if disk else ["--offload-to-cpu", "--mmap"]),
            "--max-vram",
            f"{budget:.2f}",
            "--max-ram",
            "4" if disk else "14",
            "--prompt-file",
            text,
            "--seed",
            str(seed),
            "--width",
            str(width),
            "--height",
            str(height),
            "--sampling-method",
            "euler",
            "--cfg-scale",
            "1",
            "--steps",
            str(steps),
            "--log-level",
            "warn",
            "--output",
            image,
        ]
        if max(width, height) > 1024:
            cmd.extend(["--vae-tiling", "--vae-tile-size", "512"])
        # Inherit the worker's process group so Effigy's Cancel kills sd-cli too.
        try:
            proc = run(
                cmd,
                cwd=exe.parent,
                stdin=DEVNULL,
                stdout=PIPE,
                stderr=STDOUT,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
        except OSError as e:
            raise StepError("failed", f"Could not launch Krea 2 Turbo. {e}") from e
        if proc.returncode:
            log = proc.stdout.strip()
            if any(
                s in log.lower()
                for s in ("out of memory", "failed to allocate", "cuda_error_out_of_memory")
            ):
                raise StepError(
                    "oom", "Krea 2 Turbo ran out of memory. Close other GPU applications."
                )
            if proc.returncode & 0xFFFFFFFF == 0xC0000135:
                log = "Missing DLL. Check the Microsoft Visual C++ 2015–2022 x64 runtime and repair Krea in Setup."
            if "backend 'cuda0' was not found" in log.lower():
                log = "CUDA is unavailable. Check the NVIDIA driver and repair Krea in Setup."
            raise StepError("failed", f"Krea 2 Turbo exited with {proc.returncode}. {log[-800:]}")
        try:
            with Image.open(image) as result:
                if result.size != (width, height):
                    raise StepError("failed", f"Krea returned unexpected dimensions {result.size}.")
                return result.convert("RGB")
        except OSError as e:
            raise StepError("failed", "Krea 2 Turbo produced no readable image.") from e
