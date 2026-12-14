"""A prep cut-out to an untextured mesh, using the self-contained INT8 VecShape port."""

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from steps._common import StepError, main, progress, trellis_to_library
from steps._mesh import write_glb
from tools.install_direct3d import (
    DINO2_FOLDER,
    DINO2_ID,
    DINO2_REV,
    VEC_FOLDER,
    VEC_ID,
    VEC_REV,
    VEC_SOURCE,
)


def _infer(image, steps, seed):
    root = Path(os.environ.get("EFFIGY_MODELS", Path(__file__).resolve().parents[1] / "models"))
    weights, encoder = root / VEC_FOLDER, root / DINO2_FOLDER
    for path in (
        VEC_SOURCE / "vecshape/pipeline.py",
        weights / "model_index.json",
        weights / "dit/model.safetensors",
        weights / "vea/model.safetensors",
        encoder / "model.safetensors",
    ):
        if not path.is_file():
            raise StepError("missing_input", f"Missing {path}. Run install-direct3d.bat.")

    sys.path.insert(0, str(VEC_SOURCE))
    import torch
    from vecshape import VecShapePipeline
    from vecshape.models.quant import set_matmul_mode

    class LocalPipeline(VecShapePipeline):
        def _model_file(self, filename):
            # The INT8 archive calls the decoder folder vea, its index calls it vae_decoder.
            return super()._model_file(filename.replace("vae_decoder/", "vea/", 1))

    if not torch.cuda.is_available() or torch.version.hip:
        raise StepError("failed", "VecShape requires an NVIDIA CUDA GPU.")
    progress(0.1, "Loading VecShape INT8")
    pipe = LocalPipeline.from_pretrained(weights, local_files_only=True).to("cuda")
    pipe.vision["model"] = str(encoder.resolve())
    pipe.grid.query_budget = 32768
    set_matmul_mode(pipe.dit, "fp16_accum")
    progress(0.2, "Encoding the foreground")
    # One evaluation per non-zero Euler interval. Report progress without synchronizing CUDA.
    count = 0

    def sampled(*_):
        nonlocal count
        count += 1
        label = f"Sampling {count}/{steps - 1}" if count < steps - 1 else "Decoding the surface"
        progress(0.2 + 0.55 * count / (steps - 1), label)

    pipe.dit.register_forward_hook(sampled)
    # The pipeline offloads the image encoder, DiT and decoder between phases.
    mesh = pipe(image, num_inference_steps=steps, seed=seed)
    return mesh, round(torch.cuda.max_memory_allocated() / 2**30, 2)


def run(op, in_dir, out_dir, params):
    start = time.monotonic()
    steps = params.get("steps", 30)
    seed = params.get("seed", random.getrandbits(32))
    if (
        op not in ("generate", "run")
        or type(steps) is not int
        or not 2 <= steps <= 50
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise StepError(
            "bad_params", "VecShape expects generate, 2–50 steps and a 32-bit unsigned seed."
        )
    if not in_dir or not (Path(in_dir) / "image.png").is_file():
        raise StepError("missing_input", "VecShape needs a cut-out from prep.")
    with Image.open(Path(in_dir) / "image.png") as image:
        if image.mode != "RGBA" or image.getchannel("A").getbbox() is None:
            raise StepError("missing_input", "Run prep to get a non-empty RGBA cut-out.")
        mesh, peak = _infer(image, steps, seed)

    progress(0.9, "Writing geometry")
    v, f = mesh.vertices, mesh.faces
    if (
        not len(v)
        or not len(f)
        or not np.isfinite(v).all()
        or f.min() < 0
        or f.max() >= len(v)
        or np.ptp(v[:, 1]) <= 0
    ):
        raise StepError(
            "failed", "VecShape returned invalid geometry. Try another seed or cut-out."
        )
    # VecShape and Direct3D already share glTF's +Y up, +Z front.
    frame = trellis_to_library(v.min(0), v.max(0), to_gltf=np.eye(4))
    write_glb(Path(out_dir) / "mesh.glb", v * frame[0, 0] + frame[:3, 3], f)
    return {
        "outputs": {"mesh": "mesh.glb"},
        "metrics": {
            "seconds": round(time.monotonic() - start, 2),
            "peak_vram_gb": peak,
            "faces": len(f),
            "seed": seed,
            "steps": steps,
            "frame": {"library": "gltf_yup_m", "to_library_from_source": frame.tolist()},
        },
        "models": [{"id": VEC_ID, "revision": VEC_REV}, {"id": DINO2_ID, "revision": DINO2_REV}],
        "licenses": ["Mstafa-awad/VecShape-ComfyUI-nodes", VEC_ID, DINO2_ID],
    }


if __name__ == "__main__":
    main(run)
