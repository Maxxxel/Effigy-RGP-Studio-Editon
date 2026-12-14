"""Direct3D V3 1.1 INT8 geometry pass on a fresh TRELLIS, Pixal3D or VecShape mesh.

Optional reference is a sibling normal version made from this model's prep image.
It guides only the refinement. The original colour volume remains the source for Bake.
"""

import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from steps._common import StepError, main, progress
from steps._mesh import write_glb
from tools.install_direct3d import (
    D3D_FOLDER,
    D3D_ID,
    D3D_REV,
    D3D_SOURCE,
    DINO3_FOLDER,
    DINO3_ID,
    DINO3_REV,
    SOURCE_STAMP,
    SOURCES,
)

STAGES = (512, 1024, 1536)


def _inputs(in_dir, multiview):
    import trimesh

    if not in_dir or not (Path(in_dir) / "meta.json").is_file():
        raise StepError("missing_input", "Generate a 3D model first.")
    src = Path(in_dir)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    name = {"trellis2": "hi.glb", "vecshape": "mesh.glb"}.get(meta.get("step"))
    parent = meta.get("parent") or ""
    if not name or not (src / name).is_file() or not re.fullmatch(r"[0-9]+_prep", parent):
        raise StepError(
            "missing_input", "Pick the original generated model before preparation or rigging."
        )
    prep = src.parent / parent
    paths = {"front": prep / "image.png"}
    if multiview:
        cameras = prep / "cameras.json"
        if not cameras.is_file():
            raise StepError(
                "missing_input", "Multiview needs a turnaround prepared with prep/views."
            )
        frames = json.loads(cameras.read_text(encoding="utf-8"))["frames"]
        for i, frame in enumerate(frames):
            side = frame["view"]
            if side == "front" and i == 0:
                continue
            if not i or side not in ("left", "right", "back") or side in paths:
                raise StepError(
                    "bad_params", "Expected front first, then distinct left, right or back views."
                )
            paths[side] = prep / f"view_{i}.png"
        if len(paths) == 1:
            raise StepError("missing_input", "No additional views found.")
    for path in paths.values():
        if not path.is_file():
            raise StepError("missing_input", f"Missing reference: {path.name}. Run prep again.")
        with Image.open(path) as image:
            if image.mode != "RGBA" or image.getchannel("A").getbbox() is None:
                raise StepError("missing_input", "Run prep to get a non-empty RGBA cut-out.")
    return trimesh.load(src / name, force="mesh", process=False), paths


def _reference(in_dir, paths, reference, out_dir):
    """Use a same-view normal prediction and restore the original foreground mask."""
    if not reference:
        return paths, {}
    src = Path(in_dir)
    folder = src.parent / reference
    if folder.is_symlink() or folder.resolve().parent != src.parent.resolve():
        raise StepError("bad_params", "The normal reference must be a version of this asset.")
    try:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise StepError(
            "missing_input", "Generate the normal reference from this prep image."
        ) from None
    prep = paths["front"].parent
    if meta.get("step") != "normal" or meta.get("parent") != prep.name:
        raise StepError(
            "bad_params", "The normal reference must use the model's original prep image."
        )
    image = folder / "image.png"
    if not image.is_file() and (folder / "normal.png").is_file():
        image = folder / "normal.png"
    if image.is_symlink() or not image.is_file():
        raise StepError("missing_input", "The normal reference image is missing.")
    try:
        with Image.open(paths["front"]) as original, Image.open(image) as normal:
            if normal.size != original.size:
                raise StepError(
                    "bad_params", "The normal reference must keep the original image size."
                )
            pixels = normal.convert("RGBA")
            pixels.putalpha(original.getchannel("A"))
    except (OSError, ValueError):
        raise StepError(
            "bad_params", "The normal reference must contain a readable image."
        ) from None
    conditioned = Path(out_dir) / "conditioning.png"
    pixels.save(conditioned)
    return {"front": conditioned}, meta


def _pipeline(stages):
    root = Path(os.environ.get("EFFIGY_MODELS", Path(__file__).resolve().parents[1] / "models"))
    weights, encoder = root / D3D_FOLDER, root / DINO3_FOLDER
    for path in (
        D3D_SOURCE / "direct3d/pipeline.py",
        weights / "model_index.json",
        encoder / "model.safetensors",
        *(weights / f"shape_transformers_{r}/model.safetensors" for r in stages),
    ):
        if not path.is_file():
            raise StepError(
                "missing_input",
                f"Missing {path.name}. Run install-direct3d.bat --resolution {stages[-1]}.",
            )
    try:
        installed = (D3D_SOURCE / SOURCE_STAMP).read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        installed = ""
    if installed != SOURCES["direct3d"][3]:
        raise StepError(
            "missing_input",
            "Update the Direct3D 1.1 runtime with install-direct3d.bat --only direct3d.",
        )
    sys.path.insert(0, str(D3D_SOURCE))
    import torch
    from direct3d import Direct3DV3Pipeline

    if not torch.cuda.is_available() or torch.version.hip:
        raise StepError("failed", "Direct3D V3 requires an NVIDIA CUDA GPU.")
    if not torch.cuda.is_bf16_supported():
        raise StepError("failed", "Direct3D V3 1.1 requires BF16 support on the selected GPU.")
    return Direct3DV3Pipeline.from_pretrained(
        str(weights),
        image_encoder=str(encoder.resolve()),
        torch_dtype=torch.bfloat16,
        stages=stages,
        offload="disk",
        local_files_only=True,
    ).to("cuda")


def _bounds(mesh):
    v, f = mesh.vertices, mesh.faces
    if (
        not len(v)
        or not len(f)
        or not np.isfinite(v).all()
        or f.min() < 0
        or f.max() >= len(v)
        or np.ptp(v[:, 1]) <= 0
    ):
        raise StepError("failed", "Invalid geometry. Try a different seed or reference.")
    return v.min(0), v.max(0)


def run(op, in_dir, out_dir, params):
    start = time.monotonic()
    res = params.get("resolution", 1024)
    steps = params.get("steps", 8)
    tokens = params.get("max_tokens", 75000)
    faces = params.get("target_faces", 200000)
    seed = params.get("seed", random.getrandbits(32))
    multiview = params.get("multiview", False)
    reference = params.get("reference")
    if (
        op not in ("run", "refine")
        or not all(type(v) is int for v in (res, steps, tokens, faces, seed))
        or res not in STAGES
        or not 1 <= steps <= 50
        or not 8192 <= tokens <= 150000
        or not 10000 <= faces <= 2000000
        or not 0 <= seed < 2**32
        or type(multiview) is not bool
        or (
            reference is not None
            and (
                not isinstance(reference, str)
                or not re.fullmatch(r"[0-9]+_normal", reference)
                or multiview
            )
        )
    ):
        raise StepError(
            "bad_params",
            "Use a Direct3D preset, a boolean multiview flag and an unsigned 32-bit seed. "
            "A normal reference must be a sibling normal version used with a single view.",
        )
    coarse, paths = _inputs(in_dir, multiview)
    paths, reference_meta = _reference(in_dir, paths, reference, out_dir)
    lo, hi = _bounds(coarse)
    stages = STAGES[: STAGES.index(res) + 1]
    progress(0.03, "Loading Direct3D V3 1.1 INT8")
    pipe = _pipeline(stages)

    def advance(stage, done, total):
        progress(
            0.05 + 0.85 * (stages.index(stage) + done / total) / len(stages),
            f"Direct3D V3 1.1 · {stage}³ · {done}/{total}",
        )

    mesh = pipe(
        image=paths["front"],
        coarse_mesh=coarse,
        background_removed=True,
        resolution=res,
        num_inference_steps=steps,
        guidance_scale=4.0,
        target_faces=faces,
        max_tokens=tokens,
        seed=seed,
        on_sampling_step=advance,
        views={k: v for k, v in paths.items() if k != "front"},
    )
    progress(0.92, "Restoring the original size and ground plane")
    # Each stage recentres/scales its input for voxelisation. Restore the height and base
    # centre in metres so the original generator's volume remains aligned for Bake.
    a, b = _bounds(mesh)
    scale = (hi[1] - lo[1]) / (b[1] - a[1])
    shift = ((lo + hi) - (a + b) * scale) / 2
    shift[1] = lo[1] - a[1] * scale
    vertices = mesh.vertices * scale + shift
    write_glb(Path(out_dir) / "mesh.glb", vertices, mesh.faces)
    outputs = {"mesh": "mesh.glb"}
    if reference:
        outputs["conditioning"] = "conditioning.png"
    if (Path(in_dir) / "ovoxel.npz").is_file():
        # Bake's high-poly normal source, in the same space as the new GLB.
        mesh.vertices = vertices
        mesh.export(Path(out_dir) / "hi_clean.ply")
        outputs["hi_clean"] = "hi_clean.ply"
    metrics = {
        "faces": len(mesh.faces),
        "resolution": res,
        "seed": seed,
        "steps": steps,
        "views": list(paths),
        "model_version": "1.1",
        "reference_mode": "normal" if reference else "image",
        "reference_version": reference,
        "seconds": round(time.monotonic() - start, 2),
    }
    if "torch" in sys.modules:
        import torch

        from steps._direct3d_attention import attention_backend

        metrics["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        metrics["attention_backend"] = attention_backend("cuda")
    return {
        "outputs": outputs,
        "metrics": metrics,
        "models": [
            {"id": D3D_ID, "revision": D3D_REV},
            {"id": DINO3_ID, "revision": DINO3_REV},
            *reference_meta.get("models", []),
        ],
        "licenses": list(
            dict.fromkeys(
                ["visualbruno/ComfyUI-Direct3D-V3", D3D_ID, DINO3_ID]
                + reference_meta.get("licenses", [])
            )
        ),
    }


if __name__ == "__main__":
    main(run)
