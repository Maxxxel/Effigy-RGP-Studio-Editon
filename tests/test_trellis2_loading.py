"""Exercise the Fast loader and resident cache without torch or model downloads."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from engine.trellis2 import patches
from steps import trellis2


def test_fast_512_skips_both_1024_checkpoints_and_switches_back(tmp_path, monkeypatch):
    shared = {"shape_slat_flow_model_512", "sparse_structure_decoder", "tex_slat_decoder"}
    draft = {"tex_slat_flow_model_512"}
    high = {"shape_slat_flow_model_1024", "tex_slat_flow_model_1024"}
    models = {name: f"ckpts/{name}" for name in shared | draft | high}
    root = tmp_path / "TRELLIS.2-4B"
    root.mkdir()
    config = {"args": {"models": models, "image_cond_model": {"args": {}}}}
    (root / "pipeline.json").write_text(json.dumps(config))
    Image.new("RGB", (8, 8)).save(tmp_path / "image_rgb.png")
    loads = []

    def load(folder, name):
        args = json.loads((Path(folder) / name).read_text())["args"]
        loads.append(set(args["models"]))
        return SimpleNamespace(cuda=lambda: None, run=sample)

    def sample(image, pipeline_type, **kwargs):
        assert loads[-1] == shared | (draft if pipeline_type == "512" else high)
        raise trellis2.StepError("test", "sampling reached")

    monkeypatch.setattr(trellis2, "MODELS", tmp_path)
    monkeypatch.setattr(trellis2, "PIPES", {})
    monkeypatch.setattr(patches, "prepare", lambda models: None)
    monkeypatch.setitem(
        sys.modules,
        "trellis2.pipelines",
        SimpleNamespace(Trellis2ImageTo3DPipeline=SimpleNamespace(from_pretrained=load)),
    )
    cuda = SimpleNamespace(empty_cache=lambda: None, is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(
        sys.modules,
        "steps._bake",
        SimpleNamespace(bake_volume=None, rasterize_uv=None, write_glb=None),
    )

    for variant in ("1024_cascade", "512", "512", "1024_cascade"):
        with pytest.raises(trellis2.StepError, match="sampling reached"):
            trellis2._run("generate", tmp_path, tmp_path, {"pipeline_type": variant})
        assert len(trellis2.PIPES) == 1
    assert loads == [shared | high, shared | draft, shared | high]
    assert json.loads((root / "pipeline.json").read_text()) == config
