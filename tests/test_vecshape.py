"""VecShape step contract without model weights or a CUDA runtime."""

import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from steps import vecshape
from steps._common import StepError


def test_vecshape_geometry_only(tmp_path, monkeypatch):
    prep, out = tmp_path / "001_prep", tmp_path / "002_vecshape"
    prep.mkdir()
    out.mkdir()
    Image.new("RGBA", (16, 16), "red").save(prep / "image.png")

    def infer(image, steps, seed):
        assert image.mode == "RGBA" and steps == 30 and seed == 0
        return trimesh.creation.box(bounds=[[2, -1, 1], [3, 1, 4]]), 4.5

    monkeypatch.setattr(vecshape, "_infer", infer)
    result = vecshape.run("generate", prep, out, {"seed": 0})
    assert result["outputs"] == {"mesh": "mesh.glb"}
    glb = trimesh.load(out / "mesh.glb", force="mesh")
    np.testing.assert_allclose(glb.bounds, [[-0.25, 0, -0.75], [0.25, 1, 0.75]])
    assert result["metrics"]["faces"] == 12 and result["metrics"]["peak_vram_gb"] == 4.5
    assert {model["id"] for model in result["models"]} <= set(result["licenses"])
    json.dumps(result)


def test_vecshape_rejects_invalid_inputs_before_loading(tmp_path):
    for params in ({"seed": -1}, {"seed": 2**32}, {"steps": 1}, {"steps": 51}, {"steps": 2.5}):
        with pytest.raises(StepError) as error:
            vecshape.run("run", tmp_path, tmp_path, params)
        assert error.value.code == "bad_params"
    for mode in ("RGB", "RGBA"):
        Image.new(mode, (16, 16)).save(tmp_path / "image.png")
        with pytest.raises(StepError) as error:
            vecshape.run("generate", tmp_path, tmp_path, {})
        assert error.value.code == "missing_input"
