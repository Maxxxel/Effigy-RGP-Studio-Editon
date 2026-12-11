import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from steps import direct3d
from steps._common import StepError


@pytest.mark.parametrize("step", ["vecshape", "trellis2"])
def test_geometry_preserves_base_size_and_views(step, tmp_path, monkeypatch):
    prep, src, out = tmp_path / "001_prep", tmp_path / ("002_" + step), tmp_path / "003_direct3d"
    for folder in (prep, src, out):
        folder.mkdir()
    Image.new("RGBA", (8, 8), "red").save(prep / "image.png")
    Image.new("RGBA", (8, 8), "blue").save(prep / "view_1.png")
    (prep / "cameras.json").write_text(
        json.dumps({"frames": [{"view": "front"}, {"view": "right"}]})
    )
    (src / "meta.json").write_text(json.dumps({"step": step, "parent": prep.name}))
    coarse = trimesh.creation.box(bounds=[[1, 2, 3], [2, 4, 6]])
    coarse.export(src / ("hi.glb" if step == "trellis2" else "mesh.glb"))
    if step == "trellis2":
        (src / "ovoxel.npz").touch()

    def predict(**kw):
        assert kw["background_removed"] and kw["seed"] == 0
        assert kw["views"] == {"right": prep / "view_1.png"}
        assert kw["num_inference_steps"] == 8
        kw["on_sampling_step"](1024, 8, 8)
        return trimesh.creation.box(extents=(1, 2, 3)).apply_scale(0.25)

    def load(stages):
        assert stages == (512, 1024)
        return predict

    monkeypatch.setattr(direct3d, "_pipeline", load)
    result = direct3d.run("run", src, out, {"multiview": True, "seed": 0})
    assert result["metrics"]["views"] == ["front", "right"]
    assert ("hi_clean" in result["outputs"]) == (step == "trellis2")
    for name in result["outputs"].values():
        np.testing.assert_allclose(trimesh.load(out / name, force="mesh").bounds, coarse.bounds)
    json.dumps(result)


def test_reject_before_loading(tmp_path):
    for invalid in (
        {"steps": False},
        {"resolution": 768},
        {"multiview": "yes"},
        {"max_tokens": 2},
        {"seed": -1},
        {"target_faces": 1},
    ):
        with pytest.raises(StepError) as error:
            direct3d.run("run", None, tmp_path, invalid)
        assert error.value.code == "bad_params"
    (tmp_path / "meta.json").write_text(json.dumps({"step": "vecshape", "parent": "../001_prep"}))
    (tmp_path / "mesh.glb").touch()
    with pytest.raises(StepError) as error:
        direct3d.run("run", tmp_path, tmp_path, {})
    assert error.value.code == "missing_input"


def test_packed_attention_matches_independent_windows():
    torch = pytest.importorskip("torch")
    if not hasattr(torch.nn.attention, "varlen"):
        pytest.importorskip("torch.nn.attention.varlen")
    from steps import _direct3d_attention as attn

    torch.manual_seed(13)
    sizes = [1, 3, 2, 4, 7, 3]
    offsets = torch.tensor([0, *np.cumsum(sizes)], dtype=torch.int32)
    packed = torch.randn(sum(sizes), 3, 2, 8)
    actual = attn.flash_attn_varlen_qkvpacked_func(packed, offsets, max(sizes))
    expected = torch.cat([attn.flash_attn_qkvpacked_func(x[None])[0] for x in packed.split(sizes)])
    torch.testing.assert_close(actual, expected)
    keys = torch.randn(len(sizes), 2, 2, 8)
    result = attn.flash_attn_varlen_kvpacked_func(
        packed[:, 0], keys, offsets, torch.arange(len(sizes) + 1), 7, 1
    )
    torch.testing.assert_close(result, keys[:, 1].repeat_interleave(torch.tensor(sizes), dim=0))
