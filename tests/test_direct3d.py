import json
import sys
from types import SimpleNamespace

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
        {"reference": "../001_normal"},
        {"reference": ""},
        {"reference": 1},
        {"reference": "001_normal", "multiview": True},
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


def test_native_attention_includes_ampere_and_handles_missing_kernel(monkeypatch):
    pytest.importorskip("torch")
    from steps import _direct3d_attention as attn

    monkeypatch.setattr(attn, "varlen_attn", lambda *a: None)
    monkeypatch.setattr(attn.torch.backends.cuda, "is_flash_attention_available", lambda: True)
    monkeypatch.setattr(attn.torch.cuda, "get_device_capability", lambda device: (8, 6))
    assert attn.attention_backend("cuda") == "pytorch_varlen"
    assert attn.attention_backend("cpu") == "pytorch_sdpa"
    monkeypatch.setattr(attn.torch.cuda, "get_device_capability", lambda device: (7, 5))
    assert attn.attention_backend("cuda") == "pytorch_sdpa"
    monkeypatch.setattr(attn.torch.cuda, "get_device_capability", lambda device: (8, 6))
    monkeypatch.setattr(attn, "varlen_attn", None)
    assert attn.attention_backend("cuda") == "pytorch_sdpa"


def _normal_case(tmp_path):
    prep, src, reference, out = [
        tmp_path / name for name in ("001_prep", "002_trellis2", "003_normal", "004_direct3d")
    ]
    for folder in (prep, src, reference, out):
        folder.mkdir()
    original = Image.new("RGBA", (8, 8), (230, 15, 20, 200))
    original.putpixel((0, 0), (0, 0, 0, 0))
    original.save(prep / "image.png")
    Image.new("RGB", (8, 8), (128, 128, 255)).save(reference / "image.png")
    trimesh.creation.box().export(src / "hi.glb")
    (src / "ovoxel.npz").write_bytes(b"original colour volume")
    (src / "meta.json").write_text(json.dumps({"step": "trellis2", "parent": prep.name}))
    meta = {
        "step": "normal",
        "parent": prep.name,
        "models": [{"id": "prs-eth/marigold-normals-v1-1", "revision": "test"}],
        "licenses": ["prs-eth/marigold-normals-v1-1"],
    }
    (reference / "meta.json").write_text(json.dumps(meta))
    return prep, src, reference, out, meta


def test_normal_reference_keeps_mask_colour_and_provenance(tmp_path, monkeypatch):
    prep, src, reference, out, meta = _normal_case(tmp_path)
    image_before = (prep / "image.png").read_bytes()

    def refine(**kw):
        with Image.open(kw["image"]) as conditioning, Image.open(prep / "image.png") as original:
            np.testing.assert_array_equal(conditioning.getchannel("A"), original.getchannel("A"))
            assert conditioning.getpixel((1, 1)) == (128, 128, 255, 200)
        assert not kw["views"]
        return trimesh.creation.box()

    monkeypatch.setattr(direct3d, "_pipeline", lambda stages: refine)
    result = direct3d.run("run", src, out, {"reference": reference.name})
    assert result["metrics"]["model_version"] == "1.1"
    assert result["metrics"]["reference_mode"] == "normal"
    assert result["metrics"]["reference_version"] == reference.name
    assert meta["models"][0] in result["models"]
    assert meta["licenses"][0] in result["licenses"]
    assert result["outputs"]["conditioning"] == "conditioning.png"
    assert (out / "hi_clean.ply").is_file()
    assert (prep / "image.png").read_bytes() == image_before
    assert (src / "ovoxel.npz").read_bytes() == b"original colour volume"


@pytest.mark.parametrize("invalid", ["parent", "step", "size"])
def test_unaligned_normal_reference_is_rejected_before_loading(invalid, tmp_path, monkeypatch):
    _, src, reference, out, meta = _normal_case(tmp_path)
    if invalid == "size":
        Image.new("RGB", (4, 8)).save(reference / "image.png")
    else:
        meta[invalid] = "other"
        (reference / "meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(direct3d, "_pipeline", lambda stages: pytest.fail("GPU should not load"))
    with pytest.raises(StepError) as err:
        direct3d.run("run", src, out, {"reference": reference.name})
    assert err.value.code == "bad_params"


def test_reference_does_not_follow_image_links(tmp_path, monkeypatch):
    prep, src, reference, out, _ = _normal_case(tmp_path)
    image = reference / "image.png"
    image.unlink()
    try:
        image.symlink_to(prep / "image.png")
    except OSError:
        pytest.skip("This system cannot create symlinks")
    monkeypatch.setattr(direct3d, "_pipeline", lambda stages: pytest.fail("GPU should not load"))
    with pytest.raises(StepError, match="reference image is missing"):
        direct3d.run("run", src, out, {"reference": reference.name})


def test_upgrade_requires_current_runtime_and_loads_bf16_offline(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("EFFIGY_MODELS", str(tmp_path))
    source = tmp_path / "source"
    monkeypatch.setattr(direct3d, "D3D_SOURCE", source)
    for path in (
        source / "direct3d/pipeline.py",
        tmp_path / direct3d.D3D_FOLDER / "model_index.json",
        tmp_path / direct3d.DINO3_FOLDER / "model.safetensors",
        tmp_path / direct3d.D3D_FOLDER / "shape_transformers_512/model.safetensors",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    with pytest.raises(StepError, match="Update the Direct3D 1.1 runtime"):
        direct3d._pipeline((512,))
    (source / direct3d.SOURCE_STAMP).write_text(direct3d.SOURCES["direct3d"][3])
    got = {}

    def load(folder, **kw):
        got.update(folder=folder, **kw)
        return SimpleNamespace(to=lambda device: device)

    monkeypatch.setitem(
        sys.modules,
        "direct3d",
        SimpleNamespace(Direct3DV3Pipeline=SimpleNamespace(from_pretrained=load)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    assert direct3d._pipeline((512,)) == "cuda"
    assert got["torch_dtype"] is torch.bfloat16
    assert got["offload"] == "disk"
    assert got["local_files_only"] and got["stages"] == (512,)
