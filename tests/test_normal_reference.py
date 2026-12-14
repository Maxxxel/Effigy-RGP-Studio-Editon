"""Surface prediction preserves pixel alignment and the matte used by the geometry model."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from steps import normal
from steps._common import StepError


def prepared(tmp_path):
    src, out = tmp_path / "001_prep", tmp_path / "002_normal"
    src.mkdir()
    out.mkdir()
    alpha = np.zeros((32, 48), np.uint8)
    alpha[7:25, 16:34] = 192
    image = Image.new("RGBA", (48, 32), (200, 80, 20, 255))
    image.putalpha(Image.fromarray(alpha))
    image.save(src / "image.png")
    (src / "meta.json").write_text(json.dumps({"step": "prep", "parent": None}))
    return src, out, alpha


def test_normal_keeps_original_matte_and_resolution(tmp_path, monkeypatch):
    src, out, alpha = prepared(tmp_path)

    def predict(**kw):
        assert kw["image"].mode == "RGB" and kw["image"].size == (48, 32)
        assert np.array(kw["image"])[0, 0].tolist() == [255, 255, 255]
        assert kw["ensemble_size"] == 1 and kw["num_inference_steps"] == 4
        assert kw["processing_resolution"] == 768 and kw["match_input_resolution"]
        values = np.broadcast_to(np.array([0, 0.6, 0.8]), (1, 32, 48, 3))
        return SimpleNamespace(prediction=values)

    monkeypatch.setattr(normal, "_load", lambda: predict)
    meta = normal.run("run", src, out, {"seed": 7})
    with Image.open(out / "image.png") as image:
        pixels = np.asarray(image)
        assert image.size == (48, 32)
        assert np.array_equal(pixels[:, :, 3], alpha)
        assert pixels[16, 24].tolist() == [128, 204, 230, 192]
    assert meta["metrics"]["reference_prep"] == src.name
    assert meta["models"] == [{"id": normal.MODEL, "revision": normal.REVISION}]
    assert meta["licenses"] == [normal.MODEL]


@pytest.mark.parametrize("shape", [(32, 48, 3), (1, 16, 24, 3)])
def test_wrong_prediction_size_is_rejected(tmp_path, monkeypatch, shape):
    src, out, _ = prepared(tmp_path)
    monkeypatch.setattr(
        normal, "_load", lambda: lambda **kw: SimpleNamespace(prediction=np.ones(shape))
    )
    with pytest.raises(StepError, match="misaligned"):
        normal.run("run", src, out, {})
    assert not (out / "image.png").exists()


@pytest.mark.parametrize("value", [float("nan"), 0])
def test_bad_foreground_normals_are_rejected(tmp_path, monkeypatch, value):
    src, out, _ = prepared(tmp_path)
    prediction = np.full((1, 32, 48, 3), value)
    monkeypatch.setattr(
        normal, "_load", lambda: lambda **kw: SimpleNamespace(prediction=prediction)
    )
    with pytest.raises(StepError):
        normal.run("run", src, out, {})
    assert not (out / "image.png").exists()


def test_input_checks_run_before_loading_weights(tmp_path, monkeypatch):
    src, out, _ = prepared(tmp_path)
    monkeypatch.setattr(normal, "_load", lambda: pytest.fail("No weights should load"))
    for params in ({"steps": True}, {"resolution": 1024}, {"seed": -1}):
        with pytest.raises(StepError):
            normal.run("run", src, out, params)
    (src / "meta.json").write_text(json.dumps({"step": "upload", "parent": None}))
    with pytest.raises(StepError, match="prepared RGBA"):
        normal.run("run", src, out, {})
