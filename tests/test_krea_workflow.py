"""Local reference generation through the existing brief, ranking and prep stages."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from server import install, jobs, presets
from server.app import Install, install_models
from server.library import ApiError
from steps import brief, export, prep


def test_krea_opt_in(monkeypatch):
    assert all(not {"krea", "sfx"}.intersection(groups) for _, _, _, groups in install.PRESETS)
    monkeypatch.setattr(install, "install", lambda group, repair: SimpleNamespace(id=group))
    with pytest.raises(ApiError):
        install_models(Install(group="krea"))
    assert install_models(Install(group="krea", accept_krea_license=True)) == {"job_id": "krea"}


def test_memory_and_worker_switch(monkeypatch):
    job = jobs.Job("x", "concepts", None, {"generator": "krea"})
    monkeypatch.setattr(jobs, "_smi", lambda *args: [16303, 14336])
    monkeypatch.setattr(presets, "ram_gb", lambda: (31.7, 10))
    monkeypatch.setattr(jobs, "_resident", lambda job: False)
    assert jobs._key(job) != jobs._key(jobs.Job("x", "concepts", None, {}))
    assert presets.need_gb(job.step, job.params) == 12.5
    assert jobs._preflight(job)["suggest"] == {"disk": True}
    job.params["disk"] = True
    assert jobs._preflight(job) is None
    monkeypatch.setattr(jobs, "_resident", lambda job: True)
    job.params["disk"] = False
    assert jobs._preflight(job)["code"] == "oom"


def test_reference_ranking_to_prep(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from steps import _birefnet, _krea, concepts

    src, choices, dest = [tmp_path / p for p in ("brief", "concepts", "prep")]
    for p in (src, choices, dest):
        p.mkdir()
    brief.run("run", None, src, {"prompt": "small wooden cart", "category": "prop"})
    calls = []

    def generate(prompt, seed, width, height, steps, *, work_dir, disk):
        calls.append((seed, steps, disk))
        assert work_dir == choices and "wooden cart" in prompt
        return Image.new("RGB", (width, height), (73, 89, 111))

    mask = np.zeros((1024, 1024), np.float32)
    mask[120:880, 240:780] = 1
    monkeypatch.setattr(_krea, "generate", generate)
    monkeypatch.setattr(concepts, "_pipeline", lambda: pytest.fail("unexpected Z-Image"))
    monkeypatch.setattr(_birefnet, "load", object)
    monkeypatch.setattr(_birefnet, "matte", lambda *args: mask)
    result = concepts.run("run", src, choices, {"generator": "krea", "seed": 7, "disk": True})
    assert calls == [(i, 8, True) for i in range(7, 11)]
    assert result["metrics"]["generator"] == "krea"
    assert "krea/Krea-2-Turbo" in result["licenses"]
    export.credits(
        result["licenses"],
        yaml.safe_load((Path(export.ROOT) / "licenses.yaml").read_text(encoding="utf-8")),
    )
    (choices / "meta.json").write_text(json.dumps(result))
    prep.run("run", choices, dest, {"pick": 2})
    assert (dest / "image.png").is_file()
    assert json.loads((dest / "crop.json").read_text())["source"] == "cand_2.png"
