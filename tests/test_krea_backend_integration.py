"""Krea W4A4 uses the normal concept, provenance and worker lifecycle paths without GPU inference."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from PIL import Image

from server import jobs, library
from steps import brief, export
from steps._common import StepError


def test_w4a4_candidates_keep_provenance_rankings_and_child_metrics(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from steps import _birefnet, _krea, _krea_w4a4, concepts
    from tools import install_krea_w4a4

    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path / "library"))
    asset = library.create_asset("Wooden cart")["id"]
    source = library.new_version(asset, "brief")
    intent = {"prompt": "small wooden cart", "category": "prop"}
    library.write_meta(source, None, intent, brief.run("run", None, source, intent))
    out = library.new_version(asset, "concepts")
    params = {"generator": "krea", "backend": "w4a4", "seed": 13, "n": 2}
    child_metrics = {
        "seconds_encode": 2.5,
        "seconds_sample": 10.0,
        "seconds_total": 12.5,
        "peak_vram_gb": 8.25,
        "reserved_vram_gb": 9.0,
        "peak_ram_gb": 14.5,
    }
    generated = []

    def generate_many(prompts, seed, width, height, steps, *, work_dir):
        assert work_dir == out and (seed, width, height, steps) == (13, 1024, 1024, 8)
        assert len(prompts) == 2 and all("small wooden cart" in p for p in prompts)
        generated.extend(prompts)
        return [
            Image.new("RGB", (width, height), (50 + i, 80, 110)) for i in range(2)
        ], child_metrics

    def load_foreground():
        assert len(generated) == 2, "Foreground extraction overlapped generation"
        return object()

    mask = np.zeros((1024, 1024), np.float32)
    mask[180:850, 150:860] = 1
    monkeypatch.setattr(_krea_w4a4, "generate_many", generate_many)
    monkeypatch.setattr(_krea, "generate", lambda *a, **k: pytest.fail("Q6 fallback"))
    monkeypatch.setattr(concepts, "_pipeline", lambda: pytest.fail("Z-Image fallback"))
    monkeypatch.setattr(_birefnet, "load", load_foreground)
    monkeypatch.setattr(_birefnet, "matte", lambda *args: mask)
    monkeypatch.setattr(concepts.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(concepts.torch.cuda, "max_memory_allocated", lambda: 3.25 * 2**30)
    monkeypatch.setattr(concepts.torch.cuda, "empty_cache", lambda: None)
    ticks = iter((100.0, 118.0))
    monkeypatch.setattr(concepts, "time", SimpleNamespace(time=lambda: next(ticks)))
    result = concepts.run("run", source, out, params)
    assert result["metrics"] == child_metrics | {
        "generator": "krea",
        "backend": "w4a4",
        "seed": 13,
        "seconds": 18.0,
        "mask_peak_vram_gb": 3.25,
    }
    assert result["models"] == [
        *({"id": repo, "revision": rev} for _, repo, rev, _, _ in install_krea_w4a4.PINNED),
        {"id": _birefnet.MODEL, "revision": _birefnet.REVISION},
    ]
    assert {"krea/Krea-2-Turbo", "sztlink/krea2-nunchaku", "nunchux-ai/nunchaku"} <= set(
        result["licenses"]
    )
    scores = json.loads((out / "scores.json").read_text())
    assert sorted(s["rank"] for s in scores.values()) == [1, 2]
    for i, prompt in enumerate(generated):
        assert scores[f"cand_{i}.png"]["seed"] == 13 + i
        assert scores[f"cand_{i}.png"]["prompt"] == prompt
        assert Image.open(out / f"cand_{i}.png").getpixel((0, 0)) == (50 + i, 80, 110)
    meta = library.write_meta(out, source.name, params, result)
    assert meta["provenance"] == "step" and meta["parent"] == source.name
    assert meta["params"] == params and meta["metrics"] == result["metrics"]
    _, rows = export.credits(
        meta["licenses"],
        yaml.safe_load((Path(export.ROOT) / "licenses.yaml").read_text(encoding="utf-8")),
    )
    assert {r["name"] for r in rows} == set(meta["licenses"])


@pytest.mark.parametrize(
    "params",
    [
        {"generator": "krea", "backend": "fp8"},
        {"generator": "zimage", "backend": "w4a4"},
        {"generator": "krea", "backend": "w4a4", "disk": True},
        {"generator": "krea", "backend": "w4a4", "disk": "false"},
    ],
)
def test_invalid_backend_is_rejected_before_brief_or_models(tmp_path, monkeypatch, params):
    pytest.importorskip("torch")
    from steps import _birefnet, _krea, _krea_w4a4, concepts

    def fail(*args, **kwargs):
        pytest.fail("Loaded a model for invalid backend parameters")

    monkeypatch.setattr(_krea_w4a4, "generate_many", fail)
    monkeypatch.setattr(_krea, "generate", fail)
    monkeypatch.setattr(concepts, "_pipeline", fail)
    monkeypatch.setattr(_birefnet, "load", fail)
    with pytest.raises(StepError) as error:
        concepts.run("run", None, tmp_path, params)
    assert error.value.code == "bad_params" and not list(tmp_path.iterdir())


def test_incomplete_w4a4_batch_stops_before_foreground_or_candidate_writes(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from steps import _birefnet, _krea_w4a4, concepts

    src, out = tmp_path / "brief", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    brief.run("run", None, src, {"prompt": "acorn"})
    monkeypatch.setattr(
        _krea_w4a4, "generate_many", lambda *a, **k: ([Image.new("RGB", (1024, 1024))], {})
    )
    monkeypatch.setattr(_birefnet, "load", lambda: pytest.fail("Incomplete images entered ranking"))
    with pytest.raises(StepError) as error:
        concepts.run("run", src, out, {"generator": "krea", "backend": "w4a4", "n": 2})
    assert error.value.code == "failed" and not list(out.iterdir())


def test_worker_changes_backend_only_after_previous_process_exits(tmp_path, monkeypatch):
    workers, killed = [], []

    class Process:
        def __init__(self):
            self.stdin, self.stdout = io.StringIO(), io.StringIO()
            self.dead = False

        def poll(self):
            return 0 if self.dead else None

        def wait(self):
            assert self.dead
            return 0

    def make_worker(job):
        assert all(w.proc.dead for w in workers), "Old backend remains alive while new one starts"
        worker = SimpleNamespace(key=jobs._key(job), proc=Process(), idle_free=None)
        workers.append(worker)
        return worker

    def kill(proc):
        proc.dead = True
        killed.append(proc)

    monkeypatch.setattr(jobs, "_worker", None)
    monkeypatch.setattr(jobs, "Worker", make_worker)
    monkeypatch.setattr(jobs, "_kill_tree", kill)
    monkeypatch.setattr(jobs, "_ram_settled", lambda: None)
    monkeypatch.setattr(jobs, "_free_gb", lambda: 14.0)
    monkeypatch.setattr(jobs, "publish", lambda *args: None)
    monkeypatch.setattr(jobs, "time", SimpleNamespace(sleep=lambda _: None))
    monkeypatch.setattr(jobs, "_read", lambda *args, **kwargs: ("RESULT", {"outputs": {}}))
    runs = [
        ({}, 0),
        ({"generator": "zimage"}, 0),
        ({"generator": "krea"}, 1),
        ({"generator": "krea", "backend": "q6"}, 1),
        ({"generator": "krea", "backend": "w4a4"}, 2),
        ({"generator": "krea", "backend": "w4a4", "seed": 44}, 2),
        ({"generator": "krea"}, 3),
        ({}, 4),
    ]
    for params, index in runs:
        job = jobs.Job("asset", "concepts", None, params)
        assert jobs._run_resident(job, None, tmp_path)[0] == "RESULT"
        assert len(workers) == index + 1 and jobs._worker is workers[index]
        request = json.loads(workers[index].proc.stdin.getvalue().splitlines()[-1])
        assert request["params"] == params
    assert len(killed) == 4
    jobs.evict()
    assert len(killed) == 5 and jobs._worker is None
