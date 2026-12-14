from server import install, jobs, library, machine, presets


def test_legion_recommendation_and_setup(monkeypatch, tmp_path):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    monkeypatch.setattr(
        machine, "_gpu", lambda: ("NVIDIA GeForce RTX 3080 Laptop GPU", 15.92, "610.0")
    )
    monkeypatch.setattr(machine, "_ram_gb", lambda: 31.7)
    monkeypatch.setattr(machine, "sm", lambda: 8.6)
    assert machine.check()[0]["recommended"] == "fast"
    assert not machine.legion(("RTX 3080 Laptop GPU", 8, "610.0"))
    assert not machine.legion(("RTX 5080 Laptop GPU", 16, "610.0"))
    for row in install.presets():
        assert "fast" in row["groups"]
        assert ("faithful" in row["groups"]) == (row["id"] == "everything")
    monkeypatch.setattr(jobs, "_smi", lambda *args: [16303])
    monkeypatch.setattr(jobs.threading.Thread, "start", lambda self: None)
    monkeypatch.setattr(jobs, "JOBS", {})
    asset = library.create_asset("Test")["id"]
    for request, want in [("best", "fast"), ("faithful", "faithful"), ("draft", "draft")]:
        job, _ = jobs.submit(asset, "trellis2", None, {"preset": request, "seed": 123})
        assert job.params == presets.PRESETS["trellis2"][want] | {"seed": 123}


def test_model_switches_and_gpu_checks(monkeypatch):
    keys = [
        jobs._key(jobs.Job("x", "trellis2", None, presets.PRESETS["trellis2"][p]))
        for p in ("draft", "fast", "retexture")
    ]
    assert keys == [("trellis2", "fast_512"), ("trellis2", "fast"), ("trellis2", "texture")]
    monkeypatch.setattr(jobs, "_smi", lambda *args: [16303, 12288])
    monkeypatch.setattr(presets, "ram_gb", lambda: (31.7, 18))
    normal = jobs.Job("x", "direct3d", None, presets.PRESETS["direct3d"]["balanced"])
    assert jobs._preflight(normal) is None
    assert normal.budget == 11.2
    assert not jobs._keeps_worker(normal)
    assert jobs._preflight(jobs.Job("x", "direct3d", None, {"resolution": 1536}))["code"] == "oom"
    monkeypatch.setattr(presets, "ram_gb", lambda: (31.7, 5))
    assert "RAM" in jobs._preflight(normal)["message"]
    assert "RAM" in jobs._preflight(jobs.Job("x", "vecshape", None, {}))["message"]


def test_optional_status_and_benchmark(tmp_path, monkeypatch):
    from server.app import geometry
    from tools import gpu_report
    from tools import install_direct3d as ext

    monkeypatch.setenv("EFFIGY_MODELS", str(tmp_path))
    monkeypatch.setattr(jobs, "venv_python", lambda venv: tmp_path / "python.exe")
    extra = {"normals": False, "version": "1.1"}
    assert geometry() == {"vecshape": False, "resolution": 0, **extra}
    (tmp_path / "python.exe").touch()
    for step in ("vecshape", "direct3d"):
        source = tmp_path / ("worker_" + step)
        monkeypatch.setitem(ext.SOURCES, step, (source, *ext.SOURCES[step][1:]))
        (source / step).mkdir(parents=True)
        (source / step / "pipeline.py").touch()
        (source / step / "__init__.py").touch()
        (source / "EFFIGY_SOURCE.sha256").write_text(ext.SOURCES[step][3])
        for _, _, folder, files in ext._models(step, 1024):
            for name in files:
                path = tmp_path / folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
    assert geometry() == {"vecshape": True, "resolution": 1024, **extra}
    (tmp_path / ext.D3D_FOLDER / "shape_transformers_1024/model.safetensors").unlink()
    assert geometry() == {"vecshape": True, "resolution": 512, **extra}
    (ext.SOURCES["direct3d"][0] / "EFFIGY_SOURCE.sha256").write_text("old source")
    assert geometry()["resolution"] == 0
    checks = {row[0]: row for row in gpu_report.PROBES}
    assert checks["direct3d"][-1] == "fast"
    assert {checks[k][2]["seed"] for k in ("draft", "fast", "vecshape", "direct3d")} == {7}
