"""Live Codex-facing paths, without Blender, an AI model, or a login."""

import io
import json
import sys
import wave

import anyio
import pytest
from fastapi.testclient import TestClient

from server import jobs, library, pipelines
from server.app import app
from tests.test_mcp_server import call, session
from tools import connect_codex


def test_codex_registration_preserves_existing_servers(monkeypatch, tmp_path):
    monkeypatch.setattr(connect_codex, "ROOT", tmp_path)
    exe = tmp_path / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    script = tmp_path / "mcp" / "effigy_server.py"
    for f in [exe, script]:
        f.parent.mkdir(parents=True)
        f.touch()
    monkeypatch.setattr(connect_codex.shutil, "which", lambda name: "codex")
    calls = []
    rows = [{"name": "other"}]

    def run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[2] == "add":
            rows.append(
                {
                    "name": "effigy",
                    "enabled": True,
                    "transport": {"type": "stdio", "command": cmd[5], "args": cmd[6:]},
                }
            )
        return type("Result", (), {"stdout": json.dumps(rows if cmd[2] == "list" else rows[-1])})

    monkeypatch.setattr(connect_codex.subprocess, "run", run)
    assert connect_codex.main() == 0
    assert connect_codex.main() == 0
    rows[1]["enabled"] = False
    assert connect_codex.main() == 2
    assert sum(c[2] == "add" for c in calls) == 1
    assert rows[1]["transport"]["args"] == [str(script)]


def test_plan_and_reject_before_creating_asset(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    options = {"prompt": "bird", "sfx": {"prompt": "trill", "reference": "0" * 32}}
    body = {"recipe": "game-prop", "name": "Feather", "options": options}
    with TestClient(app) as client:
        plan = client.post("/api/pipelines", json=body | {"dry_run": True}).json()
        assert plan["status"] == "planned" and plan["pipeline_id"] is None
        assert client.post("/api/pipelines", json=body).status_code == 400
        for invalid in (
            {"steps": [{"step": "_echo"}]},
            {"steps": []},
            {"recipe": "strange"},
            {"recipe": "game-prop", "steps": []},
            {"parent": "x", "steps": [{"step": "brief"}]},
        ):
            assert (
                client.post("/api/pipelines", json=invalid | {"name": "Feather"}).status_code == 400
            )
        assert library.list_assets() == []


@pytest.mark.parametrize(
    ("body", "ready", "message"),
    [
        (
            {
                "recipe": "game-prop",
                "options": {"prompt": "tree", "refine": "balanced", "conditioning": "normal"},
            },
            {"resolution": 1024, "normals": False},
            "Install Surface normals for Direct3D",
        ),
        (
            {"recipe": "game-prop", "options": {"prompt": "tree", "refine": "detail"}},
            {"resolution": 512, "normals": True},
            "install-direct3d.bat --only direct3d --resolution 1024",
        ),
        (
            {"steps": [{"step": "direct3d", "params": {"resolution": 1536}}]},
            {"resolution": 1024, "normals": True},
            "install-direct3d.bat --only direct3d --resolution 1536",
        ),
    ],
)
def test_missing_refinement_models_fail_before_creating_asset(
    body, ready, message, tmp_path, monkeypatch
):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    body = body | {"name": "Tree"}
    with TestClient(app) as client:
        monkeypatch.setattr("server.app.geometry", lambda: pytest.fail("Dry runs need no models"))
        plan = client.post("/api/pipelines", json=body | {"dry_run": True})
        assert plan.status_code == 200 and plan.json()["status"] == "planned"
        monkeypatch.setattr("server.app.geometry", lambda: ready)
        response = client.post("/api/pipelines", json=body)
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "missing_input"
        assert message in response.json()["error"]["message"]
        assert library.list_assets() == []


def test_protect_active_pipeline(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    asset = library.create_asset("Model")["id"]
    monkeypatch.setattr(pipelines, "active", lambda x: x == asset)
    with TestClient(app) as client:
        assert client.delete("/api/assets/" + asset).status_code == 409
        assert library.get_asset(asset)["asset"]["name"] == "Model"


def test_live_stdio_full_control(live_server, tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path / "library"))
    monkeypatch.setenv("EFFIGY_MODELS", str(tmp_path / "models"))
    monkeypatch.setattr(jobs, "_python", lambda step: sys.executable)
    export_folder = tmp_path / "game"
    export_folder.mkdir()
    sample = tmp_path / "recording.wav"
    with wave.open(str(sample), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", "PCM"))
        wav.writeframes(b"\x80\x00" * 9600)

    async def go():
        async def use(s, tool, **kw):
            raw, data = await call(s, tool, **kw)
            assert not raw.is_error, raw.content
            return data

        async with session(live_server) as s:
            assert "sfx" in (await use(s, "studio_status"))["model_groups"]
            assert "clips" in await use(s, "list_clips")
            desc = await use(s, "describe_pipeline")
            plan = await use(s, "run_pipeline", **desc["example"])
            assert plan["status"] == "planned" and not library.list_assets()
            assert plan["steps"][-1]["on"] == plan["steps"][-2]["on"]
            assert (await use(s, "list_pipelines"))["pipelines"] == []
            # Real step subprocesses, real CLI transport and app. No CUDA weights.
            steps = [
                {"step": "brief", "params": {"prompt": "clay cup"}},
                {"step": "brief", "params": {"prompt": "blue cup"}},
            ]
            result = await use(s, "run_pipeline", name="Cup", steps=steps)
        async with session(live_server) as s:
            job = (await use(s, "list_pipelines", asset_id=result["asset_id"]))["pipelines"][0]
            assert job["pipeline_id"] == result["pipeline_id"]
            done = await use(s, "pipeline_status", pipeline_id=job["pipeline_id"], wait_s=20)
            assert done["status"] == "done", done
            aid = done["asset_id"]
            meta = await use(s, "get_version", asset_id=aid, version=done["version"])
            assert meta["parent"] == done["steps"][0]["version"]
            assert meta["params"]["prompt"] == "blue cup"
            ref = await use(s, "sound_reference", asset_id=aid, path=str(sample))
            pcm = library.asset_dir(aid) / "inbox" / f"sfx-{ref['id']}.wav"
            with wave.open(io.BytesIO(pcm.read_bytes())) as clip:
                assert clip.getparams()[:4] == (1, 2, 44100, 4410)
            # CPU-only copy from a completed export with a WAV, without running Blender.
            folder = library.new_version(aid, "export")
            (folder / "godot").mkdir()
            (folder / "godot" / "sound.wav").write_bytes(sample.read_bytes())
            library.write_meta(
                folder, None, {"profile": "godot"}, {"outputs": {"sound": "godot/sound.wav"}}
            )
            args = {"asset_id": aid, "version": folder.name, "to_folder": str(export_folder)}
            result = await use(s, "copy_export", **args)
            assert result["copied"] and not result["skipped"]
            assert (export_folder / "cup_godot" / "sound.wav").read_bytes() == sample.read_bytes()
            assert (await use(s, "copy_export", **args))["skipped"][0]["reason"] == "exists"

    anyio.run(go)
