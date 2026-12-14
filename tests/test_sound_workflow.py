"""Local WAV staging, cue timing and game export, without any gated weights."""

import io
import json
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from server import jobs, library, soundrefs
from server.app import app
from steps import _sfx_model, _sound, export
from steps._common import StepError
from tests.test_foley import _leg, _write


def recording(rate=44100, seconds=0.5):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x11\x02" * round(rate * seconds))
    return buf.getvalue()


def test_upload_limits_and_job_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    asset = library.create_asset("Bird")["id"]
    route = f"/api/assets/{asset}/sound-reference"
    with TestClient(app) as c:
        assert c.put(route, content=recording(48000)).status_code == 400
        assert c.put(route, content=recording()[:-1]).status_code == 400
        assert c.put(route, content=recording(seconds=11)).status_code == 413
        token = c.put(route, content=recording()).json()["id"]
        f = soundrefs.path(asset, token)
        assert f.read_bytes() == recording()
        assert c.get(f"/files/{asset}/inbox/{f.name}").status_code == 404
        job = jobs.Job(asset, "export", None, {"sfx": {"prompt": "trill", "reference": token}})
        assert not jobs._light(job)
        job.status = "cancelled"
        jobs._run(job)
        assert not f.exists()
        second = c.put(route, content=recording()).json()["id"]
        assert c.delete(f"{route}/{second}").is_success
        assert not soundrefs.path(asset, second).exists()
        assert c.delete(f"{route}/invalid").status_code == 400


@pytest.fixture
def asset(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    name = library.create_asset("Bird")["id"]
    src = library.asset_dir(name) / "001_anim"
    src.mkdir()
    model = _write(
        src,
        {
            "Swing": [_leg("Left", [0, 1], [-60, 60])],
            "Idle": [_leg("Right", [0, 0.5, 1], [0, 3, 0])],
        },
    )
    meta = {
        "asset_id": name,
        "version": src.name,
        "licenses": [],
        "outputs": {"rigged_anim": model.name},
    }
    (src / "meta.json").write_text(json.dumps(meta))

    def blender(src, out, *args):
        (out / "bird.glb").write_bytes(src.read_bytes())
        return ["bird.glb"]

    monkeypatch.setattr(export, "blender_profile", blender)
    return src


def wav_data(path):
    with wave.open(str(path), "rb") as wav:
        assert wav.getparams()[:3] == (1, 2, 48000)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


@pytest.mark.parametrize("sync", ["feet", "once"])
def test_reference_cues_and_track(asset, monkeypatch, sync):
    token = soundrefs.put(asset.parent.name, recording())["id"]
    out = asset.parent / "002_export"
    spec = {
        "prompt": "single water droplet",
        "seconds": 0.5,
        "seed": 45,
        "sync": sync,
        "reference": token,
        "strength": 0.61,
    }
    if sync == "once":
        spec["at"] = 0.25

    def synth(prompt, seconds, seed, reference, strength, out):
        assert prompt == spec["prompt"] and seconds == 0.5 and seed == 45
        assert reference.read_bytes() == recording() and strength == 0.61
        return np.full(24000, 0.5, np.float32)

    monkeypatch.setattr(_sfx_model, "generate", synth)
    info = export.run("run", asset, out, {"profile": "godot", "sfx": spec})
    folder = out / "godot"
    assert len(wav_data(folder / "sound.wav")) == 24000
    raw = (folder / "sound.json").read_text()
    assert token not in raw
    swing, idle = json.loads(raw)["clips"]
    assert bool(idle["events"]) == (sync == "once")
    assert swing["events"][0]["file"] == "sound.wav"
    start = swing["events"][0]["time"]
    assert start == pytest.approx(0.5 if sync == "feet" else 0.25, abs=1 / 60)
    track = wav_data(folder / swing["mix"])
    assert len(track) == 48000 and np.flatnonzero(track)[0] == round(start * 48000)
    assert _sound.MODEL in info["licenses"]
    assert _sound.MODEL in (folder / "LICENSES.json").read_text()


def test_procedural_and_silent_clips(asset):
    info = export.run("run", asset, asset.parent, {"profile": "godot", "footsteps": "wood"})
    folder = asset.parent / "godot"
    swing, idle = json.loads((folder / "footsteps.json").read_text())["clips"]
    assert "mix" not in idle and "mix" in swing
    assert len(wav_data(folder / swing["mix"])) == 48000
    assert len([k for k in info["outputs"] if k.startswith("foot_")]) == 4


@pytest.mark.parametrize(
    "values",
    [
        {"prompt": ""},
        {"seconds": True},
        {"seconds": 11},
        {"seed": -1},
        {"strength": 1},
        {"reference": "../../file"},
        {"at": float("nan")},
        {"sync": "feet"},
    ],
)
def test_sound_rejects_invalid_params(tmp_path, values):
    with pytest.raises(StepError):
        _sound.validate({"prompt": "trill"} | values, tmp_path, "stone")


def test_final_log_after_asset_removal(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_LIBRARY", str(tmp_path))
    job = jobs.Job("gone", "export", None, {})
    job.status = "done"
    jobs._log(job, "end done")
    assert not (tmp_path / "gone").exists()
