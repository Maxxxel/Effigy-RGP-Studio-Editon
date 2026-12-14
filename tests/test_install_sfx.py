"""Exercise Setup and Repair without fetching Torch, a model or a Python interpreter."""

import re
import subprocess

import pytest

from tools import install_sfx as sfx


@pytest.mark.parametrize("windows,flavor", [(True, "cu126"), (False, "cpu")])
def test_official_source_and_torch_pair_are_pinned(windows, flavor):
    req = sfx._requirements(windows)
    assert "git+" not in req and "gradio" not in req and "[ui]" not in req
    source, torch, audio = [line for line in req.splitlines() if " @ " in line]
    assert re.search(r"Stability-AI/stable-audio-3/archive/[0-9a-f]{40}\.zip ", source)
    for line in (source, torch, audio):
        assert re.search(r" --hash=sha256:[0-9a-f]{64}$", line)
    for name, line in (("torch", torch), ("torchaudio", audio)):
        assert f"/whl/{flavor}/{name}-2.7.1%2B{flavor}-cp312-cp312-" in line
        assert ("win_amd64.whl" in line) == windows


def test_private_environment_and_repair(tmp_path, monkeypatch):
    monkeypatch.setattr(sfx, "ROOT", tmp_path)
    env = tmp_path / ".venv-sfx"
    env.mkdir()
    assert not sfx.ready()
    calls = []

    def run(args, **kwargs):
        assert kwargs["cwd"] == tmp_path
        calls.append(args)
        if "pip" in args:
            assert "--verify-hashes" in args and "-r" in args and "-" in args
            assert kwargs["input"].startswith("stable-audio-3 @ ")
        return subprocess.CompletedProcess(args, int(len(calls) == 3), "", "broken import")

    monkeypatch.setattr(sfx.subprocess, "run", run)
    sfx.ensure_runtime("bundled uv", repair=True)
    create, install, probe, reinstall, retry = calls
    assert create[:2] == ("bundled uv", "venv") and create[-1] == env
    assert "--allow-existing" in create and "3.12" in create
    assert install[:3] == ("bundled uv", "pip", "install")
    assert install[install.index("--python") + 1] == probe[0]
    assert probe[0].parent.parent == env and "StableAudioModel" in probe[-1]
    probe[0].parent.mkdir()
    probe[0].touch()
    assert sfx.ready()
    assert reinstall == (*install, "--reinstall") and retry == probe


def test_setup_failures_are_actionable(tmp_path, monkeypatch):
    monkeypatch.setattr(sfx, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="Stable Audio 3 setup failed"):
        sfx.ensure_runtime(str(tmp_path / "missing-uv"))
    failed = subprocess.CompletedProcess([], 1, "", "Hash mismatch")
    monkeypatch.setattr(sfx.subprocess, "run", lambda *a, **kw: failed)
    with pytest.raises(RuntimeError, match="Hash mismatch"):
        sfx.ensure_runtime("uv", repair=True)
