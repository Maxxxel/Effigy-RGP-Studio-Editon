"""Pin verification and isolated installation without downloads or CUDA."""

import hashlib
from pathlib import Path

import pytest

from tools import install_krea_w4a4 as setup


def test_runtime_pins_exclude_unquantized_transformer():
    assert {row[0] for row in setup.PINNED} == {"krea-w4a4"}
    base = setup.PINNED[0]
    assert all(not p.startswith("transformer/") for p in base[4]["allow_patterns"])
    assert "turbo.safetensors" not in base[4]["allow_patterns"]
    requirements = (setup.ROOT / "tools/krea_w4a4_requirements.txt").read_text()
    assert "torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl" in requirements
    assert "torchvision-0.23.0%2Bcu128-cp312-cp312-win_amd64.whl" in requirements
    assert "diffusers==0.40.0" in requirements and "transformers==5.18.0" in requirements
    assert setup.WHEEL.startswith("nunchaku-1.2.1+cu12.8torch2.8-")
    assert setup.MANIFEST[f"file:{setup.FOLDER}/runtime/{setup.WHEEL}"][""][1] == setup.WHEEL_SHA256


def test_setup_verifies_sources_keeps_other_environments_and_detects_tampering(
    tmp_path, monkeypatch
):
    requirements = (setup.ROOT / "tools/krea_w4a4_requirements.txt").read_bytes()
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(setup, "WINDOWS", True)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/krea_w4a4_requirements.txt").write_bytes(requirements)
    models = tmp_path / "models"
    source = models / setup.FOLDER / "runtime"
    source.mkdir(parents=True)
    patches = {}
    for path in setup._PATCHES:
        data = ("# test fixture " + path).encode()
        dest = source / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        patches[path] = (len(data), hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(setup, "_PATCHES", patches)
    (source / setup.WHEEL).write_bytes(b"wheel fixture")
    monkeypatch.setattr(setup, "WHEEL_SHA256", hashlib.sha256(b"wheel fixture").hexdigest())
    calls = []

    def run(*args):
        calls.append(args)
        if "venv" in args:
            setup.python_path().parent.mkdir(parents=True)
            setup.python_path().touch()

    monkeypatch.setattr(setup, "_run", run)
    setup.ensure_runtime("uv", models, repair=True)
    assert setup.ready()
    create, prerequisites, wheel, probe = calls
    assert create[-1] == tmp_path / ".venv-krea-w4a4"
    assert "--require-hashes" in prerequisites and "--reinstall" in prerequisites
    assert "--no-deps" in wheel and wheel[-1] == source / setup.WHEEL
    assert probe[0] == setup.python_path() and "NunchakuKrea2Transformer2DModel" in probe[-1]
    assert not (tmp_path / ".venv-ml").exists()
    assert (
        tmp_path / setup.ENVIRONMENT / "Lib/site-packages/nunchaku/KREA_PORT_LICENSE.txt"
    ).is_file()
    installed = tmp_path / setup.ENVIRONMENT / "Lib/site-packages" / next(iter(patches))
    installed.write_text("damaged source")
    assert not setup.ready()


def test_wrong_hash_fails_before_interpreter_or_pip(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(setup, "WINDOWS", True)
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools/krea_w4a4_requirements.txt").write_text("pinned requirements")
    monkeypatch.setattr(setup, "_run", lambda *a: pytest.fail("must not install unverified files"))
    with pytest.raises(RuntimeError, match="verification failed"):
        setup.ensure_runtime("uv", tmp_path / "models")


def test_unsupported_platform_explains_requirement(monkeypatch):
    monkeypatch.setattr(setup, "WINDOWS", False)
    with pytest.raises(RuntimeError, match="Windows NVIDIA"):
        setup.ensure_runtime("uv", Path("models"))
