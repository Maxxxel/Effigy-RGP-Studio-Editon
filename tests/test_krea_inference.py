"""The native Krea worker boundary, without CUDA or model downloads."""

from subprocess import CompletedProcess
from unittest.mock import Mock

import pytest
from PIL import Image

from steps import _krea
from steps._common import StepError
from tools import install_krea


@pytest.mark.parametrize("disk", [False, True])
def test_krea_native_request_and_cleanup(tmp_path, monkeypatch, disk):
    root = tmp_path / "model files"
    out = tmp_path / "version"
    out.mkdir()
    exe = root / "runtime" / "sd-cli.exe"
    monkeypatch.setenv("EFFIGY_MODELS", str(root))
    monkeypatch.setattr(install_krea, "ensure_runtime", lambda root: exe)
    monkeypatch.setattr(_krea, "budget_gb", lambda: 13.75)
    prompt = 'Schöne Tür mit "M"\n--seed 99 & %PATH%'
    for rel in (install_krea.MODEL, install_krea.ENCODER, install_krea.VAE):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).touch()

    def invoke(cmd, **kwargs):
        def value(key):
            return cmd[cmd.index(key) + 1]

        assert cmd[0] == exe and kwargs["cwd"] == exe.parent and not kwargs.get("shell")
        assert value("--diffusion-model") == root / install_krea.MODEL
        assert value("--llm") == root / install_krea.ENCODER
        assert value("--vae") == root / install_krea.VAE
        assert value("--backend") == "cuda0"
        if disk:
            assert value("--params-backend") == "disk" and value("--max-ram") == "4"
            assert "--offload-to-cpu" not in cmd and "--mmap" not in cmd
        else:
            assert "--params-backend" not in cmd and value("--max-ram") == "14"
            assert "--offload-to-cpu" in cmd and "--mmap" in cmd
        assert value("--max-vram") == "13.25"
        assert value("--sampling-method") == "euler"
        assert value("--cfg-scale") == "1" and value("--steps") == "8"
        assert value("--seed") == "0" and prompt not in cmd
        assert value("--prompt-file").read_text(encoding="utf-8") == prompt
        assert out in value("--output").parents
        Image.new("RGBA", (1024, 1024), "red").save(value("--output"))
        return CompletedProcess(cmd, 0, "")

    monkeypatch.setattr(_krea, "run", invoke)
    picture = _krea.generate(prompt, 0, work_dir=out, disk=disk)
    assert not list(out.iterdir()) and picture.getpixel((0, 0)) == (255, 0, 0)
    for status, message, code in (
        (1, "CUDA error: out of memory", "oom"),
        (1, "backend 'cuda0' was not found", "failed"),
        (0, "", "failed"),  # a zero exit without an image
    ):
        monkeypatch.setattr(_krea, "run", Mock(return_value=CompletedProcess([], status, message)))
        with pytest.raises(StepError) as e:
            _krea.generate(prompt, 1, work_dir=out, disk=disk)
        assert e.value.code == code and not list(out.iterdir())


def test_krea_invalid_requests_never_start_the_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("EFFIGY_MODELS", str(tmp_path))
    for params in (
        {"seed": True},
        {"seed": -1},
        {"steps": 0},
        {"width": 1030},
        {"prompt": "\x00"},
        {"disk": "false"},
    ):
        with pytest.raises(StepError) as e:
            _krea.generate(**({"prompt": "a forge", "seed": 0} | params))
        assert e.value.code == "bad_params"
    with pytest.raises(StepError) as e:
        _krea.generate("a forge", 0)
    assert e.value.code == "missing_input"
