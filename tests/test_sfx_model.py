"""Small-SFX worker tests. CI needs neither the gated weights nor PyTorch."""

import json
import os
import sys
import wave
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from steps import _sfx_model as sfx
from steps._common import StepError


@pytest.fixture
def installed(tmp_path, monkeypatch):
    monkeypatch.setattr(sfx, "ROOT", tmp_path)
    monkeypatch.setenv("EFFIGY_MODELS", str(tmp_path / "model files"))
    model = tmp_path / "model files" / sfx.MODEL
    exe = tmp_path / ".venv-sfx" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    exe.parent.mkdir(parents=True)
    exe.touch()
    (model / sfx.ENCODER).mkdir(parents=True)
    (model / "model.safetensors").touch()
    for name in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
        (model / sfx.ENCODER / name).touch()
    encoder = {"type": "t5gemma", "config": {"repo_id": "remote", "subfolder": sfx.ENCODER}}
    config = {"model": {"conditioning": {"configs": [encoder]}}}
    (model / "model_config.json").write_text(json.dumps(config))
    out = tmp_path / "version"
    out.mkdir()
    return model, exe, out


@pytest.mark.parametrize("cuda,frames", [(False, 0), (False, 20), (True, 900)])
def test_local_small_sfx(installed, monkeypatch, cuda, frames):
    model, exe, out = installed
    prompt = 'Knarrende Tür\n"echo" & %PATH%'
    ref = None
    if frames:
        ref = out.parent / "ref sound.wav"
        with wave.open(str(ref), "wb") as stream:
            stream.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
            stream.writeframes(np.full(frames, -16384, dtype="<i2").tobytes())

    loader, wrapper = Mock(), Mock()
    stereo = Mock()
    wrapper.return_value.generate.return_value = [stereo]
    resample = Mock()
    resample.return_value.numpy.return_value = np.ones(479 if cuda else 481, np.float32)
    monkeypatch.setenv("EFFIGY_VRAM_BUDGET_GB", "12")
    torch = SimpleNamespace(cuda=Mock(), from_numpy=np.asarray)
    torch.cuda.is_available.return_value = cuda
    torch.cuda.get_device_properties.return_value.total_memory = 16 * 2**30
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torchaudio.functional", SimpleNamespace(resample=resample))
    monkeypatch.setitem(sys.modules, "stable_audio_3", SimpleNamespace(StableAudioModel=wrapper))
    monkeypatch.setitem(
        sys.modules, "stable_audio_3.loading_utils", SimpleNamespace(load_diffusion_cond=loader)
    )

    def run(cmd, **kwargs):
        assert cmd[:-1] == [exe, "-m", "steps._sfx_model"]
        assert kwargs["cwd"] == sfx.ROOT and not kwargs.get("shell")
        assert kwargs["env"]["HF_HUB_OFFLINE"] == kwargs["env"]["TRANSFORMERS_OFFLINE"] == "1"
        path = cmd[-1]
        assert out in path.parents
        sfx._infer(**json.loads(path.read_text())).tofile(path.with_suffix(".f32"))
        return CompletedProcess(cmd, 0, "")

    monkeypatch.setattr(sfx, "run", run)
    audio = sfx.generate(prompt, 0.01, 0, ref, 0.75, out)
    assert not list(out.iterdir())
    assert audio.shape == (480,) and audio.dtype == np.float32
    assert np.all(audio[:-1] == 1) and audio[-1] == int(not cuda)
    config, path = loader.call_args.args
    assert path == str(model / "model.safetensors")
    encoder = config["model"]["conditioning"]["configs"][0]["config"]
    assert encoder["model_path"] == str(model / sfx.ENCODER)
    assert not encoder["repo_id"] and not encoder["subfolder"]
    device = "cuda" if cuda else "cpu"
    if cuda:
        torch.cuda.set_per_process_memory_fraction.assert_called_once_with(0.75)
    else:
        torch.cuda.set_per_process_memory_fraction.assert_not_called()
    assert loader.call_args.kwargs == {"device": device, "model_half": cuda}
    wrapper.assert_called_once_with(loader.return_value, config, device, cuda)
    args = wrapper.return_value.generate.call_args.kwargs
    assert args["prompt"] == prompt and args["seed"] == 0 and args["duration"] == 0.01
    if frames:
        rate, samples = args["init_audio"]
        assert rate == 44100 and args["init_noise_level"] == 0.25
        assert samples.shape == (1, 441) and samples.dtype == np.float32
        assert np.all(samples[:, :frames] == -0.5) and not samples[:, frames:].any()
    else:
        assert "init_audio" not in args and "init_noise_level" not in args
    stereo.float().cpu().mean.assert_called_once_with(dim=0)
    resample.assert_called_once_with(stereo.float().cpu().mean.return_value, 44100, 48000)


@pytest.mark.parametrize("status,log,code", [(1, "CUDA out of memory", "oom"), (0, "", "failed")])
def test_sfx_failed_child_and_invalid_output(installed, monkeypatch, status, log, code):
    _, _, out = installed

    def run(cmd, **kwargs):
        np.full(480, np.nan, np.float32).tofile(cmd[-1].with_suffix(".f32"))
        return CompletedProcess(cmd, status, log)

    monkeypatch.setattr(sfx, "run", run)
    with pytest.raises(StepError) as error:
        sfx.generate("boots", 0.01, 1, None, 0.5, out)
    assert error.value.code == code and not list(out.iterdir())


def test_sfx_missing_checkpoint_and_invalid_strength(installed):
    model, _, out = installed
    (model / "model.safetensors").unlink()
    with pytest.raises(StepError) as error:
        sfx.generate("boots", 0.01, 1, None, 0.5, out)
    assert error.value.code == "missing_input"
    with pytest.raises(StepError) as error:
        sfx.generate("boots", 1, 1, None, float("nan"), out)
    assert error.value.code == "bad_params"
