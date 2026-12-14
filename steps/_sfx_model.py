"""Local Stable Audio 3 Small-SFX. Its Torch version lives in a separate environment."""

import json
import os
import sys
import wave
from pathlib import Path
from subprocess import DEVNULL, PIPE, STDOUT, run
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = "stable-audio-3-small-sfx"
ENCODER = "t5gemma-b-b-ul2"
SOURCE_RATE = 44_100
RATE = 48_000


def generate(
    prompt: str, seconds: float, seed: int, reference: Path | None, strength: float, out: Path
) -> np.ndarray:
    """Return one mono float32 effect. The child exits before export continues."""
    from steps._common import StepError

    if (
        not isinstance(prompt, str)
        or not prompt.strip()
        or type(seconds) not in (float, int)
        or not 1 / SOURCE_RATE <= seconds <= 120
        or type(seed) is not int
        or not 0 <= seed < 2**63
        or type(strength) not in (float, int)
        or not 0.05 <= strength <= 0.95
    ):
        raise StepError("bad_params", "Invalid sound prompt, duration, seed or reference strength.")
    if reference is not None and not reference.is_file():
        raise StepError("missing_input", "The sound reference is missing.")
    exe = ROOT / ".venv-sfx" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    model = (Path(os.environ.get("EFFIGY_MODELS") or ROOT / "models") / MODEL).resolve()
    if not all(
        p.is_file()
        for p in (
            exe,
            model / "model_config.json",
            model / "model.safetensors",
            model / ENCODER / "config.json",
            model / ENCODER / "model.safetensors",
            model / ENCODER / "tokenizer.json",
            model / ENCODER / "tokenizer_config.json",
        )
    ):
        raise StepError("missing_input", "Install Stable Audio 3 Small-SFX in Setup.")
    request = {
        "model": str(model),
        "prompt": prompt,
        "seconds": seconds,
        "seed": seed,
        "reference": str(reference.resolve()) if reference is not None else None,
        "strength": strength,
    }
    env = os.environ | {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        with TemporaryDirectory(dir=out) as folder:
            path = Path(folder).resolve() / "request.json"
            path.write_text(json.dumps(request), encoding="utf-8")
            proc = run(
                [exe, "-m", "steps._sfx_model", path],
                cwd=ROOT,
                env=env,
                stdin=DEVNULL,
                stdout=PIPE,
                stderr=STDOUT,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc.returncode:
                log = proc.stdout.strip()
                if "out of memory" in log.lower() or "OutOfMemoryError" in log:
                    raise StepError("oom", "Stable Audio 3 ran out of memory.")
                detail = log.splitlines()[-1][-360:] if log else f"exit {proc.returncode}"
                raise StepError("failed", f"Stable Audio 3 failed. {detail}")
            audio = np.fromfile(path.with_suffix(".f32"), dtype="<f4")
    except OSError as e:
        raise StepError("failed", f"Stable Audio 3 could not produce audio. {e}") from e
    if len(audio) != round(seconds * RATE) or not np.isfinite(audio).all():
        raise StepError("failed", "Stable Audio 3 returned invalid audio.")
    return audio


def _recording(path, seconds):
    with wave.open(path, "rb") as wav:
        if (
            wav.getparams()[:3] != (1, 2, SOURCE_RATE)
            or not 0 < wav.getnframes() <= 10 * SOURCE_RATE
        ):
            raise ValueError("Expected up to 10 seconds of mono 44.1 kHz PCM16.")
        frames = wav.readframes(wav.getnframes())
        if len(frames) != 2 * wav.getnframes():
            raise ValueError("Incomplete sound reference.")
    pcm = np.frombuffer(frames, dtype="<i2")
    samples = np.zeros((1, round(seconds * SOURCE_RATE)), np.float32)
    n = min(samples.shape[1], len(pcm))
    samples[0, :n] = pcm[:n] / 32768.0
    return samples


def _infer(model, prompt, seconds, seed, reference, strength):
    """Load only the installed checkpoint, bypassing from_pretrained's Hub resolver."""
    import torch
    from stable_audio_3 import StableAudioModel
    from stable_audio_3.loading_utils import load_diffusion_cond
    from torchaudio.functional import resample

    options = {}
    if reference is not None:
        options["init_audio"] = (SOURCE_RATE, torch.from_numpy(_recording(reference, seconds)))
        options["init_noise_level"] = 1.0 - strength

    root = Path(model)
    config = json.loads((root / "model_config.json").read_text(encoding="utf-8"))
    for item in config["model"]["conditioning"]["configs"]:
        if item["type"] == "t5gemma":
            item["config"].update(model_path=str(root / ENCODER), repo_id=None, subfolder=None)
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    # The export worker's allocator limit is process-local.
    if cuda and (budget := os.environ.get("EFFIGY_VRAM_BUDGET_GB")):
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(budget) * 2**30 / total))
    net = load_diffusion_cond(
        config, str(root / "model.safetensors"), device=device, model_half=cuda
    )
    audio = StableAudioModel(net, config, device, cuda).generate(
        prompt=prompt, duration=seconds, seed=seed, **options
    )
    # Upstream truncates duration at 44.1 kHz before resampling.
    mono = resample(audio[0].float().cpu().mean(dim=0), SOURCE_RATE, RATE).numpy()
    count = round(seconds * RATE)
    return np.pad(mono[:count], (0, max(0, count - len(mono)))).astype("<f4", copy=False)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    _infer(**json.loads(path.read_text(encoding="utf-8"))).tofile(path.with_suffix(".f32"))
