"""Stable Audio 3 Small-SFX runs apart from the 3D environment's newer Torch."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "4007b6f2987bcb760626c2b4ae3e3541753984e9"
RUNTIME_BYTES = 6_000_000_000 if os.name == "nt" else 1_100_000_000  # estimated, excludes models

# Official source archive (no Git) and direct requirements from that revision's uv.lock.
# Its lock selects CPU Torch on Windows. Use the official CUDA wheels there instead.
_BASE = (
    (
        f"stable-audio-3 @ https://github.com/Stability-AI/stable-audio-3/archive/{REVISION}.zip "
        "--hash=sha256:e49f190ab2cfc06e77bc395b8b793a2e9285046fab688ecb3d16b9fed696d54c"
    )
    + """
einops==0.8.2
einops-exts==0.0.4
numpy==2.4.3
packaging==26.0
safetensors==0.7.0
tqdm==4.67.3
huggingface-hub==1.7.1
tokenizers==0.22.2
transformers==5.8.0
soundfile==0.13.1
"""
)


def _requirements(windows: bool) -> str:
    if windows:
        flavor, platform = "cu126", "win_amd64"
        torch = "7d897b5ff67e778de4a2a05d4528377003105e29854fd73ecbe965287533f08b"
        audio = "33e67c2da5da68c075a065062cc39115b7af29890120c4773cfd24a9ea05a428"
    else:
        flavor, platform = "cpu", "manylinux_2_28_x86_64"
        torch = "8f8b3cfc53010a4b4a3c7ecb88c212e9decc4f5eeb6af75c3c803937d2d60947"
        audio = "65bf843345ae05629b7f71609bab0808004dabfce6cf48ea508a5d4f5419ca74"
    return _BASE + "".join(
        f"{name} @ https://download.pytorch.org/whl/{flavor}/{name}-2.7.1%2B{flavor}"
        f"-cp312-cp312-{platform}.whl --hash=sha256:{digest}\n"
        for name, digest in (("torch", torch), ("torchaudio", audio))
    )


def _run(*args, requirements=None):
    try:
        result = subprocess.run(
            args,
            cwd=ROOT,
            input=requirements,
            capture_output=True,
            check=False,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as e:
        raise RuntimeError(f"Stable Audio 3 setup failed: {e}") from e
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1200:] or f"exit {result.returncode}"
        raise RuntimeError(f"Stable Audio 3 setup failed: {detail}")


def ready() -> bool:
    env = ROOT / ".venv-sfx"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return python.is_file() and (env / f"ready-{REVISION}").is_file()


def ensure_runtime(uv: str, repair: bool = False) -> None:
    env = ROOT / ".venv-sfx"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if env.is_symlink() or env.is_junction():
        raise RuntimeError("Stable Audio 3 setup cannot use a linked .venv-sfx")
    marker = env / f"ready-{REVISION}"
    marker.unlink(missing_ok=True)
    # Refresh the interpreter path when a portable install moves, keeping installed packages.
    _run(uv, "venv", "--no-config", "--python", "3.12", "--allow-existing", env)
    # Bundled uv 0.8.17 verifies explicit --hash entries, not URL fragments alone.
    install = [
        uv,
        "pip",
        "install",
        "--no-config",
        "--python",
        python,
        "--verify-hashes",
        "-r",
        "-",
    ]
    probe = [
        python,
        "-I",
        "-c",
        (
            "from stable_audio_3 import StableAudioModel; from torchaudio.functional import resample; "
            "from transformers import T5GemmaEncoderModel"
        ),
    ]
    requirements = _requirements(os.name == "nt")
    _run(*install, requirements=requirements)
    try:
        _run(*probe)
    except RuntimeError:
        if not repair:
            raise
        _run(*install, "--reinstall", requirements=requirements)
        _run(*probe)
    marker.touch()
