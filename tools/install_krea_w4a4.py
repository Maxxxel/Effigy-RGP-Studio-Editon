"""Optional Windows Krea 2 W4A4 runtime, isolated from Effigy's 3D environment.

The upstream Krea port is a pinned Python patch for Nunchaku 1.2.1. The wheel
already contains Ampere INT4 kernels; no local CUDA compiler is required.
"""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"
FOLDER = "Krea-2-Turbo-W4A4"
ENVIRONMENT = ".venv-krea-w4a4"
RUNTIME_BYTES = 6_000_000_000  # estimate, excludes downloaded models and wheel
REVISION = "8afa8037f21f7e8bec9d9dd79d346c552eb8492d"
BASE_REVISION = "98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7"
QUANT_REVISION = "200e3e95432d5cdd154afdb7a5b28e7ba031bc6c"
MODEL = Path(FOLDER, "transformer", "svdq-int4_r32-krea-2-turbo.safetensors")
BASE = Path(FOLDER, "base")
WHEEL = "nunchaku-1.2.1+cu12.8torch2.8-cp312-cp312-win_amd64.whl"
WHEEL_SHA256 = "3c245ead6a6068b35364bd1b01ee64cf96bcb900da5c347bfdeb9d6360696d50"

_BASE_FILES = {
    "model_index.json": (586, None),
    "scheduler/scheduler_config.json": (486, None),
    "text_encoder/config.json": (1559, None),
    "text_encoder/model.safetensors": (
        8875715136,
        "8434db05292f95e0041589a7c82abeb39385be59c85b54ae11caa7b45e9f4f13",
    ),
    "tokenizer/chat_template.jinja": (5292, None),
    "tokenizer/tokenizer.json": (
        11422650,
        "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    ),
    "tokenizer/tokenizer_config.json": (664, None),
    "vae/config.json": (791, None),
    "vae/diffusion_pytorch_model.safetensors": (
        507591892,
        "ab1b61103959913d6c7e628cf793dbb2ca4726a40a3b3ae206c52b8e75bf6f08",
    ),
    "LICENSE.pdf": (
        137711,
        "b82a2805162bde714a4eb27b9063c4fc3345d08a30be055134a6160e5430ba74",
    ),
}
_QUANT_FILES = {
    MODEL.name: (
        7974491808,
        "dcfa7424606be62556375a6ebe79f2e51ca1e831225d2845106453422f883994",
    ),
    "LICENSE.pdf": _BASE_FILES["LICENSE.pdf"],
    "NOTICE": (384, None),
    "README.md": (5832, None),
}
_PATCHES = {
    "nunchaku/models/transformers/transformer_krea2.py": (
        11165,
        "3b01e025985e643686d8ac86aa9b27e560393688c01b7155f05c1027106feccb",
    ),
    "nunchaku/models/attention_processors/krea2.py": (
        5621,
        "5bd9fa17b2419474c456afc5c2f8f010aefd2b6ca575704c9ee1b93a67e4ae90",
    ),
    "LICENSE": (
        1072,
        "42524ada69916048253bb50e7c3b09fbdea46ff190d27767a32496a5b4961ba9",
    ),
}

PINNED = [
    (
        "krea-w4a4",
        "krea/Krea-2-Turbo",
        BASE_REVISION,
        BASE.as_posix(),
        {"allow_patterns": list(_BASE_FILES)},
    ),
    (
        "krea-w4a4",
        "felipesztutman/Krea-2-Turbo-W4A4-Nunchaku",
        QUANT_REVISION,
        MODEL.parent.as_posix(),
        {"allow_patterns": list(_QUANT_FILES)},
    ),
]
FILES = [
    (
        "krea-w4a4",
        "https://github.com/nunchux-ai/nunchaku/releases/download/v1.2.1/"
        + WHEEL.replace("+", "%2B"),
        WHEEL_SHA256,
        f"{FOLDER}/runtime/{WHEEL}",
    ),
    *[
        (
            "krea-w4a4",
            f"https://raw.githubusercontent.com/sztlink/krea2-nunchaku/{REVISION}/{path}",
            digest,
            f"{FOLDER}/runtime/{path}",
        )
        for path, (_, digest) in _PATCHES.items()
    ],
]
MANIFEST = {
    f"krea/Krea-2-Turbo@{BASE_REVISION[:12]} krea-w4a4 -> {BASE.as_posix()}": _BASE_FILES,
    f"felipesztutman/Krea-2-Turbo-W4A4-Nunchaku@{QUANT_REVISION[:12]} krea-w4a4 -> {MODEL.parent.as_posix()}": _QUANT_FILES,
    f"file:{FOLDER}/runtime/{WHEEL}": {"": (125467487, WHEEL_SHA256)},
    **{f"file:{FOLDER}/runtime/{path}": {"": value} for path, value in _PATCHES.items()},
}


def python_path() -> Path:
    return ROOT / ENVIRONMENT / "Scripts/python.exe"


def _marker() -> Path:
    requirements = ROOT / "tools/krea_w4a4_requirements.txt"
    digest = hashlib.sha256(requirements.read_bytes()).hexdigest()[:12]
    return ROOT / ENVIRONMENT / f"ready-{REVISION}-{digest}"


def _linked(path: Path) -> bool:
    return path.is_symlink() or os.path.isjunction(path)


def _verified(path: Path, digest: str) -> bool:
    if _linked(path) or not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def ready() -> bool:
    """Check the isolated interpreter, its completed install, and the two small patches."""
    env = ROOT / ENVIRONMENT
    try:
        return (
            WINDOWS
            and not _linked(env)
            and python_path().is_file()
            and _marker().is_file()
            and all(
                _verified(env / "Lib/site-packages" / path, digest)
                for path, (_, digest) in _PATCHES.items()
                if path.endswith(".py")
            )
        )
    except OSError:
        return False


def _run(*args) -> None:
    try:
        result = subprocess.run(
            args, cwd=ROOT, capture_output=True, check=False, encoding="utf-8", errors="replace"
        )
    except OSError as exc:
        raise RuntimeError(f"Krea W4A4 setup failed: {exc}") from exc
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()[-1200:] or f"exit {result.returncode}"
        raise RuntimeError(f"Krea W4A4 setup failed: {detail}")


def ensure_runtime(uv: str, root: Path, repair: bool = False) -> None:
    """Use Setup's already verified downloads; never alter .venv-ml or build kernels."""
    if not WINDOWS:
        raise RuntimeError("The Krea W4A4 runtime currently supports Windows NVIDIA GPUs only.")
    env = ROOT / ENVIRONMENT
    site = env / "Lib/site-packages"
    if any(_linked(p) for p in (env, env / "Lib", site, env / "Scripts")):
        raise RuntimeError("Krea W4A4 setup cannot use a linked runtime directory.")
    marker = _marker()
    marker.unlink(missing_ok=True)
    source = Path(root) / FOLDER / "runtime"
    for path, digest in [(source / WHEEL, WHEEL_SHA256)] + [
        (source / path, value[1]) for path, value in _PATCHES.items()
    ]:
        if not _verified(path, digest):
            raise RuntimeError(f"Krea W4A4 file verification failed: {path.name}. Repair in Setup.")
    python = python_path()
    _run(uv, "venv", "--no-config", "--python", "3.12", "--allow-existing", env)
    install = [
        uv,
        "pip",
        "install",
        "--no-config",
        "--python",
        python,
        "--require-hashes",
        "-r",
        ROOT / "tools/krea_w4a4_requirements.txt",
    ]
    if repair:
        install.append("--reinstall")
    _run(*install)
    _run(
        uv,
        "pip",
        "install",
        "--no-config",
        "--python",
        python,
        "--no-deps",
        "--reinstall",
        source / WHEEL,
    )
    for path in _PATCHES:
        dest = site / path if path.endswith(".py") else site / "nunchaku/KREA_PORT_LICENSE.txt"
        if any(_linked(p) for p in (dest, *dest.parents) if p != ROOT.parent):
            raise RuntimeError("Krea W4A4 setup cannot replace a linked runtime file.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / path, dest)
    _run(
        python,
        "-I",
        "-c",
        "import torch; from diffusers import Krea2Pipeline, AutoencoderKLQwenImage; "
        "from transformers import Qwen3VLModel; "
        "from nunchaku.models.transformers.transformer_krea2 import NunchakuKrea2Transformer2DModel; "
        "assert torch.__version__.startswith('2.8.0'), torch.__version__; "
        "assert torch.cuda.is_available(), 'NVIDIA CUDA is unavailable'; "
        "assert torch.cuda.get_device_capability()[0] >= 8, 'Ampere or newer is required'",
    )
    marker.touch()
