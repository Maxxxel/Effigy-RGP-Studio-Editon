"""Krea 2 Turbo Q6_K for the Windows CUDA build of stable-diffusion.cpp.

Effigy's existing Setup downloads and repairs these files. Only the CLI, its libraries
and their licence notices are unpacked. No Web UI, server or second Python is needed.
"""

import hashlib
import os
import re
import shutil
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

FOLDER = "Krea-2-Turbo-Q6_K"
MODEL = Path(FOLDER, "transformer", "TURBO/Krea-2-Turbo-Q6_K.gguf")
ENCODER = Path(FOLDER, "encoder", "Qwen3VL-4B-Instruct-Q4_K_M.gguf")
VAE = Path(FOLDER, "vae", "split_files/vae/wan_2.1_vae.safetensors")


def _pin(repo: str, revision: str, file: Path) -> tuple:
    folder = Path(*file.parts[:2])
    return (
        "krea",
        repo,
        revision,
        folder.as_posix(),
        {"allow_patterns": [file.relative_to(folder).as_posix()]},
    )


PINNED = [
    _pin("realrebelai/KREA-2_GGUFs", "9721c3ec932c43dff6dbb5793a816d9ad105277f", MODEL),
    _pin("Qwen/Qwen3-VL-4B-Instruct-GGUF", "1cd86afb9a95c410a6038ab3b40d8b578c892266", ENCODER),
    _pin("Comfy-Org/Wan-2.1", "d6258323e18f14c60d37899da97ca555f3118259", VAE),
]

RELEASE = "master-1226-8dfbec8"
URL = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{RELEASE}"
FILES = [
    ("krea", f"{URL}/{name}", digest, f"{FOLDER}/{name}")
    for name, digest in [
        (
            "sd-master-8dfbec8-bin-win-cuda12-x64.zip",
            "60d7f3be0ecf7d7c38c59cb97b091315e94ddb6ae464af77c76b367225c84b2e",
        ),
        (
            "cudart-sd-bin-win-cu12-x64.zip",
            "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d",
        ),
    ]
]
RUNTIME_DIR = f"{FOLDER}/runtime-8dfbec8"
RUNTIME_BYTES = 1_378_380_992
RUNTIME_SHA256 = "2ea4d205e76439dd93a3a2ce50d055f10465878b4f35ce1411d00be470d65113"


def _reject_link(path: Path) -> None:
    if path.is_symlink() or os.path.isjunction(path):
        raise ValueError(f"Refusing a linked Krea runtime path: {path}")


def _signature(folder: Path) -> tuple:
    entries = []
    for path in sorted(folder.iterdir(), key=lambda p: p.name):
        _reject_link(path)
        if not path.is_file():
            raise ValueError(f"Unexpected entry in the Krea runtime: {path}")
        st = path.stat()
        entries.append((path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(entries)


@lru_cache(maxsize=1)
def _digest(signature: tuple) -> str:
    """Hash all names and contents, including unexpected DLLs. Reuse only in this worker."""
    digest = hashlib.sha256()
    for path, *_ in signature:
        with path.open("rb") as f:
            digest.update(path.name.encode() + b"\0" + hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def _unpack(archive: Path, expected: str, dest: Path) -> None:
    _reject_link(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {archive.name}. Repair Krea in Setup.")
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            for item in z.infolist():
                name = item.filename
                if not re.fullmatch(r"[a-zA-Z0-9_.-]+", name) or name in (".", ".."):
                    raise ValueError(f"Unexpected Krea runtime archive path: {name}")
                if name == "sd-cli.exe" or name.endswith((".dll", ".txt")):
                    with z.open(item) as source, (dest / name).open("xb") as target:
                        shutil.copyfileobj(source, target, 2**20)


def ensure_runtime(root: Path) -> Path:
    """Return the verified local CLI, rebuilding missing or damaged files from the pinned ZIPs."""
    root = root.resolve()
    folder = root / RUNTIME_DIR
    _reject_link(folder.parent)
    _reject_link(folder)
    exe = folder / "sd-cli.exe"
    if folder.is_dir() and _digest(_signature(folder)) == RUNTIME_SHA256:
        return exe
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        stage = Path(temp)
        for _, _, sha, archive in FILES:
            _unpack(root / archive, sha, stage)
        folder.mkdir(exist_ok=True)
        for path, *_ in _signature(folder):
            if not (stage / path.name).is_file():
                raise ValueError(f"Unexpected Krea runtime file. Move it out and retry: {path}")
        for path in stage.iterdir():
            path.replace(folder / path.name)
    if _digest(_signature(folder)) != RUNTIME_SHA256:
        raise ValueError("Krea runtime verification failed. Repair Krea in Setup.")
    return exe
