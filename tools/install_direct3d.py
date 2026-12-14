"""Optional Windows worker for VecShape and Direct3D-V3. Run install-direct3d.bat.

Only the model libraries are extracted. No ComfyUI, custom node startup code, model
repository Python, or development toolchain is needed. The worker uses its own Python
because the two CUDA wheels require CPython 3.13 / PyTorch 2.11 / CUDA 12.8.
"""

import argparse
import hashlib
import io
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-direct3d"
VEC_SOURCE = ENV / "src" / "vecshape"
D3D_SOURCE = ENV / "src" / "direct3d"
VEC_FOLDER = "VecShape_int8"
D3D_FOLDER = "Direct3D-V3-1.1-INT8"
DINO2_FOLDER = "dinov2-large"
DINO3_FOLDER = "dinov3-vith16plus"

VEC_COMMIT = "3afe2c5b9dfb72bb77a5b35ee727d23457c8b9a8"
D3D_COMMIT = "93696a41472c4c7495ff37811c0a7f69dcc13282"
VEC_ID = "MostAadTech/VecShape_int8"
VEC_REV = "a0fe031d8b21b3f6e87f3127dfb1cee37de39182"
DINO2_ID = "facebook/dinov2-large"
DINO2_REV = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
D3D_ID = "visualbruno/Direct3D-V3-1.1-int8"
D3D_REV = "321f36f9e0838047361e90700fea70bb5612e9c2"
DINO3_ID = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DINO3_REV = "c807c9eeea853df70aec4069e6f56b28ddc82acc"

# Hash the selected members, not the ZIP container (GitHub can change its compression).
SOURCES = {
    "vecshape": (
        VEC_SOURCE,
        "Mstafa-awad/VecShape-ComfyUI-nodes",
        VEC_COMMIT,
        "62870860230b9b56a7bcce90d88fb2906e6d4cd5e8e631a430b00f9badefd25b",
    ),
    "direct3d": (
        D3D_SOURCE,
        "visualbruno/ComfyUI-Direct3D-V3",
        D3D_COMMIT,
        "4cc4b2f544ebf3acd51f34fd14b1cd027d30fca735cdd9acf68e7010a70de2fa",
    ),
}
SOURCE_STAMP = "EFFIGY_SOURCE.sha256"
WHEELS = [
    f"wheels/windows/{lib}-0.1.0+torch2.11.cu128-cp313-cp313-win_amd64.whl"
    for lib in ("cudavoxelize", "fillhole_cpp")
]
PYTORCH = "https://download.pytorch.org/whl/cu128"
PACKAGES = [
    (
        f"torch @ {PYTORCH}/torch-2.11.0%2Bcu128-cp313-cp313-win_amd64.whl"
        "#sha256=6f367e62fd81b75cdf23ca4b75ced834d2db2cf98d1588ac935bde345de9de23"
    ),
    (
        f"torchvision @ {PYTORCH}/torchvision-0.26.0%2Bcu128-cp313-cp313-win_amd64.whl"
        "#sha256=0232cb219927a52d6c98ff202f32d1cdf4802c2195a85fc1f1a0c1b0b4983a4d"
    ),
    "numpy==2.5.3",
    "trimesh==5.1.1",
    "scipy==1.18.1",
    "pillow==12.3.0",
    "pyfqmr==0.5.0",
    "scikit-image==0.26.0",
    "opencv-python-headless==4.14.0.94",
    "transformers==5.18.0",
    "huggingface-hub==1.33.0",
    "safetensors==0.8.0",
    "tqdm==4.70.1",
    "networkx==3.7",
]


def _unpack(source: bytes, package: str, destination: Path, expected: str) -> None:
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        files = {}
        for item in archive.infolist():
            name = item.filename.partition("/")[2]
            if name in ("LICENSE", *WHEELS) or (
                name.startswith(package + "/") and name.endswith(".py")
            ):
                files[name] = archive.read(item)
    digest = hashlib.sha256()
    for name, data in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    if digest.hexdigest() != expected:
        raise ValueError(f"{package}: source or CUDA wheel failed SHA-256 verification")
    if package == "direct3d":
        module = "direct3d/models/sparse_atten.py"
        files[module] = files[module].replace(
            b"import flash_attn", b"from steps import _direct3d_attention as flash_attn"
        )
    for name, data in files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (destination / SOURCE_STAMP).write_text(expected + "\n", encoding="ascii")


def runtime_ready(package: str) -> bool:
    """Whether the extracted runtime matches this release's source pin; no imports or downloads."""
    folder, _, _, expected = SOURCES[package]
    try:
        return (folder / SOURCE_STAMP).read_text(encoding="ascii").strip() == expected and (
            folder / package / "__init__.py"
        ).is_file()
    except (OSError, UnicodeError):
        return False


def _install_runtime(packages: list[str]) -> None:
    dependencies = PACKAGES.copy()
    for package in packages:
        folder, repo, commit, digest = SOURCES[package]
        print(f"Checking {repo} at {commit[:12]} ...", flush=True)
        url = f"https://github.com/{repo}/archive/{commit}.zip"
        with urllib.request.urlopen(url, timeout=90) as response:
            _unpack(response.read(), package, folder, digest)
    if "direct3d" in packages:
        dependencies.extend(str(D3D_SOURCE / wheel) for wheel in WHEELS)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--no-config",
            "--python",
            sys.executable,
            "--only-binary",
            ":all:",
            *dependencies,
        ],
        check=True,
    )
    # Fail before multi-GB model downloads on driver, architecture or extension errors.
    probe = "import torch, torchvision, pyfqmr, skimage, cv2; "
    if "direct3d" in packages:
        probe += (
            "import cudavoxelize, fillhole_cpp; import sys; "
            f"sys.path.insert(0, {str(D3D_SOURCE)!r}); from direct3d import Direct3DV3Pipeline; "
            "from steps._direct3d_attention import attention_backend; "
            "assert torch.cuda.is_bf16_supported(), 'Direct3D V3 1.1 needs BF16 support (Ampere or newer)'; "
            "print('Direct3D attention:', attention_backend('cuda')); "
        )
    probe += "print('CUDA device:', torch.cuda.get_device_name())"
    subprocess.run([sys.executable, "-c", probe], check=True)


# Exact Git blob IDs for the small Hub files, SHA-256 for safetensors. Each stage is
# downloaded independently. Rerunning for 1536 leaves working 512 / 1024 files in place.
STAGES = {
    512: (
        "53abfd193874491564b946d153c0f4cab37656d2",
        "0f707e945634f3ea8515e239924703f24ed7d41198c865e9c7db2d07956f902a",
    ),
    1024: (
        "62c92d317ab2c0a6475b7c7203e19cecc0779f62",
        "19165c95d28c61fd9c8e994e7b272c65ed797773ff8498cc001a0cd373219bb7",
    ),
    1536: (
        "ebeaffd66f91c7bd7bf4b9a36a9e097e89ee7207",
        "1e9fd111f1900be227e80182f0de1972ff30129324e27b5cd9cad7fb911786f9",
    ),
}


def _models(package: str, resolution: int):
    if package == "vecshape":
        yield (
            DINO2_ID,
            DINO2_REV,
            DINO2_FOLDER,
            {
                "config.json": "5def28dd2a0ecb2561a4649703f13c4dc595ee95",
                "preprocessor_config.json": "ff5b47c2edcd1d3556d63c01a65d93b58b9efce1",
                "model.safetensors": "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23",
            },
        )
        yield (
            VEC_ID,
            VEC_REV,
            VEC_FOLDER,
            {
                "LICENSE": "20da5ec3ce773d39bc6941e47cad6c85bfffefcf",
                "config.json": "e955b2d031871e960597bbf21687f8c042ad0a01",
                "model_index.json": "82e162047ab5a033c22d97cfae285551187c1b92",
                "quantization.json": "8c660722c3db52050442b3ef99b8ae8bf947cf96",
                "dit/config.json": "af94a1beb117d903e8cdd187a68302a1055655a4",
                "dit/model.safetensors": "85b998bafffb728308ab6fc5a2e9ed7126356f893366844eea97b9df1540dcda",
                "vea/config.json": "3c5ea6b4288e97702045c321709ded6a36dccaba",
                "vea/model.safetensors": "dc47f1fef2af60aa058cdddca4273f63b73132af0c88a81b5ec722c47196bfd0",
            },
        )
    else:
        yield (
            DINO3_ID,
            DINO3_REV,
            DINO3_FOLDER,
            {
                "LICENSE.md": "f531b1e6b5ab2318957bbf8ad1bda9f800a23e17",
                "config.json": "136174e19cf92f5af441d1b42b4534a81e831b97",
                "preprocessor_config.json": "0126173c1ab7b75bbd9102e37de8a56ffe0a012b",
                "model.safetensors": "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d",
            },
        )
        files = {
            "config.json": "e955b2d031871e960597bbf21687f8c042ad0a01",
            "model_index.json": "14887e8c784c5da89f5c480a783e4b6f18a41438",
            "LICENSE": "e1faaded6e36b103b1a5c4c7fb55014089df7412",
        }
        for stage, (config, weights) in STAGES.items():
            if stage <= resolution:
                files[f"shape_transformers_{stage}/config.json"] = config
                files[f"shape_transformers_{stage}/model.safetensors"] = weights
        yield D3D_ID, D3D_REV, D3D_FOLDER, files


def _valid(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as f:
        if len(expected) == 64:
            return hashlib.file_digest(f, "sha256").hexdigest() == expected
        blob = hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
        return hashlib.file_digest(f, lambda: blob).hexdigest() == expected


def _download(root: Path, repo: str, revision: str, folder: str, files: dict, fetch) -> None:
    print(f"Checking {repo} at {revision[:12]} ...", flush=True)
    for name, digest in files.items():
        path = root / folder / name
        if _valid(path, digest):
            continue
        fetch(repo, name, revision=revision, local_dir=root / folder, force_download=path.exists())
        if not _valid(path, digest):
            raise ValueError(f"Verification failed for {path}. Rerun the installer to repair it.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=SOURCES, help="install one engine (default: both)")
    parser.add_argument(
        "--resolution",
        type=int,
        choices=STAGES,
        default=1024,
        help="highest Direct3D stage to install (default: 1024)",
    )
    args = parser.parse_args()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 13) or Path(sys.prefix) != ENV:
        sys.exit(
            "Use install-direct3d.bat on Windows x64 to create the isolated Python 3.13 worker."
        )
    packages = [args.only] if args.only else list(SOURCES)
    _install_runtime(packages)

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    from server.settings import models_root

    root = models_root()
    for package in packages:
        for repo, revision, folder, files in _models(package, args.resolution):
            try:
                _download(root, repo, revision, folder, files, hf_hub_download)
            except GatedRepoError:
                sys.exit(
                    f"Access needed at https://huggingface.co/{repo}. "
                    "After approval log in under Effigy Setup and rerun install-direct3d.bat. "
                    "Already installed models are kept."
                )
        print(f"{package} installed under {root}", flush=True)


if __name__ == "__main__":
    main()
