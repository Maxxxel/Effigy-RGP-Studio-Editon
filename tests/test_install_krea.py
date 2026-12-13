"""Krea's five Setup downloads and the local Windows runtime, without a GPU or network."""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from tools import download_models as dm
from tools import install_krea as krea


def test_krea_model_and_runtime_pins_match_setup():
    rows = json.loads(dm.MANIFEST.read_text(encoding="utf-8"))
    for row, target in zip(krea.PINNED, [krea.MODEL, krea.ENCODER, krea.VAE], strict=True):
        assert row in dm.PINNED
        group, repo, rev, folder, filters = row
        assert group == "krea" and len(rev) == 40
        files = rows[dm.key(group, repo, rev, folder)]
        assert list(files) == filters["allow_patterns"] == [target.relative_to(folder).as_posix()]
        size, sha = next(iter(files.values()))
        assert size > 0 and len(sha) == 64
    for row in krea.FILES:
        assert row in dm.FILES
        group, url, sha, path = row
        assert group == "krea" and url.endswith(f"/{krea.RELEASE}/{Path(path).name}")
        assert rows[f"file:{path}"][""][1] == sha


def _archive(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_install_verify_and_repair_krea_runtime(tmp_path, monkeypatch):
    files = {"sd-cli.exe": b"cli", "ggml-cuda.dll": b"cuda", "licence.txt": b"terms"}
    folder = tmp_path / krea.FOLDER
    folder.mkdir()
    archive = folder / "test.zip"
    sha = _archive(archive, files | {"sd-server.exe": b"server", "start-server.bat": b"bat"})
    digest = hashlib.sha256()
    for name, value in sorted(files.items()):
        digest.update(name.encode() + b"\0" + hashlib.sha256(value).digest())
    monkeypatch.setattr(krea, "FILES", [("krea", "", sha, archive.relative_to(tmp_path))])
    monkeypatch.setattr(krea, "RUNTIME_SHA256", digest.hexdigest())

    exe = krea.ensure_runtime(tmp_path)
    assert {p.name for p in exe.parent.iterdir()} == files.keys()
    hits = krea._digest.cache_info().hits
    assert krea.ensure_runtime(tmp_path) == exe
    assert krea._digest.cache_info().hits > hits
    # Replacing a DLL with a different file of the same size invalidates the warm cache.
    replacement = tmp_path / "replacement"
    replacement.write_bytes(b"junk")
    dll = exe.parent / "ggml-cuda.dll"
    replacement.replace(dll)
    krea.ensure_runtime(tmp_path)
    assert dll.read_bytes() == b"cuda"
    extra = exe.parent / "ggml-test.dll"
    extra.write_bytes(b"unknown")
    with pytest.raises(ValueError, match="Unexpected"):
        krea.ensure_runtime(tmp_path)
    assert extra.read_bytes() == b"unknown"
    extra.unlink()
    exe.unlink()
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        krea.ensure_runtime(tmp_path)
    assert not exe.exists()


@pytest.mark.parametrize("name", ["../outside.dll", r"..\outside.dll", "C:outside.dll"])
def test_unsafe_runtime_member_is_never_extracted(tmp_path, name):
    archive = tmp_path / "bad.zip"
    target = tmp_path / "runtime"
    target.mkdir()
    sha = _archive(archive, {name: b"bad"})
    with pytest.raises(ValueError, match="archive path"):
        krea._unpack(archive, sha, target)
    assert not list(target.iterdir())
    assert not (tmp_path / "outside.dll").exists()
