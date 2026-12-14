"""Offline checks of the optional, isolated Legion geometry setup."""

import hashlib
import io
import zipfile

import pytest

from tools import install_direct3d as setup


def test_only_the_requested_geometry_and_encoder_are_downloaded():
    vec = list(setup._models("vecshape", 1024))
    assert [row[0] for row in vec] == [setup.DINO2_ID, setup.VEC_ID]
    assert "vea/model.safetensors" in vec[1][-1]
    assert "vae_decoder/model.safetensors" not in vec[1][-1]
    for resolution in (512, 1024, 1536):
        d3d = list(setup._models("direct3d", resolution))
        assert [row[0] for row in d3d] == [setup.DINO3_ID, setup.D3D_ID]
        assert {k for k in d3d[1][-1] if k.endswith(".safetensors")} == {
            f"shape_transformers_{stage}/model.safetensors"
            for stage in (512, 1024, 1536)
            if stage <= resolution
        }
    for _, revision, _, files in vec + d3d:
        assert len(revision) == 40
        for name, digest in files.items():
            assert not name.endswith((".py", ".bin"))
            assert len(digest) == (64 if name.endswith(".safetensors") else 40)


def test_preinstalled_good_files_survive_and_corruption_is_repaired(tmp_path):
    calls = []
    data = {"config.json": b"{}", "model.safetensors": b"data"}
    checks = {
        "config.json": hashlib.sha1(b"blob 2\0{}", usedforsecurity=False).hexdigest(),
        "model.safetensors": hashlib.sha256(b"data").hexdigest(),
    }

    def fetch(repo, name, revision, local_dir, force_download):
        assert (repo, revision) == ("model", "pin")
        calls.append((name, force_download))
        local_dir.mkdir(exist_ok=True)
        (local_dir / name).write_bytes(data[name])

    args = (tmp_path, "model", "pin", "worker", checks, fetch)
    setup._download(*args)
    setup._download(*args)
    assert calls == [("config.json", False), ("model.safetensors", False)]
    (tmp_path / "worker/model.safetensors").write_bytes(b"xxxx")
    setup._download(*args)
    assert calls[2:] == [("model.safetensors", True)]
    data["config.json"] = b"bad"
    (tmp_path / "worker/config.json").unlink()
    with pytest.raises(ValueError, match="Verification failed"):
        setup._download(*args)


def test_source_is_verified_before_install_and_only_library_is_unpacked(tmp_path):
    archive = io.BytesIO()
    name, code = "direct3d/models/sparse_atten.py", b"import flash_attn\n"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("pkg/" + name, code)
        z.writestr("pkg/nodes.py", b"import comfy")
        z.writestr("pkg/direct3d/__pycache__/old.pyc", b"x")
    source = archive.getvalue()
    with pytest.raises(ValueError, match="SHA-256"):
        setup._unpack(source, "direct3d", tmp_path, "wrong")
    assert not list(tmp_path.iterdir())
    expected = hashlib.sha256(name.encode() + b"\0" + hashlib.sha256(code).digest()).hexdigest()
    setup._unpack(source, "direct3d", tmp_path, expected)
    assert (tmp_path / name).read_text() == "from steps import _direct3d_attention as flash_attn\n"
    assert not (tmp_path / "nodes.py").exists()
    assert not (tmp_path / "direct3d/__pycache__").exists()
    assert (tmp_path / setup.SOURCE_STAMP).read_text().strip() == expected


def test_source_marker_rejects_an_old_runtime(tmp_path, monkeypatch):
    package = tmp_path / "direct3d"
    package.mkdir()
    (package / "__init__.py").touch()
    monkeypatch.setitem(setup.SOURCES, "direct3d", (tmp_path, "repo", "commit", "new-source"))
    stamp = tmp_path / setup.SOURCE_STAMP
    assert not setup.runtime_ready("direct3d")
    stamp.write_text("old-source\n")
    assert not setup.runtime_ready("direct3d")
    stamp.write_text("new-source\n")
    assert setup.runtime_ready("direct3d")


def test_11_download_leaves_10_weights_in_place(tmp_path):
    legacy = tmp_path / "Direct3D-V3-INT8" / "model_index.json"
    legacy.parent.mkdir()
    legacy.write_text("legacy")
    assert setup.D3D_FOLDER != legacy.parent.name
    assert setup.D3D_ID.endswith("/Direct3D-V3-1.1-int8")
    requested = list(setup._models("direct3d", 512))
    assert all(folder != legacy.parent.name for _, _, folder, _ in requested)
    assert requested[-1][2] == setup.D3D_FOLDER
    assert "LICENSE" in requested[-1][3]
    data = b"new-model"
    files = {"model_index.json": hashlib.sha256(data).hexdigest()}

    def fetch(repo, name, revision, local_dir, force_download):
        local_dir.mkdir()
        (local_dir / name).write_bytes(data)

    setup._download(tmp_path, setup.D3D_ID, setup.D3D_REV, setup.D3D_FOLDER, files, fetch)
    assert legacy.read_text() == "legacy"
    assert (tmp_path / setup.D3D_FOLDER / "model_index.json").read_bytes() == data
