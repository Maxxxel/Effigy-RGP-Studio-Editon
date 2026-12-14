"""W4A4 process boundary and model lifetimes; no GPU or weights are needed."""

import json
import subprocess
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from steps import _common
from steps import _krea_w4a4 as krea
from tools import install_krea_w4a4 as setup


@pytest.fixture
def installed(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(setup, "ready", lambda: True)
    monkeypatch.setenv("EFFIGY_MODELS", str(tmp_path / "models"))
    for path in [setup.MODEL, *(setup.BASE / p for p in setup._BASE_FILES)]:
        dest = tmp_path / "models" / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.touch()
    return tmp_path


def test_batch_uses_one_offline_child_and_current_job_budget(installed, monkeypatch):
    monkeypatch.setattr(_common, "_budget", 12.0)
    monkeypatch.setenv("EFFIGY_VRAM_BUDGET_GB", "14")
    monkeypatch.setenv("PYTHONPATH", "unrelated installation")
    monkeypatch.setenv("PYTHONHOME", "unrelated interpreter")
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        spec = Path(args[-1])
        request = json.loads(spec.read_text())
        assert args[0] == setup.python_path()
        assert args[1:3] == ["-m", "steps._krea_w4a4"]
        assert request["prompts"] == ["knight", "archer"]
        assert request["seed"] == 31
        assert kwargs["env"]["EFFIGY_VRAM_BUDGET_GB"] == "11.5"
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        assert "PYTHONPATH" not in kwargs["env"] and "PYTHONHOME" not in kwargs["env"]
        # Keep the existing process group so Effigy's cancellation reaches the child.
        assert "creationflags" not in kwargs and "start_new_session" not in kwargs
        for i in range(2):
            Image.new("RGB", (512, 512), (i, 0, 0)).save(spec.parent / f"image_{i}.png")
        spec.with_suffix(".metrics.json").write_text(json.dumps({"peak_vram_gb": 10.1}))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(krea, "run", run)
    images, metrics = krea.generate_many(["knight", "archer"], 31, 512, 512, work_dir=installed)
    assert len(calls) == 1 and len(images) == 2
    assert images[1].getpixel((0, 0)) == (1, 0, 0)
    assert metrics == {"peak_vram_gb": 10.1}
    assert not list(installed.glob("tmp*"))


@pytest.mark.parametrize(
    "message,code", [("CUDA out of memory", "oom"), ("kernel failed", "failed")]
)
def test_child_failure_is_not_a_silent_q6_fallback(installed, monkeypatch, message, code):
    monkeypatch.setattr(krea, "run", lambda *a, **k: subprocess.CompletedProcess([], 1, message))
    with pytest.raises(_common.StepError) as error:
        krea.generate_many(["a soldier"], 1, work_dir=installed)
    assert error.value.code == code


def test_invalid_size_and_missing_install_do_not_launch(installed, monkeypatch):
    monkeypatch.setattr(krea, "run", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(_common.StepError) as error:
        krea.generate_many(["a soldier"], 1, width=2048, work_dir=installed)
    assert error.value.code == "bad_params"
    monkeypatch.setattr(setup, "ready", lambda: False)
    with pytest.raises(_common.StepError) as error:
        krea.generate_many(["a soldier"], 1, work_dir=installed)
    assert error.value.code == "missing_input"


def test_repeated_concepts_release_previous_models_before_child(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from steps import _birefnet, concepts

    live = weakref.WeakValueDictionary()

    class Model:
        def __init__(self, kind):
            self.cycle = self  # a model hook can keep a cycle beyond function return
            live[kind] = self

    monkeypatch.setattr(concepts, "_PIPE", [Model("zimage")])
    monkeypatch.setattr(_birefnet, "load", lambda: Model("mask"))
    monkeypatch.setattr(_birefnet, "matte", lambda *a: None)
    monkeypatch.setattr(concepts, "gates", lambda *a: {})
    monkeypatch.setattr(concepts, "rank", lambda scores: scores)

    def generate(*args, **kwargs):
        assert not live, f"the parent kept models alive: {list(live)}"
        return [Image.new("RGB", (1024, 1024))], {"peak_vram_gb": 10.1}

    monkeypatch.setattr(krea, "generate_many", generate)
    source = tmp_path / "brief"
    source.mkdir()
    (source / "brief.yaml").write_text("prompt_full: wooden crate\ncategory: prop\n")
    for i in range(2):
        out = tmp_path / f"run-{i}"
        out.mkdir()
        result = concepts.run(
            "run", source, out, {"generator": "krea", "backend": "w4a4", "n": 1, "seed": 7}
        )
        assert result["metrics"]["peak_vram_gb"] == 10.1


def test_encoder_and_transformer_are_gone_before_next_model_load():
    """Weak references catch accidental residency through the retained pipeline."""
    live = weakref.WeakValueDictionary()
    seeds, stages = [], []

    class Model:
        def __init__(self, kind):
            assert not live, f"overlapping models: {list(live)}"
            live[kind] = self
            stages.append(kind)

        def to(self, device):
            assert device == "cuda"
            return self

    class Tensor:
        def __init__(self, device="cuda"):
            self.device = device

        def cpu(self):
            return Tensor("cpu")

        def to(self, device):
            return Tensor(device)

    class Generator:
        def __init__(self, device):
            assert device == "cpu"

        def manual_seed(self, seed):
            seeds.append(seed)
            return self

    class Pipeline:
        config = SimpleNamespace(is_distilled=True)

        @classmethod
        def from_pretrained(cls, base, **kwargs):
            assert kwargs["local_files_only"] and kwargs["vae"] is None
            pipe = cls()
            if kwargs["transformer"] is None:
                pipe.text_encoder = Model("encoder")
            else:
                assert kwargs["text_encoder"] is None and kwargs["tokenizer"] is None
                pipe.transformer = kwargs["transformer"]
            return pipe

        def encode_prompt(self, **kwargs):
            assert kwargs["num_images_per_prompt"] == 1
            return Tensor(), Tensor()

        def set_progress_bar_config(self, **kwargs):
            pass

        def __call__(self, **kwargs):
            assert kwargs["guidance_scale"] == 0.0 and kwargs["output_type"] == "latent"
            assert kwargs["prompt_embeds"].device == "cuda"
            return SimpleNamespace(images=Tensor())

    class Quant:
        @classmethod
        def from_pretrained(cls, model, **kwargs):
            assert kwargs["device"] == "cuda" and kwargs["local_files_only"]
            assert "offload" not in kwargs and "bf16_blocks" not in kwargs
            return Model("transformer")

    torch = SimpleNamespace(
        bfloat16="bf16",
        Generator=Generator,
        cuda=SimpleNamespace(synchronize=lambda: None, empty_cache=lambda: None),
    )
    embeddings = krea._encode("local base", ["a", "b"], torch, Pipeline)
    assert not live and all(a.device == b.device == "cpu" for a, b in embeddings)
    latents, pipe, _, _ = krea._sample(
        "local base", "local model", embeddings, 17, 512, 512, 8, torch, Pipeline, Quant
    )
    assert not live and pipe.transformer is None
    assert seeds == [17, 18] and stages == ["encoder", "transformer"]
    assert len(latents) == 2 and all(t.device == "cpu" for t in latents)


def test_decode_matches_diffusers_latent_scaling_and_uses_tiling(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    tensor_to = torch.Tensor.to
    make_tensor = torch.tensor

    def to_cpu(tensor, *args, **kwargs):
        if args and args[0] == "cuda":
            args = ("cpu", *args[1:])
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return tensor_to(tensor, *args, **kwargs)

    def tensor_cpu(*args, **kwargs):
        kwargs.pop("device", None)
        return make_tensor(*args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to_cpu)
    monkeypatch.setattr(torch, "tensor", tensor_cpu)
    monkeypatch.setattr(krea, "_release", lambda t: None)
    normalized = torch.arange(16, dtype=torch.float32).reshape(1, 1, 1, 4, 4)
    calls = []

    class VAE:
        config = SimpleNamespace(latents_mean=[0.5], latents_std=[2.5], z_dim=1)
        dtype = torch.float32
        temperal_downsample = (False, True, True)

        @classmethod
        def from_pretrained(cls, path, **kwargs):
            assert path == Path("base/vae") and kwargs["local_files_only"]
            calls.append("load")
            return cls()

        def enable_tiling(self):
            calls.append("tile")

        def to(self, device):
            calls.append(device)

        def decode(self, value, **kwargs):
            torch.testing.assert_close(value, normalized * 2.5 + 0.5)
            return (torch.zeros(1, 3, 1, 32, 32),)

    pipe = SimpleNamespace(
        vae_scale_factor=8,
        _unpack_latents=lambda value, h, w: value,
        image_processor=SimpleNamespace(postprocess=lambda *a, **k: [Image.new("RGB", (32, 32))]),
    )
    krea._decode("base", [normalized], pipe, 32, 32, tmp_path, torch, VAE)
    assert calls == ["load", "tile", "cuda"]
    assert (tmp_path / "image_0.png").is_file()
