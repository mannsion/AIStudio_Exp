import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

PACK = Path(__file__).resolve().parents[1]
# The pack's __init__ pulls in ComfyUI; the save code needs only its own modules, so load them under a bare package.
_package = types.ModuleType("model_merge")
_package.__path__ = [str(PACK)]
sys.modules.setdefault("model_merge", _package)

from model_merge.merging import loras, save  # noqa: E402
from model_merge.merging.writer import write_safetensors  # noqa: E402


def make_layout(tensors):
    return [(k, tuple(t.shape), t.dtype) for k, t in tensors.items()]


def test_writer_round_trip(tmp_path):
    tensors = {
        "a.weight": torch.randn(3, 5, dtype=torch.float32),
        "b.weight": torch.randn(4, 2).to(torch.bfloat16),
        "c.scale": torch.tensor(2.5),
        "d.bias": torch.randn(7).to(torch.float16),
    }
    path = tmp_path / "out.safetensors"
    write_safetensors(str(path), make_layout(tensors), iter(tensors.items()), {"format": "pt", "aistudio.recipe_key": "abc"})
    assert not (tmp_path / "out.safetensors.part").exists()
    loaded = load_file(str(path))
    assert list(loaded) == list(tensors)
    for key, value in tensors.items():
        assert loaded[key].dtype == value.dtype and torch.equal(loaded[key], value)
    with safe_open(str(path), framework="pt") as handle:
        assert handle.metadata()["aistudio.recipe_key"] == "abc"


def test_writer_refuses_mismatch_and_leaves_nothing(tmp_path):
    layout = [("a", (2, 2), torch.float32), ("b", (3,), torch.float32)]
    path = tmp_path / "bad.safetensors"
    with pytest.raises(ValueError):
        write_safetensors(str(path), layout, iter([("a", torch.zeros(2, 2)), ("c", torch.zeros(3))]), {})
    with pytest.raises(ValueError):
        write_safetensors(str(path), layout, iter([("a", torch.zeros(2, 3))]), {})
    with pytest.raises(ValueError):
        write_safetensors(str(path), layout, iter([("a", torch.zeros(2, 2).half())]), {})
    with pytest.raises(ValueError):
        write_safetensors(str(path), layout, iter([("a", torch.zeros(2, 2))]), {})
    assert list(tmp_path.iterdir()) == []


def test_extract_recovers_rank_four_delta():
    torch.manual_seed(0)
    up, down = torch.randn(32, 4), torch.randn(4, 24)
    delta = up @ down
    base = {"blocks.0.attn.wq.weight": torch.randn(32, 24), "blocks.0.attn.qknorm.scale": torch.randn(8), "blocks.1.mlp.up.weight": torch.randn(16, 16)}
    merged = dict(base)
    merged["blocks.0.attn.wq.weight"] = base["blocks.0.attn.wq.weight"] + delta
    out = dict(loras.extract_lora(iter(merged.items()), iter(base.items()), 4, "cpu"))
    # The unchanged weight and the 1-D scale are left out.
    assert set(out) == {
        "diffusion_model.blocks.0.attn.wq.lora_up.weight",
        "diffusion_model.blocks.0.attn.wq.lora_down.weight",
        "diffusion_model.blocks.0.attn.wq.alpha",
    }
    got_up = out["diffusion_model.blocks.0.attn.wq.lora_up.weight"]
    got_down = out["diffusion_model.blocks.0.attn.wq.lora_down.weight"]
    assert got_up.shape == (32, 4) and got_down.shape == (4, 24)
    assert float(out["diffusion_model.blocks.0.attn.wq.alpha"]) == 4.0
    assert torch.allclose(got_up @ got_down, delta, atol=1e-3, rtol=1e-3)


def test_extract_refuses_out_of_step_streams():
    a = [("x.weight", torch.zeros(2, 2))]
    b = [("y.weight", torch.zeros(2, 2))]
    with pytest.raises(ValueError):
        list(loras.extract_lora(iter(a), iter(b), 2, "cpu"))


def test_concat_is_exact():
    torch.manual_seed(1)
    first = (torch.randn(20, 3), torch.randn(3, 12), 0.5)
    second = (torch.randn(20, 5), torch.randn(5, 12), -1.25)
    up, down = loras.concat_factors([first, second])
    assert up.shape[1] == 8 and down.shape[0] == 8
    expected = first[2] * first[0] @ first[1] + second[2] * second[0] @ second[1]
    assert torch.allclose(up @ down, expected, atol=1e-5)


def test_reduce_factors_keeps_a_low_rank_product():
    torch.manual_seed(2)
    up, down = loras.concat_factors([(torch.randn(18, 3), torch.randn(3, 10), 1.0), (torch.randn(18, 3), torch.randn(3, 10), 1.0)])
    full = up @ down
    small_up, small_down = loras.reduce_factors(up, down, 6)
    assert small_up.shape[1] == 6
    assert torch.allclose(small_up @ small_down, full, atol=1e-4)


def test_factorize_conv_shape():
    delta = torch.randn(6, 3, 3, 3)
    up, down = loras.factorize(delta, 4, "cpu")
    up, down = loras.conv_shape(up, down, tuple(delta.shape))
    assert up.shape == (6, 4, 1, 1) and down.shape == (4, 3, 3, 3)


def test_stem_sanitizing(tmp_path):
    assert save.safe_stem("Krea Exp · v3/..\\x") == "Krea-Exp-v3-x"
    assert save.safe_stem("../..") == "merge"
    assert save.safe_stem("") == "merge"
    assert len(save.safe_stem("a" * 500)) <= save.MAX_STEM


def test_unique_stem_never_overwrites(tmp_path):
    assert save.unique_stem(str(tmp_path), "m") == "m"
    (tmp_path / "m.safetensors").write_bytes(b"x")
    assert save.unique_stem(str(tmp_path), "m") == "m-2"
    (tmp_path / "m-2-vae.safetensors").write_bytes(b"x")
    assert save.unique_stem(str(tmp_path), "m") == "m-3"
    (tmp_path / "n-preview-2.png").write_bytes(b"x")
    assert save.unique_stem(str(tmp_path), "n", previews=2) == "n-2"


class _Lazy:
    """A weight as ComfyUI's dynamic VRAM hands it out: its device is a placeholder and `.to` casts it."""

    def __init__(self, tensor):
        self.tensor, self.shape, self.dtype, self.device, self.cast = tensor, tensor.shape, tensor.dtype, ("comfy-lazy-caster", 0), 0

    def to(self, *args, **kwargs):
        self.cast += 1
        return self.tensor.to("cpu")


def test_real_tensor_casts_only_self_casting_weights():
    plain = torch.ones(2, 3)
    assert save.real_tensor(plain) is plain
    lazy = _Lazy(torch.full((2, 3), 2.0))
    cast = save.real_tensor(lazy)
    assert isinstance(cast, torch.Tensor) and cast.device.type == "cpu" and torch.equal(cast, lazy.tensor) and lazy.cast == 1


def test_checkpoint_save_gives_the_text_encoder_conversion_real_tensors(tmp_path):
    order = []

    class Clip:
        def load_model(self):
            return "clip-patcher"

        def state_dict_for_saving(self):
            return {"clip_g.q": _Lazy(torch.ones(2, 4)), "clip_g.k": _Lazy(torch.full((2, 4), 2.0)), "clip_l.w": torch.zeros(3)}

    class Vae:
        def get_sd(self):
            return {"vae.w": torch.ones(1)}

    class Model:
        def state_dict_for_saving(self, clip_state, vae_state, clip_vision_state):
            order.append("layout")
            assert clip_vision_state is None
            # SDXL's conversion as ComfyUI writes it: a join that allocates on the first tensor's device
            first = clip_state["clip_g.q"]
            joined = torch.empty([4, 4], device=first.device, dtype=first.dtype)
            joined[:2], joined[2:] = clip_state["clip_g.q"], clip_state["clip_g.k"]
            return {"conditioner.joined": joined, "conditioner.l": clip_state["clip_l.w"], "first_stage_model.w": vae_state["vae.w"], "model.strided": torch.arange(12.0).reshape(3, 4).t()}

    written = {}

    def load(models):
        order.append("load")
        assert models[1] == "clip-patcher"

    def write(state, path, metadata=None):
        order.append("write")
        written.update(state=state, path=path, metadata=metadata)

    target = str(tmp_path / "merge.safetensors.part")
    save.save_checkpoint(target, Model(), Clip(), Vae(), {"note": "x"}, load=load, write=write)
    # the models are loaded before the weights are cast, and the cast comes before the layout
    assert order == ["load", "layout", "write"]
    state = written["state"]
    assert written["path"] == target and written["metadata"] == {"note": "x"}
    assert torch.equal(state["conditioner.joined"], torch.cat([torch.ones(2, 4), torch.full((2, 4), 2.0)]))
    assert all(tensor.is_contiguous() for tensor in state.values())


def test_checkpoint_save_without_text_encoders_or_vae(tmp_path):
    seen = {}

    class Model:
        def state_dict_for_saving(self, clip_state, vae_state, clip_vision_state):
            seen.update(clip=clip_state, vae=vae_state)
            return {"model.w": torch.ones(2)}

    save.save_checkpoint(str(tmp_path / "m.part"), Model(), None, None, None, load=lambda models: seen.update(models=len(models)), write=lambda state, path, metadata=None: seen.update(keys=list(state)))
    assert seen == {"models": 1, "clip": None, "vae": None, "keys": ["model.w"]}
