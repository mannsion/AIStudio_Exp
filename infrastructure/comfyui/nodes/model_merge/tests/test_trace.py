import json
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

PACK = Path(__file__).resolve().parents[1]
# The pack's __init__ pulls in ComfyUI; the tracer needs only its own module, so load it under a bare package.
_package = types.ModuleType("model_merge")
_package.__path__ = [str(PACK)]
sys.modules.setdefault("model_merge", _package)

from model_merge.merging import trace  # noqa: E402
from model_merge.merging.trace import TraceState, image_tokens, make_wrapper, parse_spec  # noqa: E402


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attn = nn.Linear(dim, dim)
        self.mlp = nn.Linear(dim, dim)

    def forward(self, x):
        return x + self.mlp(torch.relu(self.attn(x)))


class Dit(nn.Module):
    """Text tokens then image tokens, like Krea 2 and FLUX."""

    def __init__(self, dim=8, depth=2, text=3):
        super().__init__()
        self.text = text
        self.blocks = nn.ModuleList(Block(dim) for _ in range(depth))
        self.proj = nn.Linear(4, dim)

    def forward(self, x, transformer_options):
        b, c, h, w = x.shape
        img = x[..., ::2, ::2].reshape(b, c, -1).transpose(1, 2)  # a 2x2 patchify stand-in: (B, ceil(H/2)*ceil(W/2), C)
        img = self.proj(img[..., :4])
        seq = torch.cat((torch.zeros(b, self.text, img.shape[-1]), img), dim=1)
        transformer_options["img_slice"] = [self.text, seq.shape[1]]
        for block in self.blocks:
            seq = block(seq)
        return seq


class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = Dit()

    def apply_model(self, x, t, transformer_options=None, **kwargs):
        return self.diffusion_model(x, transformer_options if transformer_options is not None else {})


def call(model, wrapper, sigma, sigmas, size=16):
    x = torch.randn(1, 4, size, size)
    options = {"sample_sigmas": sigmas}
    return wrapper(model.apply_model, {"input": x, "timestep": torch.tensor([sigma]), "c": {"transformer_options": options}, "cond_or_uncond": [0]})


def hook_count(module):
    return sum(len(m._forward_hooks) for m in module.modules())


def test_parse_spec_defaults_and_errors():
    spec = parse_spec("")
    assert spec["grid"] == 32 and spec["buckets"] == 4 and spec["modules"] == []
    assert parse_spec('{"modules": ["^blocks"], "grid": 8, "buckets": 2}')["grid"] == 8
    with pytest.raises(ValueError):
        parse_spec('{"modules": ["("]}')
    with pytest.raises(ValueError):
        parse_spec("[1]")
    with pytest.raises(ValueError):
        parse_spec('{"grid": 0}')


def test_hooks_added_during_call_and_removed_after():
    model = Base()
    state = TraceState(parse_spec(json.dumps({"modules": [r"^blocks\.\d+\.(attn|mlp)$"], "blocks": [r"^blocks\.\d+$"]})))
    wrapper = make_wrapper(state)
    seen = []
    original = model.diffusion_model.forward

    def spy(x, transformer_options):
        seen.append(hook_count(model.diffusion_model))
        return original(x, transformer_options)

    model.diffusion_model.forward = spy
    call(model, wrapper, 1.0, torch.tensor([1.0, 0.5, 0.0]))
    assert seen == [6]  # 2 blocks + 4 linears
    assert hook_count(model.diffusion_model) == 0


def test_hooks_removed_on_exception():
    model = Base()
    state = TraceState(parse_spec('{"modules": ["^blocks"]}'))

    def boom(x, transformer_options):
        raise RuntimeError("boom")

    model.diffusion_model.forward = boom
    with pytest.raises(RuntimeError):
        call(model, make_wrapper(state), 1.0, torch.tensor([1.0, 0.0]))
    assert hook_count(model.diffusion_model) == 0


def test_chains_an_earlier_wrapper():
    model = Base()
    state = TraceState(parse_spec('{"modules": ["^blocks"]}'))
    called = []

    def earlier(apply_model, args):
        called.append(True)
        return apply_model(args["input"], args["timestep"], **args["c"])

    call(model, make_wrapper(state, earlier), 1.0, torch.tensor([1.0, 0.0]))
    assert called == [True]
    assert state.cells


def test_buckets_follow_the_sigma_schedule():
    model = Base()
    state = TraceState(parse_spec(json.dumps({"modules": [r"^blocks\.0\.attn$"], "buckets": 2, "grid": 4})))
    wrapper = make_wrapper(state)
    sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
    for sigma in (1.0, 0.75, 0.5, 0.25):
        call(model, wrapper, sigma, sigmas)
    cell = state.cells["blocks.0.attn"]
    assert cell.count[0] == cell.count[1] == 2 * 64
    assert state.steps == 4
    header, data = state.finalize("r1", "krea2", 64, 64)
    assert header["buckets"] == 2 and header["steps"] == 4 and header["tokens"] == {"h": 8, "w": 8}
    module = header["modules"][0]
    assert module["name"] == "blocks.0.attn" and module["kind"] == "linear" and module["map"] == 0
    assert len(module["energy"]) == 2 and all(v > 0 for v in module["gain"])
    assert len(data) == 2 * 4 * 4 * 2  # buckets x grid x grid float16


def test_sigma_less_calls_count_distinct_sigmas():
    model = Base()
    state = TraceState(parse_spec('{"modules": ["^blocks"], "buckets": 4}'))
    wrapper = make_wrapper(state)
    for sigma in (1.0, 1.0, 0.5):
        wrapper(model.apply_model, {"input": torch.randn(1, 4, 4, 4), "timestep": torch.tensor([sigma]), "c": {}})
    assert state.steps == 2


def test_block_kind_gain_and_map():
    model = Base()
    state = TraceState(parse_spec('{"blocks": ["^blocks\\\\.\\\\d+$"], "grid": 4, "buckets": 1}'))
    call(model, make_wrapper(state), 1.0, torch.tensor([1.0, 0.0]))
    header, data = state.finalize("r", "generic", 8, 8)
    assert [m["name"] for m in header["modules"]] == ["blocks.0", "blocks.1"]
    assert all(m["kind"] == "block" for m in header["modules"])
    assert all(m["gain"][0] > 0 for m in header["modules"])
    assert len(data) == 2 * 4 * 4 * 2


def test_image_tokens_all_tokens_when_length_matches():
    assert image_tokens(16, (8, 8), {}) == (0, 16, (4, 4))
    assert image_tokens(12, (5, 7), {}) == (0, 12, (3, 4))  # ceil for odd latents


def test_image_tokens_trailing_when_text_comes_first():
    assert image_tokens(19, (8, 8), {}) == (3, 19, (4, 4))


def test_image_tokens_prefers_img_slice():
    assert image_tokens(21, (8, 8), {"img_slice": [5, 21]}) == (5, 21, (4, 4))
    # a slice that is not the whole sequence (a text-only module) is ignored
    assert image_tokens(3, (8, 8), {"img_slice": [3, 19]}) is None
    # a slice of another size records no map
    assert image_tokens(20, (8, 8), {"img_slice": [5, 20]}) == (5, 20, None)


def test_image_tokens_unet_levels_and_unknown():
    assert image_tokens(16 * 16, (64, 64), {}) == (0, 256, (16, 16))  # a UNet level at 1/4
    assert image_tokens(7, (8, 8), {}) is None


def test_unplaced_module_records_energy_without_a_map():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = nn.Sequential(nn.Linear(4, 4))

        def apply_model(self, x, t, **kw):
            return self.diffusion_model(torch.randn(1, 5, 4))

    model = Odd()
    state = TraceState(parse_spec('{"modules": ["^0$"]}'))
    make_wrapper(state)(model.apply_model, {"input": torch.randn(1, 4, 8, 8), "timestep": torch.tensor([1.0]), "c": {}})
    header, data = state.finalize("r", "generic", 64, 64)
    assert header["modules"][0]["map"] == -1 and data == b""


def test_empty_trace_is_refused():
    with pytest.raises(ValueError):
        TraceState(parse_spec("{}")).finalize("r", "a", 8, 8)


def test_hook_errors_are_reported_not_raised():
    model = Base()
    state = TraceState(parse_spec('{"modules": ["^blocks"]}'))
    state._record = lambda *a: (_ for _ in ()).throw(ValueError("bad"))
    call(model, make_wrapper(state), 1.0, torch.tensor([1.0, 0.0]))
    assert "bad" in state.error
