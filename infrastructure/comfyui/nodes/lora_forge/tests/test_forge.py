import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

PACK = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lora_forge", PACK / "__init__.py", submodule_search_locations=[str(PACK)])
_package = importlib.util.module_from_spec(_spec)
sys.modules["lora_forge"] = _package
_spec.loader.exec_module(_package)

from lora_forge.processing import compose as compose_module  # noqa: E402
from lora_forge.processing import loading  # noqa: E402
from lora_forge.processing.runtime import ForgeState, find_state  # noqa: E402
from lora_forge.processing.svd import svd_basis  # noqa: E402

DIM, HIDDEN, BLOCKS, CHANNELS, GRID, TEXT = 16, 24, 2, 4, 4, 3


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(DIM, DIM, bias=False)
        self.to_k = nn.Linear(DIM, DIM, bias=False)
        self.to_v = nn.Linear(DIM, DIM, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(DIM, DIM, bias=False)])

    def forward(self, x, pe, attn_fn, prefix_len, transformer_options={}):
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        return self.to_out[0](torch.softmax(q @ k.transpose(-1, -2) / DIM ** 0.5, dim=-1) @ v)


class SwiGLUFeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up = nn.Linear(DIM, 2 * HIDDEN, bias=False)
        self.out = nn.Linear(HIDDEN, DIM, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        # like comfy.ops.linear_input_act: the down projection is not called through Linear.forward
        return F.linear(F.silu(gate) * up, self.out.weight)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.img_mlp = SwiGLUFeedForward()

    def forward(self, x, prefix_len):
        x = x + self.attn(F.layer_norm(x, (DIM,)), None, None, prefix_len, {})
        return x + self.img_mlp(F.layer_norm(x, (DIM,)))


class DiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_in = nn.Linear(CHANNELS, DIM, bias=False)
        self.transformer_blocks = nn.ModuleList([Block() for _ in range(BLOCKS)])
        self.proj_out = nn.Linear(DIM, CHANNELS, bias=False)

    def forward(self, latent, context):
        tokens = self.img_in(latent.flatten(2).transpose(1, 2))
        x = torch.cat([context, tokens], dim=1)
        for block in self.transformer_blocks:
            x = block(x, context.shape[1])
        return self.proj_out(x[:, context.shape[1]:])


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = DiT()


class Patcher:
    """The slice of ModelPatcher the runtime uses: object patches on a shared model, attachments and wrappers."""

    def __init__(self, model):
        self.model = model
        self.object_patches = {}
        self.attachments = {}
        self.wrappers = {}

    def clone(self):
        other = Patcher(self.model)
        other.object_patches = dict(self.object_patches)
        other.attachments = dict(self.attachments)
        return other

    def add_object_patch(self, name, obj):
        self.object_patches[name] = obj

    def set_attachments(self, key, value):
        self.attachments[key] = value

    def add_wrapper_with_key(self, kind, key, fn):
        self.wrappers.setdefault(kind, {}).setdefault(key, []).append(fn)

    def __enter__(self):
        self.backup = {}
        for name, obj in self.object_patches.items():
            *path, last = name.split(".")
            parent = self.model
            for part in path:
                parent = getattr(parent, part)
            self.backup[name] = (parent, last, parent.__dict__.get(last))
            setattr(parent, last, obj)
        return self

    def __exit__(self, *exc):
        for parent, last, old in self.backup.values():
            if old is None:
                delattr(parent, last)
            else:
                setattr(parent, last, old)


def lora_file(path, seed, ranks=(3, 4), alpha=None):
    """A PEFT LoRA over block 0 attention, block 1 attention/MLP (fused halves addressed as gate_layer/proj) and img_in."""
    gen = torch.Generator().manual_seed(seed)
    tensors = {}

    def add(prefix, out_dim, in_dim, rank):
        tensors[f"diffusion_model.{prefix}.lora_B.weight"] = torch.randn(out_dim, rank, generator=gen) * 0.3
        tensors[f"diffusion_model.{prefix}.lora_A.weight"] = torch.randn(rank, in_dim, generator=gen) * 0.3
        if alpha is not None:
            tensors[f"diffusion_model.{prefix}.alpha"] = torch.tensor(float(alpha))

    add("transformer_blocks.0.attn.to_q", DIM, DIM, ranks[0])
    add("transformer_blocks.0.attn.to_out.0", DIM, DIM, ranks[1])
    add("transformer_blocks.1.attn.to_v", DIM, DIM, ranks[0])
    add("transformer_blocks.1.img_mlp.gate_layer", HIDDEN, DIM, ranks[0])
    add("transformer_blocks.1.img_mlp.proj", HIDDEN, DIM, ranks[1])
    add("transformer_blocks.1.img_mlp.out", DIM, HIDDEN, ranks[0])
    add("img_in", DIM, CHANNELS, 2)
    save_file(tensors, str(path))
    return tensors


def merged(model, tensors, strength):
    """The same LoRA merged into a copy of the weights (the reference runtime branches must equal)."""
    out = Model()
    out.load_state_dict(model.state_dict())
    sd = {k: v for k, v in tensors.items() if k.endswith(".lora_B.weight")}
    for key, up in sd.items():
        prefix = key[len("diffusion_model."):-len(".lora_B.weight")]
        down = tensors[key.replace("lora_B", "lora_A")]
        alpha = tensors.get(key.replace(".lora_B.weight", ".alpha"))
        delta = strength * (float(alpha) / down.shape[0] if alpha is not None else 1.0) * (up @ down)
        if prefix.endswith(".gate_layer"):
            module = out.diffusion_model.get_submodule(prefix[:-len("gate_layer")] + "gate_up")
            module.weight.data[:HIDDEN] += delta
        elif prefix.endswith(".proj"):
            module = out.diffusion_model.get_submodule(prefix[:-len("proj")] + "gate_up")
            module.weight.data[HIDDEN:] += delta
        else:
            out.diffusion_model.get_submodule(prefix).weight.data += delta
    return out


@pytest.fixture(autouse=True)
def forge_inbox(tmp_path, monkeypatch):
    monkeypatch.setenv(loading.FORGE_ROOT_ENV, str(tmp_path))
    loading.FACTORS.clear()
    return tmp_path


def make_model(seed=0):
    torch.manual_seed(seed)
    return Model().eval()


def sampled(model, patcher, state, steps=4):
    schedule = torch.linspace(1.0, 0.0, steps + 1)
    gen = torch.Generator().manual_seed(7)
    latent = torch.randn(1, CHANNELS, GRID, GRID, generator=gen)
    context = torch.randn(1, TEXT, DIM, generator=gen)
    outputs = []
    with patcher, torch.no_grad():
        for step in range(steps):
            state.begin_call(latent, {"sigmas": schedule[step:step + 1], "sample_sigmas": schedule})
            outputs.append(model.diffusion_model(latent, context))
            state.end_call()
    return outputs, latent, context


def run(model, spec, trace=False, masks=None, steps=4):
    patcher = Patcher(model).clone()
    state = ForgeState(spec, trace, masks)
    state.install(patcher, loading.KeyMap.for_model(model))
    outputs, latent, context = sampled(model, patcher, state, steps)
    return outputs, state, latent, context


def test_svd_basis_reconstructs_the_product():
    gen = torch.Generator().manual_seed(1)
    b, a = torch.randn(20, 5, generator=gen), torch.randn(5, 12, generator=gen)
    u, s, v = svd_basis(b, a, 0.5)
    assert torch.allclose(u @ torch.diag(s) @ v.T, 0.5 * b @ a, atol=1e-5)
    assert torch.allclose(u.T @ u, torch.eye(5), atol=1e-5)
    assert bool((s[:-1] >= s[1:]).all())


@pytest.mark.parametrize("alpha", [None, 6.0])
def test_runtime_branches_equal_the_merged_lora(forge_inbox, alpha):
    model = make_model()
    path = forge_inbox / "a.safetensors"
    tensors = lora_file(path, 3, alpha=alpha)
    outputs, state, latent, context = run(model, {"loras": [{"name": str(path), "strength": 0.8}]})
    reference = merged(model, tensors, 0.8)
    with torch.no_grad():
        expected = reference.diffusion_model(latent, context)
    base = model.diffusion_model(latent, context)
    assert not torch.allclose(base, expected, atol=1e-3)
    assert torch.allclose(outputs[0], expected, atol=1e-4)
    # the model itself is untouched once the patches are gone
    assert torch.equal(model.diffusion_model(latent, context), base)


def test_two_loras_add_and_block_scales_apply(forge_inbox):
    model = make_model()
    first, second = forge_inbox / "a.safetensors", forge_inbox / "b.safetensors"
    t1, t2 = lora_file(first, 3), lora_file(second, 4)
    blocks = [1.0, 0.0]
    spec = {"loras": [{"name": str(first), "strength": 1.0}, {"name": str(second), "strength": -0.5, "blocks": blocks}]}
    outputs, _, latent, context = run(model, spec)
    reference = merged(model, t1, 1.0)
    # block 1 of the second LoRA is off; block 0 and the global img_in stay
    for key, tensor in t2.items():
        if key.endswith(".lora_B.weight") and "transformer_blocks.1." not in key:
            prefix = key[len("diffusion_model."):-len(".lora_B.weight")]
            reference.diffusion_model.get_submodule(prefix).weight.data += -0.5 * tensor @ t2[key.replace("lora_B", "lora_A")]
    with torch.no_grad():
        assert torch.allclose(outputs[0], reference.diffusion_model(latent, context), atol=1e-4)


def test_component_switches_and_scales(forge_inbox):
    model = make_model()
    path = forge_inbox / "a.safetensors"
    lora_file(path, 3)
    key_map = loading.KeyMap.for_model(model)
    module = loading.FACTORS.get(str(path), key_map).modules["0.attn.to_q"]
    on = [0, 2]
    spec = {"loras": [{"name": str(path), "strength": 1.0, "components": {"0.attn.to_q": on, "0.attn.to_out.0": [], "1.attn.to_v": [], "1.img_mlp.gate_up": [], "1.img_mlp.out": [], "global.img_in": []}, "scales": {"0.attn.to_q": {"2": -1.0}}}]}
    outputs, _, latent, context = run(model, spec)
    delta = module.u[:, 0:1] * module.s[0] @ module.v[:, 0:1].T - module.u[:, 2:3] * module.s[2] @ module.v[:, 2:3].T
    reference = Model()
    reference.load_state_dict(model.state_dict())
    reference.diffusion_model.transformer_blocks[0].attn.to_q.weight.data += delta
    with torch.no_grad():
        assert torch.allclose(outputs[0], reference.diffusion_model(latent, context), atol=1e-4)


def test_only_takes_the_listed_modules(forge_inbox):
    # a draft's preview: only the listed modules take part, a global layer it does not take included
    model = make_model()
    path = forge_inbox / "a.safetensors"
    lora_file(path, 3)
    key_map = loading.KeyMap.for_model(model)
    module = loading.FACTORS.get(str(path), key_map).modules["0.attn.to_q"]
    spec = {"loras": [{"name": str(path), "strength": 1.0, "only": True, "components": {"0.attn.to_q": [1]}, "scales": {"0.attn.to_q": {"1": 0.5}}}]}
    outputs, _, latent, context = run(model, spec)
    reference = Model()
    reference.load_state_dict(model.state_dict())
    reference.diffusion_model.transformer_blocks[0].attn.to_q.weight.data += module.u[:, 1:2] * (module.s[1] * 0.5) @ module.v[:, 1:2].T
    with torch.no_grad():
        assert torch.allclose(outputs[0], reference.diffusion_model(latent, context), atol=1e-4)


def test_trace_shapes_and_values(forge_inbox):
    model = make_model()
    path = forge_inbox / "a.safetensors"
    lora_file(path, 3)
    masks = torch.zeros(2, 8, 8)
    masks[0, :, :4] = 1.0
    masks[1, :2] = 1.0
    spec = {"loras": [{"name": str(path), "strength": 1.0}], "trace": {"buckets": 2, "grid": 2, "features": ["left", "top"]}}
    _, state, latent, _ = run(model, spec, trace=True, masks=masks)
    assert find_state(Patcher(model).clone()) is None
    header, data = state.recorder.finalize()
    lora = header["loras"][0]
    modules = lora["modules"]
    assert header["version"] == 1 and header["steps"] == 4 and header["buckets"] == [0, 2]
    assert header["grid"] == [2, 2] and header["features"] == ["left", "top"]
    assert [m["name"] for m in modules][:2] == ["attn.to_q", "attn.to_out.0"]
    assert modules[-1]["block"] == "global" and modules[-1]["name"] == "img_in"
    assert {m["block"] for m in modules} == {0, 1, "global"}
    M, K = len(modules), max(m["rank"] for m in modules)
    shapes = {a["name"]: a["shape"] for a in header["arrays"]}
    assert shapes == {"push": [1, M, 4], "inside": [1, M, K, 2, 2], "outside": [1, M, K, 2], "spatial": [1, 32, 2, 2, 2]}
    offsets = [a["offset"] for a in header["arrays"]]
    sizes = [2 * int(torch.tensor(a["shape"]).prod()) for a in header["arrays"]]
    assert offsets == [0, sizes[0], sizes[0] + sizes[1], sizes[0] + sizes[1] + sizes[2]] and len(data) == sum(sizes)
    arrays = {a["name"]: torch.frombuffer(bytearray(data), dtype=torch.float16, count=sizes[i] // 2, offset=offsets[i]).reshape(a["shape"]).float() for i, a in enumerate(header["arrays"])}
    assert bool((arrays["push"][0, :M - 0] > 0).all())
    assert float(arrays["spatial"][0, 0].sum()) > 0 and float(arrays["spatial"][0, 5].sum()) == 0
    # a component beyond a module's rank stays zero
    rank0 = modules[0]["rank"]
    assert float(arrays["inside"][0, 0, rank0:].abs().sum()) == 0
    assert bool((arrays["inside"][0, 0, :rank0] > 0).any()) and bool((arrays["outside"][0, 0, :rank0] > 0).any())
    # a global layer acts on the whole picture: its components push outside every mask, never inside one
    rank_global = modules[-1]["rank"]
    assert bool((arrays["outside"][0, M - 1, :rank_global] > 0).any()) and float(arrays["inside"][0, M - 1].abs().sum()) == 0


def test_trace_push_matches_the_definition(forge_inbox):
    model = make_model()
    path = forge_inbox / "a.safetensors"
    tensors = lora_file(path, 3)
    spec = {"loras": [{"name": str(path), "strength": 1.0}], "trace": {"buckets": 1, "grid": 4, "features": []}}
    captured = {}
    target = model.diffusion_model.transformer_blocks[0].attn.to_q
    target.register_forward_pre_hook(lambda module, args: captured.update(x=args[0].detach()))
    _, state, _, _ = run(model, spec, trace=True, steps=1)
    x = captured["x"][:, TEXT:]
    y = x @ target.weight.detach().T
    up, down = tensors["diffusion_model.transformer_blocks.0.attn.to_q.lora_B.weight"], tensors["diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight"]
    expected = ((x @ (up @ down).T).norm() / y.norm()).item()
    header, data = state.recorder.finalize()
    push = torch.frombuffer(bytearray(data), dtype=torch.float16, count=int(torch.tensor(header["arrays"][0]["shape"]).prod())).reshape(header["arrays"][0]["shape"])
    assert abs(float(push[0, 0, 0]) - expected) < 5e-3 * max(expected, 1.0)
    assert header["features"] == [""]


def test_compose_then_reload_is_the_chosen_sum(forge_inbox):
    model = make_model()
    first, second = forge_inbox / "a.safetensors", forge_inbox / "b.safetensors"
    lora_file(first, 3)
    lora_file(second, 4)
    key_map = loading.KeyMap.for_model(model)
    fa, fb = loading.FACTORS.get(str(first), key_map), loading.FACTORS.get(str(second), key_map)
    chosen = [
        {"source": 0, "module": "0.attn.to_q", "k": 0, "scale": 1.0},
        {"source": 0, "module": "0.attn.to_q", "k": 2, "scale": 0.5},
        {"source": 1, "module": "0.attn.to_q", "k": 1, "scale": -1.0},
        {"source": 1, "module": "1.img_mlp.gate_up", "k": 0, "scale": 2.0},
        {"source": 0, "module": "global.img_in", "k": 1, "scale": 1.0},
    ]
    spec = {
        "sources": [{"name": str(first), "sha256": fa.sha256}, {"name": str(second), "sha256": fb.sha256}],
        "components": chosen, "rank": None, "metadata": {"name": "Eyes", "aistudio.forge": "{}"}, "filename": "Eyes!",
    }
    out = forge_inbox / "out"
    path, report = compose_module.write_composed(spec, out, key_map=key_map)
    assert path.name == "Eyes.safetensors" and report["rank"] == 3 and report["modules"] == 3
    saved = load_file(str(path))
    assert all(t.dtype == (torch.float32 if k.endswith(".alpha") else torch.bfloat16) for k, t in saved.items())
    assert saved["diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight"].shape == (3, DIM)
    assert float(saved["diffusion_model.transformer_blocks.0.attn.to_q.alpha"]) == 3.0

    def expected(key):
        total = 0
        for item in chosen:
            if item["module"] != key:
                continue
            module = (fa, fb)[item["source"]].modules[key]
            k = item["k"]
            total = total + item["scale"] * module.s[k] * module.u[:, k:k + 1] @ module.v[:, k:k + 1].T
        return total

    reloaded = loading.FACTORS.get(str(path), key_map)
    for key in ("0.attn.to_q", "1.img_mlp.gate_up", "global.img_in"):
        module = reloaded.modules[key]
        actual = module.u @ torch.diag(module.s) @ module.v.T
        target = expected(key)
        assert torch.linalg.norm(actual - target) <= 0.02 * torch.linalg.norm(target)
    from safetensors import safe_open

    with safe_open(str(path), "pt") as handle:
        assert handle.metadata() == {"name": "Eyes", "aistudio.forge": "{}"}
    # a second compose does not overwrite the first
    again, _ = compose_module.write_composed(spec, out, key_map=key_map)
    assert again.name == "Eyes-2.safetensors"


def test_compose_compression_keeps_the_leading_energy(forge_inbox):
    model = make_model()
    path = forge_inbox / "a.safetensors"
    lora_file(path, 3, ranks=(4, 4))
    key_map = loading.KeyMap.for_model(model)
    factors = loading.FACTORS.get(str(path), key_map)
    ks = range(factors.modules["0.attn.to_q"].rank)
    spec = {"sources": [{"name": str(path), "sha256": factors.sha256}], "components": [{"source": 0, "module": "0.attn.to_q", "k": k, "scale": 1.0} for k in ks], "rank": 2, "metadata": {}, "filename": "small"}
    out, report = compose_module.write_composed(spec, forge_inbox / "o", key_map=key_map)
    saved = load_file(str(out))
    assert saved["diffusion_model.transformer_blocks.0.attn.to_q.lora_A.weight"].shape[0] == 2 and report["rank"] == 2
    s = factors.modules["0.attn.to_q"].s
    assert abs(report["energy"] - float((s[:2] ** 2).sum() / (s ** 2).sum())) < 1e-5


def test_compose_refuses_a_changed_source(forge_inbox):
    model = make_model()
    path = forge_inbox / "a.safetensors"
    lora_file(path, 3)
    spec = {"sources": [{"name": str(path), "sha256": "0" * 64}], "components": [{"source": 0, "module": "0.attn.to_q", "k": 0, "scale": 1.0}], "rank": None, "metadata": {}, "filename": "x"}
    with pytest.raises(ValueError, match="sha256"):
        compose_module.write_composed(spec, forge_inbox / "o", key_map=loading.KeyMap.for_model(model))


def test_resolve_refuses_paths_outside_the_forge_inbox(forge_inbox, tmp_path_factory):
    outside = tmp_path_factory.mktemp("elsewhere") / "x.safetensors"
    outside.write_bytes(b"x")
    with pytest.raises(ValueError):
        loading.resolve_lora_path(str(outside))


def test_cache_evicts_the_least_recently_used(forge_inbox, monkeypatch):
    model = make_model()
    key_map = loading.KeyMap.for_model(model)
    paths = []
    for seed in range(3):
        path = forge_inbox / f"{seed}.safetensors"
        lora_file(path, seed)
        paths.append(str(path))
    first = loading.FACTORS.get(paths[0], key_map)
    monkeypatch.setenv(loading.CACHE_MB_ENV, "0.0001")
    loading.FACTORS.get(paths[1], key_map)
    loading.FACTORS.get(paths[2], key_map)
    assert list(loading.FACTORS.items) == [loading.file_sha256(paths[2])]
    assert first.sha256 != loading.file_sha256(paths[2])
