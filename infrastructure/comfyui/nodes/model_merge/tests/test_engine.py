import json
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

# the package is loaded without its __init__ (which needs the save node and ComfyUI's server)
PACK = Path(__file__).resolve().parents[1]
_package = types.ModuleType("model_merge")
_package.__path__ = [str(PACK)]
sys.modules["model_merge"] = _package

from model_merge.merging import cache as cache_module  # noqa: E402
from model_merge.merging import engine, sources  # noqa: E402
from model_merge.merging.recipe import parse_recipe  # noqa: E402


def make_recipe(tmp_path, files, **overrides):
    recipe = {
        "v": 1, "kind": "model", "tag": "exp/one", "label": "v1", "arch": "generic", "layout": "split", "dtype": "fp32", "device": "cpu",
        "seed": 0, "clamp": False, "preview": None, "clip_type": None,
        "sources": {letter: {"folder": "diffusion_models", "file": name, "sha256": None} for letter, name in files.items()},
        "components": {
            "model": {
                "mode": "merge", "method": "weighted_sum", "base": None, "inputs": [["A", 1.0], ["B", 1.0]], "params": {}, "default": 0.5,
                "rules": [], "strip": ["model.diffusion_model.", "diffusion_model."], "prefix": "",
            },
            "text_encoder": {"mode": "engine"},
            "vae": {"mode": "engine"},
        },
        "loras": [], "lora_merge": None,
    }
    recipe.update(overrides)
    return recipe


@pytest.fixture(autouse=True)
def local_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "resolve", lambda folder, file: str(tmp_path / file))
    return tmp_path


def write(tmp_path, name, tensors):
    save_file(tensors, str(tmp_path / name))


def run(recipe_json, component="model"):
    recipe = parse_recipe(recipe_json)
    stats = engine.MergeStats()
    return dict(engine.stream_component(recipe, component, device="cpu", stats=stats, free=False)), stats


def test_weighted_sum_with_rules_and_prefixes(tmp_path):
    a = {"blocks.0.w": torch.zeros(4, 4), "blocks.1.w": torch.zeros(4, 4), "bias": torch.zeros(4)}
    b = {"model.diffusion_model." + key: torch.ones_like(value) for key, value in a.items()}
    write(tmp_path, "a.safetensors", a)
    write(tmp_path, "b.safetensors", b)
    recipe = make_recipe(tmp_path, {"A": "a.safetensors", "B": "b.safetensors"})
    recipe["components"]["model"]["rules"] = [["^blocks\\.0\\.", 1.0], ["^blocks\\.1\\.", 0.0]]
    out, stats = run(recipe)
    # the anchor's file order (safetensors lists its tensors sorted)
    assert list(out) == ["bias", "blocks.0.w", "blocks.1.w"]
    assert torch.allclose(out["blocks.0.w"], torch.ones(4, 4))
    assert torch.allclose(out["blocks.1.w"], torch.zeros(4, 4))
    assert torch.allclose(out["bias"], torch.full((4,), 0.5))
    assert stats.merged == 2 and stats.copied == 1


def test_keep_mode_yields_the_source(tmp_path):
    write(tmp_path, "a.safetensors", {"w": torch.arange(4.0)})
    recipe = make_recipe(tmp_path, {"A": "a.safetensors"})
    recipe["components"]["model"] = {"mode": "keep", "source": "A"}
    out, _ = run(recipe)
    assert torch.equal(out["w"], torch.arange(4.0))


def test_plain_fp8_source_is_cast(tmp_path):
    values = torch.tensor([[1.0, 2.0], [0.5, -1.0]])
    write(tmp_path, "a.safetensors", {"w": values})
    write(tmp_path, "b.safetensors", {"w": values.to(torch.float8_e4m3fn)})
    out, _ = run(make_recipe(tmp_path, {"A": "a.safetensors", "B": "b.safetensors"}))
    assert torch.allclose(out["w"], values, atol=0.05)
    handle = sources.SourceFile(str(tmp_path / "b.safetensors"))
    handle.logical_keys()
    assert handle.quantized("w") == "fp8"


def test_missing_key_and_shape_mismatch_keep_the_anchor(tmp_path):
    write(tmp_path, "a.safetensors", {"w": torch.zeros(3, 3), "only_a": torch.zeros(2), "odd": torch.zeros(2, 2)})
    write(tmp_path, "b.safetensors", {"w": torch.ones(3, 3), "odd": torch.ones(5, 5), "only_b": torch.ones(1)})
    out, stats = run(make_recipe(tmp_path, {"A": "a.safetensors", "B": "b.safetensors"}))
    assert torch.allclose(out["w"], torch.full((3, 3), 0.5))
    assert torch.equal(out["only_a"], torch.zeros(2))
    assert torch.equal(out["odd"], torch.zeros(2, 2))
    text = " ".join(stats.warnings)
    assert "only_a" in text and "odd" in text and "only_b" in text


def test_dtype_cast_and_clamp(tmp_path):
    write(tmp_path, "a.safetensors", {"w": torch.zeros(4)})
    write(tmp_path, "b.safetensors", {"w": torch.ones(4)})
    recipe = make_recipe(tmp_path, {"A": "a.safetensors", "B": "b.safetensors"}, dtype="bf16", clamp=True)
    recipe["components"]["model"]["default"] = 1.5
    out, _ = run(recipe)
    assert out["w"].dtype == torch.bfloat16
    assert float(out["w"].max()) <= 1.0


def test_layout_matches_the_stream(tmp_path):
    write(tmp_path, "a.safetensors", {"x": torch.zeros(2, 3), "y": torch.zeros(5)})
    write(tmp_path, "b.safetensors", {"x": torch.zeros(2, 3), "y": torch.zeros(5)})
    recipe = parse_recipe(make_recipe(tmp_path, {"A": "a.safetensors", "B": "b.safetensors"}))
    assert engine.component_layout(recipe, "model") == [("x", (2, 3)), ("y", (5,))]
    assert engine.estimate_bytes(recipe, "model") == (6 + 5) * 4


def test_key_ignores_tag_and_label_only(tmp_path):
    base = make_recipe(tmp_path, {"A": "a.safetensors", "B": "b.safetensors"})
    renamed = dict(base, tag="other/two", label="renamed")
    changed = dict(base, seed=5)
    assert parse_recipe(base).key == parse_recipe(renamed).key
    assert parse_recipe(base).key != parse_recipe(changed).key


def test_bad_recipes_are_refused(tmp_path):
    base = make_recipe(tmp_path, {"A": "a.safetensors", "B": "b.safetensors"})
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_recipe("{")
    with pytest.raises(ValueError, match="unknown merge method"):
        parse_recipe(dict(base, components=dict(base["components"], model=dict(base["components"]["model"], method="nope"))))
    with pytest.raises(ValueError, match="inputs"):
        parse_recipe(dict(base, components=dict(base["components"], model=dict(base["components"]["model"], inputs=[["A", 1.0]]))))


def test_cache_lru_eviction_and_drop_by_tag(monkeypatch):
    monkeypatch.setattr(cache_module, "host_available", lambda: 10 ** 12)
    monkeypatch.setenv(cache_module.BUDGET_ENV, "1")
    monkeypatch.setenv(cache_module.RESERVE_ENV, "0")
    cache = cache_module.MergeCache()
    mb = 1024 * 1024

    def entry(key, tag, size):
        return cache_module.Entry(key, tag, key, "model", "generic", size)

    assert cache.put(entry("a", "exp/a", mb // 2))
    assert cache.put(entry("b", "exp/b", mb // 2))
    cache.get("a")
    assert cache.put(entry("c", "exp/c", mb // 2))
    assert set(cache.entries) == {"a", "c"}
    assert not cache.put(entry("big", "exp/big", 2 * mb))
    assert cache.drop(tags=["exp/a"]) == (1, mb // 2)
    assert set(cache.entries) == {"c"}
    assert cache.drop(everything=True)[0] == 1


def test_cache_respects_the_host_reserve(monkeypatch):
    monkeypatch.setattr(cache_module, "host_available", lambda: 100)
    monkeypatch.setenv(cache_module.BUDGET_ENV, "1024")
    monkeypatch.setenv(cache_module.RESERVE_ENV, "1")
    cache = cache_module.MergeCache()
    assert not cache.put(cache_module.Entry("x", "t", "x", "model", "generic", 10))
    assert json.dumps(cache.stats())


# --- recipe graphs ---

def graph_recipe(tmp_path, files, nodes, output, **overrides):
    recipe = make_recipe(tmp_path, files, **overrides)
    recipe["components"]["model"] = {"mode": "graph", "nodes": nodes, "output": output, "strip": ["model.diffusion_model.", "diffusion_model."], "prefix": ""}
    return recipe


def node(node_id, method, inputs, base=None, default=1.0, rules=(), params=None):
    return {"id": node_id, "method": method, "base": base, "inputs": inputs, "params": params or {}, "default": default, "rules": list(rules)}


def constant_files(tmp_path, **values):
    for letter, value in values.items():
        write(tmp_path, f"{letter.lower()}.safetensors", {"w": torch.full((2, 2), float(value)), "v": torch.full((3,), float(value))})
    return {letter: f"{letter.lower()}.safetensors" for letter in values}


def test_three_node_graph_matches_the_hand_computation(tmp_path):
    files = constant_files(tmp_path, A=2, B=4, C=1, D=0.5, E=9)
    nodes = [
        node("n1", "weighted_sum", [["A", 1.0, None], ["B", 1.0, None]], default=0.5),
        node("n2", "add_difference", [["n1", 1.0, None], ["C", 1.0, None]], base="D"),
        node("n3", "task_arithmetic", [["n2", 1.0, None], ["E", 0.5, None]], base="A", default=0.5),
    ]
    out, stats = run(graph_recipe(tmp_path, files, nodes, "n3"))
    # n1 = 3, n2 = 3 + (1 - .5) = 3.5, n3 = A + .5 * (1 * (3.5 - 2) + .5 * (9 - 2)) = 2 + .5 * 5 = 4.5
    assert torch.allclose(out["w"], torch.full((2, 2), 4.5))
    assert torch.allclose(out["v"], torch.full((3,), 4.5))
    assert stats.merged == 2 and not stats.warnings


def test_input_weight_maps_scale_per_key(tmp_path):
    files = constant_files(tmp_path, A=0, B=1, C=2)
    inputs = [["B", 1.0, {"default": 1.0, "rules": [["^w$", 0.0]]}], ["C", 0.5, None]]
    out, _ = run(graph_recipe(tmp_path, files, [node("n1", "task_arithmetic", inputs, base="A")], "n1"))
    # w: B is silenced, only .5 * (2 - 0); v: 1 + 1
    assert torch.allclose(out["w"], torch.full((2, 2), 1.0))
    assert torch.allclose(out["v"], torch.full((3,), 2.0))


def test_merge_mode_equals_a_one_node_graph(tmp_path):
    files = constant_files(tmp_path, A=2, B=4)
    merged, _ = run(make_recipe(tmp_path, files))
    nodes = [node("n1", "weighted_sum", [["A", 1.0], ["B", 1.0]], default=0.5)]
    graph, _ = run(graph_recipe(tmp_path, files, nodes, "n1"))
    assert list(merged) == list(graph)
    assert all(torch.equal(merged[key], graph[key]) for key in merged)
    # a weight map is accepted in merge mode too
    recipe = make_recipe(tmp_path, files)
    recipe["components"]["model"]["inputs"] = [["A", 1.0, None], ["B", 1.0, {"default": 2.0, "rules": []}]]
    assert torch.allclose(run(recipe)[0]["w"], torch.full((2, 2), 3.0))


def test_layout_follows_the_anchor_chain_and_missing_keys_pass_through(tmp_path):
    write(tmp_path, "a.safetensors", {"x": torch.zeros(2), "y": torch.zeros(2)})
    write(tmp_path, "b.safetensors", {"x": torch.ones(2), "y": torch.ones(2), "z": torch.ones(2)})
    write(tmp_path, "c.safetensors", {"x": torch.full((2,), 4.0)})
    files = {"A": "a.safetensors", "B": "b.safetensors", "C": "c.safetensors"}
    nodes = [node("n1", "weighted_sum", [["B", 1.0], ["A", 1.0]], default=0.5), node("n2", "weighted_sum", [["n1", 1.0], ["C", 1.0]], default=0.5)]
    recipe = parse_recipe(graph_recipe(tmp_path, files, nodes, "n2"))
    # n2 leads with n1, which leads with B
    assert recipe.components["model"].anchor == "B"
    assert engine.component_layout(recipe, "model") == [("x", (2,)), ("y", (2,)), ("z", (2,))]
    stats = engine.MergeStats()
    out = dict(engine.stream_component(recipe, "model", device="cpu", stats=stats, free=False))
    assert torch.allclose(out["x"], torch.full((2,), 2.25))
    # y: C lacks it, so n2 passes n1 (= .5) through; z: A lacks it, so n1 passes B's through (and C too)
    assert torch.allclose(out["y"], torch.full((2,), 0.5))
    assert torch.allclose(out["z"], torch.ones(2))
    assert any("y: missing in C" in text for text in stats.warnings)


def test_a_graph_reads_each_source_once_per_key(tmp_path, monkeypatch):
    files = constant_files(tmp_path, A=1, B=2)
    nodes = [node("n1", "weighted_sum", [["A", 1.0], ["B", 1.0]]), node("n2", "weighted_sum", [["n1", 1.0], ["A", 1.0]]), node("n3", "weighted_sum", [["n2", 1.0], ["n1", 1.0]])]
    reads = []
    original = sources.SourceFile.read
    monkeypatch.setattr(sources.SourceFile, "read", lambda self, key, device: (reads.append((self.label, key)), original(self, key, device))[1])
    run(graph_recipe(tmp_path, files, nodes, "n3"))
    assert len(reads) == len(set(reads)) == 4


def test_bad_graphs_are_refused_readably(tmp_path):
    files = {"A": "a.safetensors", "B": "b.safetensors"}

    def build(nodes, output="n1"):
        return graph_recipe(tmp_path, files, nodes, output)

    two = [["A", 1.0], ["B", 1.0]]
    with pytest.raises(ValueError, match="cycle"):
        parse_recipe(build([node("n1", "weighted_sum", [["A", 1.0], ["n2", 1.0]]), node("n2", "weighted_sum", [["n1", 1.0], ["B", 1.0]])]))
    with pytest.raises(ValueError, match="cycle"):
        parse_recipe(build([node("n1", "weighted_sum", two), node("n2", "weighted_sum", [["n2", 1.0], ["B", 1.0]])]))
    with pytest.raises(ValueError, match="known sources or operations"):
        parse_recipe(build([node("n1", "weighted_sum", [["A", 1.0], ["ghost", 1.0]])]))
    with pytest.raises(ValueError, match="takes 2..2 inputs"):
        parse_recipe(build([node("n1", "weighted_sum", [["A", 1.0]])]))
    with pytest.raises(ValueError, match="output"):
        parse_recipe(build([node("n1", "weighted_sum", two)], output="n9"))
    with pytest.raises(ValueError, match="used twice"):
        parse_recipe(build([node("n1", "weighted_sum", two), node("n1", "weighted_sum", two)]))
    with pytest.raises(ValueError, match="source letter"):
        parse_recipe(build([node("A", "weighted_sum", two)], output="A"))
    with pytest.raises(ValueError, match="weight map"):
        parse_recipe(build([node("n1", "weighted_sum", [["A", 1.0, 3], ["B", 1.0]])]))


def test_graph_key_covers_the_graph(tmp_path):
    files = {"A": "a.safetensors", "B": "b.safetensors"}
    one = graph_recipe(tmp_path, files, [node("n1", "weighted_sum", [["A", 1.0], ["B", 1.0]], default=0.5)], "n1")
    two = graph_recipe(tmp_path, files, [node("n1", "weighted_sum", [["A", 1.0], ["B", 1.0, {"default": 0.5, "rules": []}]], default=0.5)], "n1")
    assert parse_recipe(one).key == parse_recipe(dict(one, tag="x")).key
    assert parse_recipe(one).key != parse_recipe(two).key
