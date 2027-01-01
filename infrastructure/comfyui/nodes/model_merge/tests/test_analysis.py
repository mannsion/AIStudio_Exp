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

from model_merge.merging import analysis, sources  # noqa: E402


@pytest.fixture(autouse=True)
def local_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, "resolve", lambda folder, file: str(tmp_path / file))
    return tmp_path


def write(tmp_path, name, tensors):
    save_file(tensors, str(tmp_path / name))


def spec_for(files, **fields):
    spec = {
        "v": 1, "tag": "exp/one", "layout": "split", "strip": ["model.diffusion_model."], "prefix": "", "sample": 1, "seed": 0, "device": "cpu",
        "sources": {letter: name if isinstance(name, dict) else {"folder": "diffusion_models", "file": name, "sha256": None} for letter, name in files.items()},
    }
    spec.update(fields)
    return analysis.parse_spec(spec)


def test_compare_numbers_by_hand(tmp_path):
    write(tmp_path, "a.safetensors", {"w": torch.tensor([1.0, 0.0, 0.0, 0.0]), "b": torch.ones(2)})
    write(tmp_path, "b.safetensors", {"model.diffusion_model.w": torch.tensor([1.0, 1.0, 0.0, 0.0]), "model.diffusion_model.b": torch.ones(2)})
    write(tmp_path, "c.safetensors", {"w": torch.tensor([0.0, 0.0, 0.0, 0.0]), "b": torch.ones(2)})
    spec = spec_for({"A": "a.safetensors", "B": "b.safetensors", "C": "c.safetensors"}, kind="compare", members=["A", "B"], anchor="A", base="C")
    result = analysis.run(spec)
    rows = {row["key"]: row for row in result["keys"]}
    row = rows["w"]
    assert row["numel"] == 4 and row["shape"] == [4]
    assert row["norms"]["A"] == pytest.approx(1.0) and row["norms"]["B"] == pytest.approx(2 ** 0.5)
    assert row["rel"]["B"] == pytest.approx(1.0)  # |B-A| = 1, |A| = 1
    assert row["cos"]["B"] == pytest.approx(1 / 2 ** 0.5)
    # base C is zero here: the base norm is zero, so the ratios are guarded to 0
    assert row["tnorm"]["A"] == 0.0
    assert rows["b"]["rel"]["B"] == pytest.approx(0.0) and rows["b"]["cos"]["B"] == pytest.approx(1.0)
    # whole model: A = (1,0,0,0,1,1), B = (1,1,0,0,1,1): dot 3, |A|² 3, |B|² 4
    assert result["pairs"]["A|B"]["cos"] == pytest.approx(3 / (3 ** 0.5 * 4 ** 0.5))
    assert result["pairs"]["A|B"]["rel"] == pytest.approx(1 / 3 ** 0.5)
    assert result["kind"] == "compare" and result["anchor"] == "A" and result["base"] == "C"


def test_compare_task_vectors_and_conflict(tmp_path):
    base = torch.ones(4)
    write(tmp_path, "base.safetensors", {"w": base})
    write(tmp_path, "a.safetensors", {"w": base + torch.tensor([1.0, 1.0, -1.0, 0.0])})
    write(tmp_path, "b.safetensors", {"w": base + torch.tensor([1.0, -1.0, -1.0, 2.0])})
    spec = spec_for({"A": "a.safetensors", "B": "b.safetensors", "C": "base.safetensors"}, kind="compare", members=["A", "B"], anchor="A", base="C")
    result = analysis.run(spec)
    row = result["keys"][0]
    # task vectors (1,1,-1,0) and (1,-1,-1,2): only element 1 has opposite non-zero signs
    assert row["conflict"] == pytest.approx(0.25)
    assert row["tnorm"]["A"] == pytest.approx(3 ** 0.5 / 2)
    assert row["tcos"]["A|B"] == pytest.approx(1 / (3 ** 0.5 * 7 ** 0.5))
    assert result["pairs"]["A|B"]["tcos"] == pytest.approx(1 / (3 ** 0.5 * 7 ** 0.5))


def test_decompose_recovers_coefficients(tmp_path):
    torch.manual_seed(1)
    base = torch.randn(64, 8)
    tau_a, tau_b = torch.randn(64, 8), torch.randn(64, 8)
    other = torch.randn(16)
    va, vb = torch.randn(16), torch.randn(16)
    write(tmp_path, "base.safetensors", {"w": base, "v": other})
    write(tmp_path, "a.safetensors", {"w": base + tau_a, "v": other + va})
    write(tmp_path, "b.safetensors", {"w": base + tau_b, "v": other + vb})
    write(tmp_path, "t.safetensors", {"w": base + 0.3 * tau_a + 0.7 * tau_b, "v": other + 0.3 * va + 0.7 * vb})
    spec = spec_for(
        {"T": "t.safetensors", "A": "a.safetensors", "B": "b.safetensors", "C": "base.safetensors"},
        kind="decompose", target="T", parents=["A", "B"], base="C",
    )
    result = analysis.run(spec)
    row = next(item for item in result["keys"] if item["key"] == "w")
    assert row["coef"]["A"] == pytest.approx(0.3, abs=1e-4) and row["coef"]["B"] == pytest.approx(0.7, abs=1e-4)
    assert row["r2"] == pytest.approx(1.0, abs=1e-5) and row["residual"] < 1e-3
    assert result["overall"]["r2"] == pytest.approx(1.0, abs=1e-4)
    assert result["overall"]["coef"]["A"] == pytest.approx(0.3, abs=1e-3)


def test_contribution_of_a_recipe_candidate(tmp_path):
    write(tmp_path, "a.safetensors", {"w": torch.tensor([1.0, 0.0, 0.0, 0.0])})
    write(tmp_path, "b.safetensors", {"w": torch.tensor([0.0, 1.0, 0.0, 0.0])})
    recipe = {
        "v": 1, "kind": "model", "tag": "", "label": "", "arch": "generic", "layout": "split", "dtype": "fp32", "device": "cpu", "seed": 0,
        "clamp": False, "preview": None, "clip_type": None,
        "sources": {"A": {"folder": "diffusion_models", "file": "a.safetensors", "sha256": None}, "B": {"folder": "diffusion_models", "file": "b.safetensors", "sha256": None}},
        "components": {
            "model": {"mode": "merge", "method": "weighted_sum", "base": None, "inputs": [["A", 1.0], ["B", 1.0]], "params": {}, "default": 0.5, "rules": [], "strip": [], "prefix": ""},
            "text_encoder": {"mode": "engine"}, "vae": {"mode": "engine"},
        },
        "loras": [], "lora_merge": None,
    }
    spec = spec_for(
        {"A": "a.safetensors", "B": "b.safetensors", "M": {"recipe": recipe}}, kind="contribution", target="M", members=["A", "B"],
    )
    result = analysis.run(spec)
    row = result["keys"][0]
    # the candidate is (0.5, 0.5, 0, 0): 0.5*sqrt(2) away from a unit vector? |M-A| = |(-0.5, 0.5)| = 0.7071
    assert row["rel"]["A"] == pytest.approx(0.5 ** 0.5) and row["cos"]["A"] == pytest.approx(0.5 ** 0.5)
    assert row["rel"]["B"] == pytest.approx(row["rel"]["A"])
    assert result["candidate"] == "M"


def test_spec_validation_and_key():
    base = {"v": 1, "kind": "compare", "sources": {"A": {"folder": "f", "file": "a"}}, "members": ["A"]}
    first = analysis.parse_spec({**base, "tag": "x/1"})
    second = analysis.parse_spec({**base, "tag": "x/2"})
    assert first.key == second.key and first.anchor == "A"
    with pytest.raises(ValueError):
        analysis.parse_spec({**base, "members": ["Z"]})
    with pytest.raises(ValueError):
        analysis.parse_spec({**base, "kind": "decompose"})
    with pytest.raises(ValueError):
        analysis.parse_spec(json.dumps({**base, "sample": 0}))
