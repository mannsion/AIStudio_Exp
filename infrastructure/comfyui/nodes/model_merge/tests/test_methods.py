import importlib.util
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parents[1] / "merging" / "methods.py"
_spec = importlib.util.spec_from_file_location("model_merge_methods", _PATH)
methods = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(methods)

METHODS = methods.METHODS
SHAPES = [(8, 6), (7,), ()]


def run(method_id, inputs, alpha=1.0, base=None, weights=None, params=None, seed=0, key="blocks.0.attn.wq.weight"):
    spec = METHODS[method_id]
    return spec.fn(
        inputs=inputs,
        weights=weights if weights is not None else [1.0] * len(inputs),
        base=base,
        alpha=alpha,
        params=params or {},
        seed=seed,
        key=key,
    )


def tensors(shape, count, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=generator) for _ in range(count)]


def input_count(spec):
    return max(spec.inputs[0], 3 if spec.id == "geometric_median" else spec.inputs[0])


def test_registry_matches_contract():
    assert list(METHODS) == [
        "weighted_sum", "slerp", "geometric_sum", "add_cosine_a", "add_cosine_b", "crossover", "tensor_sum", "top_k_tensor_sum",
        "rotate", "n_average", "geometric_median", "add_difference", "train_difference", "add_opposite", "clamped_add_opposite",
        "add_perpendicular", "multiply_quotient", "task_arithmetic", "ties", "dare", "della", "breadcrumbs", "model_stock",
    ]
    assert METHODS["rotate"].zero_is_anchor is False
    assert all(spec.zero_is_anchor for key, spec in METHODS.items() if key != "rotate")
    assert METHODS["ties"].needs_base and not METHODS["slerp"].needs_base
    assert METHODS["della"].params["della_eps"] == (0.1, 0.0, 1.0)
    assert set(methods.LORA_METHODS) == {"sum", "task_arithmetic", "ties", "dare", "della", "breadcrumbs"}
    assert all(not spec.needs_base for spec in methods.LORA_METHODS.values())


def test_validate_params_fills_defaults_and_refuses_bad_input():
    assert methods.validate_params("ties", None) == {"k": 0.2, "vote_sgn": False, "apply_stock": False, "apply_median": False}
    assert methods.validate_params("geometric_median", {"maxiter": 5})["maxiter"] == 5
    assert methods.validate_params("dare", {"ties": False})["ties"] is False
    with pytest.raises(ValueError, match="no parameter 'nope'"):
        methods.validate_params("ties", {"nope": 1})
    with pytest.raises(ValueError, match="between"):
        methods.validate_params("ties", {"k": 2})
    with pytest.raises(ValueError, match="number"):
        methods.validate_params("ties", {"k": "high"})
    with pytest.raises(ValueError, match="true or false"):
        methods.validate_params("ties", {"vote_sgn": "yes"})
    with pytest.raises(ValueError, match="Unknown"):
        methods.validate_params("nope", {})


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("method_id", list(METHODS))
def test_every_method_is_finite_with_the_input_shape(method_id, shape):
    spec = METHODS[method_id]
    xs = tensors(shape, input_count(spec))
    base = tensors(shape, 1, seed=9)[0] if spec.needs_base else None
    out = run(method_id, xs, alpha=0.7, base=base)
    assert out.shape == xs[0].shape
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("method_id", [m for m in METHODS if m != "rotate"])
def test_alpha_zero_returns_the_anchor(method_id, shape):
    spec = METHODS[method_id]
    xs = tensors(shape, input_count(spec))
    base = tensors(shape, 1, seed=9)[0] if spec.needs_base else None
    out = run(method_id, xs, alpha=0.0, base=base)
    # consensus methods anchor on the base; blend, average and difference methods on the first input
    anchor = base if spec.group == "consensus" else xs[0]
    assert torch.equal(out, anchor)


def test_weighted_sum_endpoints():
    a, b = tensors((5, 4), 2)
    assert torch.equal(run("weighted_sum", [a, b], alpha=0.0), a)
    assert torch.allclose(run("weighted_sum", [a, b], alpha=1.0), b)
    assert torch.allclose(run("weighted_sum", [a, b], alpha=0.25), a * 0.75 + b * 0.25, atol=1e-6)


def test_slerp_endpoints_and_midpoint_norm():
    a, b = tensors((6, 5), 2)
    assert torch.allclose(run("slerp", [a, b], alpha=1.0), b, atol=1e-5)
    mid = run("slerp", [a, b], alpha=0.5)
    assert mid.norm() == pytest.approx(float((a.norm() + b.norm()) / 2), rel=1e-4)
    vec = tensors((9,), 2)
    assert torch.allclose(run("slerp", vec, alpha=0.5), (vec[0] + vec[1]) / 2, atol=1e-6)


def test_blend_endpoints_toward_b():
    a, b = tensors((6, 5), 2)
    assert torch.allclose(run("crossover", [a, b], alpha=1.0), b)
    assert torch.allclose(run("geometric_sum", [a.abs() + 0.1, b.abs() + 0.1], alpha=1.0), b.abs() + 0.1, atol=1e-5)
    assert torch.allclose(run("tensor_sum", [a, b], alpha=1.0, params={"width": 1.0}), b)


def test_tensor_sum_copies_a_region_without_touching_inputs():
    a, b = tensors((10, 3), 2)
    a0, b0 = a.clone(), b.clone()
    out = run("tensor_sum", [a, b], alpha=1.0, params={"width": 0.5, "offset": 0.0})
    assert torch.equal(out[:5], b[:5]) and torch.equal(out[5:], a[5:])
    assert torch.equal(a, a0) and torch.equal(b, b0)


def test_top_k_tensor_sum_keeps_a_values_with_b_ordering():
    a, b = tensors((20,), 2)
    out = run("top_k_tensor_sum", [a, b], alpha=1.0, params={"width": 1.0})
    assert torch.allclose(out.sort()[0], a.sort()[0])
    assert torch.equal(out.argsort(), b.argsort())


def test_add_difference_with_b_equal_c_gives_a():
    a, b = tensors((6, 5), 2)
    assert torch.allclose(run("add_difference", [a, b], alpha=1.0, base=b), a)
    assert torch.allclose(run("add_difference", [a, b], alpha=0.5, base=a), a + 0.5 * (b - a), atol=1e-6)


def test_difference_methods_return_a_when_b_equals_c():
    a, b = tensors((6, 5), 2)
    for method_id in ("train_difference", "add_opposite", "clamped_add_opposite", "add_perpendicular"):
        assert torch.allclose(run(method_id, [a, b], alpha=1.0, base=b), a, atol=1e-5), method_id


def test_rotate_aligns_a_toward_b_and_alpha_blends():
    generator = torch.Generator().manual_seed(3)
    a = torch.randn(12, 6, generator=generator)
    q, _ = torch.linalg.qr(torch.randn(6, 6, generator=generator))
    b = a @ q
    aligned = run("rotate", [a, b], alpha=0.0, params={"alignment": 1.0, "centralization": 0.0})
    assert torch.allclose(aligned, b, atol=1e-4)
    assert torch.allclose(run("rotate", [a, b], alpha=1.0), b, atol=1e-6)
    assert torch.allclose(run("rotate", [a, b], alpha=0.0, params={"alignment": 0.0}), a)
    wide = torch.randn(4, 9, generator=generator)
    assert torch.isfinite(run("rotate", [wide, torch.randn(4, 9, generator=generator)], alpha=0.3, params={"alignment": 0.5})).all()


def test_n_average_uses_input_weights():
    xs = tensors((4, 3), 3)
    out = run("n_average", xs, alpha=1.0, weights=[1.0, 2.0, 1.0])
    assert torch.allclose(out, (xs[0] + 2 * xs[1] + xs[2]) / 4, atol=1e-6)
    out = run("n_average", xs, alpha=0.5, weights=[1.0, 1.0, 1.0])
    assert torch.allclose(out, xs[0] + 0.5 * (sum(xs) / 3 - xs[0]), atol=1e-6)


def test_geometric_median_of_identical_inputs_is_unchanged():
    x = tensors((5, 4), 1)[0]
    assert torch.allclose(run("geometric_median", [x, x.clone(), x.clone()], alpha=1.0), x, atol=1e-6)


def test_geometric_median_ignores_one_outlier():
    x = torch.zeros(6)
    out = run("geometric_median", [x, x + 0.01, x - 0.01, x + 100.0], alpha=1.0)
    assert out.abs().max() < 1.0


def test_task_arithmetic_sums_weighted_deltas():
    base = tensors((5, 4), 1, seed=5)[0]
    a, b = tensors((5, 4), 2)
    out = run("task_arithmetic", [a, b], alpha=0.5, base=base, weights=[1.0, 0.5])
    assert torch.allclose(out, base + 0.5 * ((a - base) + 0.5 * (b - base)), atol=1e-6)


def test_ties_single_delta_with_full_keep_is_base_plus_delta():
    base = tensors((6, 5), 1, seed=5)[0]
    a = tensors((6, 5), 1)[0]
    out = run("ties", [a], alpha=0.8, base=base, params={"k": 1.0})
    assert torch.allclose(out, base + 0.8 * (a - base), atol=1e-6)


def test_ties_elects_the_majority_sign():
    base = torch.zeros(3)
    out = run("ties", [torch.tensor([1.0, 1.0, 1.0]), torch.tensor([2.0, 2.0, -0.5]), torch.tensor([3.0, -1.0, -0.5])],
              alpha=1.0, base=base, params={"k": 1.0})
    assert torch.allclose(out, torch.tensor([2.0, 1.5, -0.5]))


def test_ties_trim_keeps_the_largest_entries():
    base = torch.zeros(10)
    delta = torch.arange(1.0, 11.0)
    out = run("ties", [delta, delta], alpha=1.0, base=base, params={"k": 0.3})
    assert (out != 0).sum() == 3 and out[-1] == 10.0


def test_dare_without_dropout_is_task_arithmetic():
    base = tensors((6, 5), 1, seed=5)[0]
    xs = tensors((6, 5), 3)
    expected = run("task_arithmetic", xs, alpha=0.9, base=base)
    out = run("dare", xs, alpha=0.9, base=base, params={"probability": 0.0, "ties": False})
    assert torch.allclose(out, expected, atol=1e-5)
    single = run("dare", xs[:1], alpha=0.9, base=base, params={"probability": 0.0})
    assert torch.allclose(single, run("task_arithmetic", xs[:1], alpha=0.9, base=base), atol=1e-5)


def test_dare_drops_and_rescales_deterministically():
    base = torch.zeros(4000)
    x = torch.ones(4000)
    one = run("dare", [x], alpha=1.0, base=base, params={"probability": 0.75}, seed=7)
    again = run("dare", [x], alpha=1.0, base=base, params={"probability": 0.75}, seed=7)
    other = run("dare", [x], alpha=1.0, base=base, params={"probability": 0.75}, seed=8)
    assert torch.equal(one, again) and not torch.equal(one, other)
    assert set(one.unique().tolist()) <= {0.0, 4.0}
    assert one.mean() == pytest.approx(1.0, abs=0.1)
    assert not torch.equal(one, run("dare", [x], alpha=1.0, base=base, params={"probability": 0.75}, seed=7, key="other.key"))


def test_della_keeps_larger_deltas_more_often():
    base = torch.zeros(20000)
    delta = torch.linspace(0.01, 1.0, 20000)
    out = run("della", [delta], alpha=1.0, base=base, params={"probability": 0.5, "della_eps": 0.4, "rescale": False}, seed=1)
    kept = out != 0
    assert kept[10000:].float().mean() > kept[:10000].float().mean() + 0.1


def test_breadcrumbs_masks_both_ends_of_the_magnitudes():
    base = torch.zeros(100)
    delta = torch.arange(1.0, 101.0)
    out = run("breadcrumbs", [delta], alpha=1.0, base=base, params={"density": 0.8, "gamma": 0.05})
    kept = out != 0
    assert kept.sum() == 75
    assert out.max() == 95.0 and out[kept].min() == 21.0
    full = run("breadcrumbs", [delta], alpha=1.0, base=base, params={"density": 1.0, "gamma": 0.0})
    assert torch.equal(full, delta)


def test_model_stock_of_identical_inputs_is_that_model():
    base = tensors((6, 5), 1, seed=5)[0]
    x = tensors((6, 5), 1)[0]
    out = run("model_stock", [x, x.clone(), x.clone()], alpha=1.0, base=base)
    assert torch.allclose(out, x, atol=1e-5)


def test_model_stock_shrinks_orthogonal_deltas():
    base = torch.zeros(2)
    out = run("model_stock", [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])], alpha=1.0, base=base)
    assert torch.allclose(out, torch.zeros(2), atol=1e-6)


def test_lora_methods_work_without_a_base():
    xs = tensors((5, 4), 2)
    total = methods.LORA_METHODS["sum"].fn(inputs=xs, weights=[1.0, 1.0], base=None, alpha=1.0, params={}, seed=0, key="k")
    assert torch.allclose(total, xs[0] + xs[1], atol=1e-6)
    merged = methods.LORA_METHODS["ties"].fn(inputs=xs, weights=[1.0, 1.0], base=None, alpha=1.0, params={"k": 1.0}, seed=0, key="k")
    assert torch.isfinite(merged).all()
