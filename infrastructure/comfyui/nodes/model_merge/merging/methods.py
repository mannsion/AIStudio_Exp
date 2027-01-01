"""Merge methods: how one tensor of a merged model is made from the same tensor of its sources.

Every method is `fn(*, inputs, weights, base, alpha, params, seed, key) -> Tensor`:
- `inputs`: the source tensors (float32, same shape and device), `weights`: one float per input,
- `base`: the base tensor for methods that need one (consensus and difference methods), else None,
- `alpha`: the per-key value from the recipe's rules (what it means is per method, see METHODS),
- `params`: the method's parameters (missing names take their defaults), `seed`: the recipe's base seed,
  `key`: the tensor name. Random methods draw from a `torch.Generator` on the tensors' device seeded with
  `seed + crc32(key)`, so a key always gets the same mask.
It returns a float32 tensor of the input shape. 0-D tensors are merged as one-element vectors.

Anchor: `base` for consensus methods, else `inputs[0]`. `alpha == 0` returns the anchor for every method except `rotate`.

The blend, average, difference and rotate maths is ported from sd-mecha (https://github.com/ljleb/sd-mecha,
MIT license, Copyright (c) ljleb): weighted_sum, slerp, geometric_sum, add_cosine, crossover, tensor_sum,
top_k_tensor_sum, rotate (orthogonal Procrustes), multiply_quotient, the train/opposite difference masks, TIES,
DARE/DELLA dropout and the Weiszfeld geometric median. Breadcrumbs (Davari and Belilovsky, 2023, arXiv:2312.06795)
and Model Stock (Jang et al., 2024, arXiv:2403.19522) are written from their papers.
"""

import functools
import math
import zlib
from dataclasses import dataclass, field, replace
from typing import Callable

import torch
from torch import Tensor


@dataclass(frozen=True)
class MethodSpec:
    id: str
    group: str
    label: str
    # (minimum, maximum) number of inputs
    inputs: tuple[int, int]
    needs_base: bool
    # name -> (default, minimum, maximum); booleans have no range (None, None)
    params: dict[str, tuple]
    zero_is_anchor: bool
    fn: Callable = field(repr=False, compare=False)
    # heavy per-tensor maths (SVD): the UI warns about it
    slow: bool = False


# --- helpers ---

def _is_zero(value: float) -> bool:
    return abs(value) <= 1e-12


def _generator(seed: int, key: str, device) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed((int(seed) + zlib.crc32(key.encode("utf-8"))) & 0x7FFFFFFFFFFFFFFF)
    return generator


def _method(method_id: str, anchor: str | None):
    """Wrap a method body: float32 inputs, 0-D as vectors, default parameters, and the alpha == 0 anchor.

    anchor: "first" (inputs[0]), "base" (the base, zeros without one) or None (no shortcut, the body decides).
    """

    def wrap(body):
        @functools.wraps(body)
        def run(*, inputs, weights, base, alpha, params, seed, key):
            if not inputs:
                raise ValueError(f"Method '{method_id}' needs at least one input.")
            shape = inputs[0].shape
            xs = [x.to(torch.float32).reshape(-1) if x.dim() == 0 else x.to(torch.float32) for x in inputs]
            b = None
            if base is not None:
                b = base.to(torch.float32)
                b = b.reshape(-1) if b.dim() == 0 else b
            if weights is None or len(weights) != len(xs):
                weights = [1.0] * len(xs)
            alpha = float(alpha)
            if anchor == "first" and _is_zero(alpha):
                out = xs[0]
            elif anchor == "base" and _is_zero(alpha):
                out = b if b is not None else torch.zeros_like(xs[0])
            else:
                out = body(xs, [float(w) for w in weights], b, alpha, validate_params(method_id, params), seed, key)
            return out.to(torch.float32).reshape(shape)

        return run

    return wrap


def _lerp(a: Tensor, b: Tensor, t) -> Tensor:
    return torch.lerp(a, b, t if isinstance(t, Tensor) else torch.tensor(float(t), device=a.device))


# --- blend ---

@_method("weighted_sum", "first")
def weighted_sum(xs, weights, base, alpha, params, seed, key):
    return _lerp(xs[0], xs[1], alpha)


@_method("slerp", "first")
def slerp(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    if a.dim() <= 1:
        return _lerp(a, b, alpha)
    na, nb = a.norm(), b.norm()
    if na < 1e-12 or nb < 1e-12:
        return _lerp(a, b, alpha)
    dot = ((a / na) * (b / nb)).sum().clamp(-1, 1)
    if dot > 0.9995:
        return _lerp(a, b, alpha)
    omega = torch.arccos(dot)
    mixed = ((a / na) * torch.sin((1 - alpha) * omega) + (b / nb) * torch.sin(alpha * omega)) / torch.sin(omega)
    mixed = mixed * (na + (nb - na) * alpha)
    return torch.where(torch.isfinite(mixed), mixed, _lerp(a, b, alpha))


@_method("geometric_sum", "first")
def geometric_sum(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    result = (torch.complex(a, torch.zeros_like(a)) ** (1 - alpha) * torch.complex(b, torch.zeros_like(b)) ** alpha).real
    return torch.where(torch.isfinite(result), result, a)


def _cosine_blend(a: Tensor, b: Tensor, similarity: Tensor, strength: float) -> Tensor:
    # sd-mecha's add_cosine with its threshold at 0: the less alike the columns, the more of B
    k = 1 - torch.clamp(similarity, 0, 1)
    return _lerp(a, torch.lerp(a, b, k), strength)


@_method("add_cosine_a", "first")
def add_cosine_a(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    similarity = torch.nn.functional.cosine_similarity(torch.nn.functional.normalize(a, dim=0), torch.nn.functional.normalize(b, dim=0), dim=0)
    return _cosine_blend(a, b, similarity, alpha)


@_method("add_cosine_b", "first")
def add_cosine_b(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    column = torch.nn.functional.cosine_similarity(a, b, dim=0)
    overall = (a * b).sum() / (a.norm() * b.norm()).clamp(min=1e-12)
    return _cosine_blend(a, b, (column + overall) / 2.0, alpha)


def _crossover_filter(shape, alpha: float, tilt: float, device) -> Tensor:
    # sd-mecha create_filter: 0 = low frequencies (A), 1 = high frequencies (B)
    alpha = min(max(alpha, 0.0), 1.0)
    tilt -= math.floor(tilt // 4 * 4)
    inverted = tilt > 2
    if inverted:
        alpha = 1 - alpha
    gradients = list(reversed([
        torch.linspace(0, 1, s, device=device)
        if i == 0 or s == 1 else
        # negative frequencies are in the second half of the dimension
        torch.cat([
            torch.linspace(0, (s - 1) // 2, s - s // 2, device=device),
            torch.linspace(s // 2, 1, s // 2, device=device),
        ]) / (s // 2)
        for i, s in enumerate(reversed(shape))
    ]))
    if len(shape) > 1:
        grids = torch.meshgrid(*(g ** 2 for g in gradients), indexing="ij")
        mesh = (torch.stack(grids).sum(dim=0) / len(shape)).sqrt()
    else:
        mesh = gradients[0]
    if tilt < 1e-10 or abs(tilt - 4) < 1e-10:
        result = (mesh > 1 - alpha).float()
    elif abs(tilt - 2) < 1e-10:
        result = (mesh < 1 - alpha).float()
    else:
        cot = 1 / math.tan(math.pi * tilt / 2)
        if tilt <= 1 or 2 < tilt <= 3:
            result = mesh * cot + alpha * cot + alpha - cot
        else:
            result = mesh * cot - alpha * cot + alpha
        result = result.clip(0, 1)
    return 1 - result if inverted else result


@_method("crossover", "first")
def crossover(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    tilt = params["tilt"]
    alpha = min(max(alpha, 0.0), 1.0)
    if alpha >= 1.0:
        return b
    if abs(tilt - 1.0) < 1e-10 or torch.equal(a, b):
        return _lerp(a, b, alpha)
    shape = a.shape
    a_dft = torch.fft.rfftn(a, s=shape)
    b_dft = torch.fft.rfftn(b, s=shape)
    mask = _crossover_filter(a_dft.shape, alpha, tilt, a.device)
    return torch.fft.irfftn((1 - mask) * a_dft + mask * b_dft, s=shape)


def _ratio_to_region(width: float, offset: float, n: int) -> tuple[int, int, bool]:
    if width < 0:
        offset += width
        width = -width
    width = min(width, 1)
    if offset < 0:
        offset = 1 + offset - int(offset)
    offset = math.fmod(offset, 1.0)
    if width + offset <= 1:
        return round(offset * n), round((width + offset) * n), False
    return round((width + offset - 1) * n), round(offset * n), True


@_method("tensor_sum", "first")
def tensor_sum(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    start, end, inverted = _ratio_to_region(params["width"], params["offset"], a.size(0))
    if inverted:
        copied = b.clone()
        copied[start:end] = a[start:end]
    else:
        copied = a.clone()
        copied[start:end] = b[start:end]
    return _lerp(a, copied, alpha)


def _kth_abs(values: Tensor, k: int) -> Tensor:
    if k <= 0:
        return torch.tensor(-1.0, device=values.device)
    return torch.kthvalue(values.abs(), min(k, values.numel()))[0]


@_method("top_k_tensor_sum", "first")
def top_k_tensor_sum(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    flat = a.reshape(-1)
    a_sorted = torch.sort(flat)[0]
    redistribute = torch.argsort(torch.argsort(b.reshape(-1), stable=True))
    start, end, inverted = _ratio_to_region(params["width"], params["offset"], flat.numel())
    low, high = _kth_abs(a_sorted, start), _kth_abs(a_sorted, end)
    mask = (low <= a_sorted.abs()) & (a_sorted.abs() <= high)
    if inverted:
        mask = ~mask
    mask = torch.gather(mask.float(), 0, redistribute)
    moved = torch.gather(a_sorted, 0, redistribute)
    result = ((1 - mask) * flat + mask * moved).reshape_as(a)
    return _lerp(a, result, alpha)


# --- structure ---

def _orthogonal_procrustes(a: Tensor, b: Tensor, cancel_reflection: bool):
    """The orthogonal map that takes a toward b, as `apply(x, t)` (x @ Q^t); sd-mecha's orthogonal_procrustes."""
    n, p = a.shape
    driver = "gesvd" if a.is_cuda else None
    if n < p:
        b_q, b_r = torch.linalg.qr(b.mH)
        u, _, vh = torch.linalg.svd(a.mH @ b_r.mH, driver=driver, full_matrices=False)
        v = b_q @ vh.mH

        def apply_wide(x: Tensor, t: float) -> Tensor:
            if _is_zero(t):
                return x
            if math.isclose(t, 1.0):
                return x - x @ v @ v.mH + x @ u @ v.mH
            if math.isclose(t, -1.0):
                return x - x @ u @ u.mH + x @ v @ u.mH
            # fractional turns of a wide map are approximated by a straight blend toward the full turn
            return torch.lerp(x, apply_wide(x, 1.0), abs(t)) if t > 0 else torch.lerp(x, apply_wide(x, -1.0), abs(t))

        return apply_wide
    u, _, vh = torch.linalg.svd(a.mH @ b, driver=driver, full_matrices=False)
    if cancel_reflection:
        u[..., -1] /= torch.slogdet(u @ vh)[0]
    rotation = u @ vh

    def apply_full(x: Tensor, t: float) -> Tensor:
        if _is_zero(t):
            return x
        if math.isclose(t, 1.0):
            return x @ rotation
        if math.isclose(t, -1.0):
            return x @ rotation.mH
        if p > 1024:
            # the exact fractional power needs an eigendecomposition: blend toward the full turn instead
            return torch.lerp(x, x @ rotation, t)
        values, vectors = torch.linalg.eig(rotation)
        power = ((vectors * values ** t) @ torch.linalg.inv(vectors)).real
        return x @ power

    return apply_full


@_method("rotate", None)
def rotate(xs, weights, base, alpha, params, seed, key):
    a, b = xs
    alignment, centralization = params["alignment"], params["centralization"]
    if _is_zero(alignment) and _is_zero(alpha):
        return a
    if math.isclose(alignment, 1.0) and math.isclose(alpha, 1.0):
        return b
    if a.dim() <= 1 or torch.equal(a, b):
        return _lerp(a, b, alpha)
    if a.dim() == 4 and a.shape[-2:].numel() != 1:
        shape_2d = (a.shape[:2].numel(), a.shape[2:].numel())
    else:
        shape_2d = (a.shape[0], a.shape[1:].numel())
    a_2d, b_2d = a.reshape(shape_2d), b.reshape(shape_2d)
    a_mean, b_mean = a_2d.mean(0) * centralization, b_2d.mean(0) * centralization
    a_2d, b_2d = a_2d - a_mean, b_2d - b_mean
    apply = _orthogonal_procrustes(a_2d, b_2d, cancel_reflection=not math.isclose(alignment, round(alignment)))
    if not _is_zero(alpha):
        a_2d = torch.lerp(a_2d, apply(b_2d, -1.0), alpha)
    a_2d = apply(a_2d, alignment)
    a_2d = a_2d + torch.lerp(a_mean, b_mean, alignment)
    return a_2d.reshape_as(a)


# --- average ---

def _weighted_mean(points: list[Tensor], weights: list[float]) -> Tensor:
    total = sum(weights)
    if total <= 1e-12:
        weights, total = [1.0] * len(points), float(len(points))
    result = points[0] * (weights[0] / total)
    for point, weight in zip(points[1:], weights[1:]):
        result = result + point * (weight / total)
    return result


@_method("n_average", "first")
def n_average(xs, weights, base, alpha, params, seed, key):
    return _lerp(xs[0], _weighted_mean(xs, weights), alpha)


def _weiszfeld(points: list[Tensor], weights: list[float], eps: float, maxiter: int) -> Tensor:
    """Geometric median by Weiszfeld iterations (after krishnap25/geom_median, MIT)."""
    if sum(weights) <= 1e-12:
        weights = [1.0] * len(points)
    median = _weighted_mean(points, weights)
    objective = None
    for _ in range(max(0, int(maxiter))):
        distances = [torch.dist(p, median) for p in points]
        current = sum(float(d) * w for d, w in zip(distances, weights)) / len(points)
        if objective is not None and abs(objective - current) <= 1e-12 * max(current, 1e-30):
            break
        objective = current
        median = _weighted_mean(points, [w / max(float(d), eps) for d, w in zip(distances, weights)])
    return median


@_method("geometric_median", "first")
def geometric_median(xs, weights, base, alpha, params, seed, key):
    median = _weiszfeld(xs, weights, params["eps"], params["maxiter"])
    return xs[0] + alpha * (median - xs[0])


# --- difference ---

def _difference(xs, base, alpha, params, how) -> Tensor:
    if base is None:
        raise ValueError("This method needs a base model.")
    a, b = xs
    return a + how(a, b, base, alpha)


@_method("add_difference", "first")
def add_difference(xs, weights, base, alpha, params, seed, key):
    return _difference(xs, base, alpha, params, lambda a, b, c, s: s * (b - c))


@_method("train_difference", "first")
def train_difference(xs, weights, base, alpha, params, seed, key):
    def how(a, b, c, s):
        distance = (b - a).abs()
        mask = s * 1.8 * torch.nan_to_num(distance / (distance + (b - c).abs()), nan=0.0)
        return mask * (b - c)

    return _difference(xs, base, alpha, params, how)


@_method("add_opposite", "first")
def add_opposite(xs, weights, base, alpha, params, seed, key):
    def how(a, b, c, s):
        mask = s * 2 * torch.nan_to_num((a - b).abs() / ((a - b).abs() + (a + b - 2 * c).abs()), nan=0.0)
        return mask * (b - c)

    return _difference(xs, base, alpha, params, how)


@_method("clamped_add_opposite", "first")
def clamped_add_opposite(xs, weights, base, alpha, params, seed, key):
    def how(a, b, c, s):
        threshold = torch.maximum((a - c).abs(), (b - c).abs())
        mask = s * 2 * torch.clamp(torch.nan_to_num((c - a) * (b - c) / threshold ** 2, nan=0.0), 0)
        return mask * (b - c)

    return _difference(xs, base, alpha, params, how)


@_method("add_perpendicular", "first")
def add_perpendicular(xs, weights, base, alpha, params, seed, key):
    def how(a, b, c, s):
        a_diff, b_diff = a - c, b - c
        norm = torch.linalg.norm(a_diff)
        perpendicular = b_diff - a_diff * (a_diff / norm * (b_diff / norm)).sum()
        if not bool(torch.isfinite(perpendicular).all()):
            perpendicular = torch.zeros_like(a)
        return s * perpendicular

    return _difference(xs, base, alpha, params, how)


@_method("multiply_quotient", "first")
def multiply_quotient(xs, weights, base, alpha, params, seed, key):
    if base is None:
        raise ValueError("This method needs a base model.")
    a, b = xs
    c = base
    ac_log = torch.log(a.abs()) - torch.log(c.abs())
    bc_log = torch.log(b.abs()) - torch.log(c.abs())
    threshold = torch.maximum(ac_log.abs(), bc_log.abs())
    strength = alpha * torch.clamp(-torch.nan_to_num(ac_log * bc_log / threshold ** 2, nan=0.0), 0)
    quotient = torch.complex(b, torch.zeros_like(b)) / torch.complex(c, torch.zeros_like(c))
    result = (a * quotient ** strength).real
    return torch.where(torch.isfinite(result), result, a)


# --- consensus ---

def _deltas(xs: list[Tensor], weights: list[float], base: Tensor | None) -> tuple[Tensor, list[Tensor]]:
    anchor = base if base is not None else torch.zeros_like(xs[0])
    return anchor, [w * (x - anchor) for x, w in zip(xs, weights)]


def _keep_top(delta: Tensor, k: float) -> Tensor:
    """TIES trim: keep the `k` fraction of entries with the largest magnitude."""
    if k >= 1.0:
        return delta
    if k <= 0.0:
        return torch.zeros_like(delta)
    n = delta.numel()
    # the `keep`-th largest magnitude is the threshold (round, not truncate: (1 - 0.3) * 10 is 6.999…)
    keep = min(max(round(k * n), 1), n)
    threshold = delta.reshape(-1).abs().kthvalue(n - keep + 1)[0]
    return delta * (delta.abs() >= threshold)


def _cosine(a: Tensor, b: Tensor, eps: float) -> Tensor:
    return (a.reshape(-1) * b.reshape(-1)).sum() / (a.norm() * b.norm()).clamp(min=eps)


def _stock_t(deltas: list[Tensor], eps: float) -> float:
    """Model Stock interpolation ratio t = N cos / (1 + (N - 1) cos), cos the mean pairwise cosine of the deltas."""
    n = len(deltas)
    if n < 2:
        return 1.0
    cosines = [_cosine(deltas[i], deltas[j], eps) for i in range(n) for j in range(i + 1, n)]
    cos = float(torch.stack(cosines).mean().clamp(-1, 1))
    denominator = 1 + (n - 1) * cos
    if abs(denominator) < 1e-8:
        return 0.0
    return min(max(n * cos / denominator, 0.0), 1.0)


def _ties_combine(deltas: list[Tensor], k: float, vote_sgn: bool, apply_stock: bool, apply_median: bool) -> Tensor:
    """Trim each delta to its top-k, elect the sign per entry, mean the deltas that agree (disjoint mean)."""
    trimmed = torch.stack([_keep_top(d, k) for d in deltas])
    signs = torch.sign(trimmed)
    elected = torch.sign((trimmed if vote_sgn else signs).sum(dim=0))
    agree = ((signs == elected) & (signs != 0)).float()
    kept = trimmed * agree
    if apply_median:
        return _weiszfeld(list(kept), [1.0] * len(deltas), 1e-6, 100)
    merged = kept.sum(dim=0) / agree.sum(dim=0).clamp(min=1)
    if apply_stock:
        merged = merged * _stock_t(list(kept), 1e-6)
    return merged


@_method("task_arithmetic", "base")
def task_arithmetic(xs, weights, base, alpha, params, seed, key):
    anchor, deltas = _deltas(xs, weights, base)
    return anchor + alpha * sum(deltas)


@_method("ties", "base")
def ties(xs, weights, base, alpha, params, seed, key):
    anchor, deltas = _deltas(xs, weights, base)
    merged = _ties_combine(deltas, params["k"], params["vote_sgn"], params["apply_stock"], params["apply_median"])
    return anchor + alpha * merged


def _drop(delta: Tensor, probability: float, della_eps: float, generator: torch.Generator) -> Tensor:
    """Random drop of delta entries; DELLA lowers the drop chance of large magnitudes (rank-based window)."""
    keep = torch.full_like(delta, 1.0 - probability)
    if della_eps > 0 and delta.numel() > 1:
        flat = delta.reshape(-1).abs()
        order = flat.argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(1, flat.numel() + 1, device=delta.device)
        n = flat.numel()
        keep = (keep + ((rank.float() / n - (n + 1) / (n * 2)) * della_eps).reshape(delta.shape)).clamp(0, 1)
    return delta * torch.bernoulli(keep, generator=generator)


def _dropout_merge(xs, weights, base, alpha, params, seed, key, della_eps: float) -> Tensor:
    anchor, deltas = _deltas(xs, weights, base)
    probability = params["probability"]
    generator = _generator(seed, key, xs[0].device)
    deltas = [_drop(d, probability, della_eps, generator) for d in deltas]
    if params["rescale"]:
        deltas = [d / (1.0 - probability) for d in deltas]
    if params["ties"]:
        merged = _ties_combine(deltas, params["k"], False, False, False)
    else:
        merged = sum(deltas)
    return anchor + alpha * merged


@_method("dare", "base")
def dare(xs, weights, base, alpha, params, seed, key):
    return _dropout_merge(xs, weights, base, alpha, params, seed, key, 0.0)


@_method("della", "base")
def della(xs, weights, base, alpha, params, seed, key):
    return _dropout_merge(xs, weights, base, alpha, params, seed, key, params["della_eps"])


@_method("breadcrumbs", "base")
def breadcrumbs(xs, weights, base, alpha, params, seed, key):
    """Sparse masks per delta: drop the largest `gamma` fraction and everything below the top `density` fraction."""
    anchor, deltas = _deltas(xs, weights, base)
    density, gamma = params["density"], params["gamma"]
    masked = []
    for delta in deltas:
        n = delta.numel()
        magnitude = delta.abs()
        flat = magnitude.reshape(-1)
        keep = torch.ones_like(delta, dtype=torch.bool)
        below = n - round(density * n)
        if below >= 1:
            keep &= magnitude > flat.kthvalue(below)[0]
        above = round(gamma * n)
        if above >= n:
            keep &= False
        elif above >= 1:
            keep &= magnitude < flat.kthvalue(n - above + 1)[0]
        masked.append(delta * keep)
    return anchor + alpha * sum(masked)


@_method("model_stock", "base")
def model_stock(xs, weights, base, alpha, params, seed, key):
    anchor, deltas = _deltas(xs, weights, base)
    t = _stock_t(deltas, params["cos_eps"])
    return anchor + alpha * t * (sum(deltas) / len(deltas))


# --- registry ---

def _spec(method_id, group, label, inputs, needs_base, params, fn, zero_is_anchor=True, slow=False) -> MethodSpec:
    return MethodSpec(method_id, group, label, inputs, needs_base, params, zero_is_anchor, fn, slow)


_NONE = {}
_REGION = {"width": (0.5, 0.0, 1.0), "offset": (0.0, 0.0, 1.0)}

METHODS: dict[str, MethodSpec] = {s.id: s for s in [
    _spec("weighted_sum", "blend", "Weighted sum", (2, 2), False, _NONE, weighted_sum),
    _spec("slerp", "blend", "Spherical (SLERP)", (2, 2), False, _NONE, slerp),
    _spec("geometric_sum", "blend", "Geometric", (2, 2), False, _NONE, geometric_sum),
    _spec("add_cosine_a", "blend", "Cosine, keep A", (2, 2), False, _NONE, add_cosine_a),
    _spec("add_cosine_b", "blend", "Cosine, toward B", (2, 2), False, _NONE, add_cosine_b),
    _spec("crossover", "blend", "Frequency crossover", (2, 2), False, {"tilt": (0.0, -1.0, 1.0)}, crossover),
    _spec("tensor_sum", "blend", "Region copy", (2, 2), False, dict(_REGION), tensor_sum),
    _spec("top_k_tensor_sum", "blend", "Top-k copy", (2, 2), False, {"width": (1.0, 0.0, 1.0), "offset": (0.0, 0.0, 1.0)}, top_k_tensor_sum),
    _spec("rotate", "structure", "Rotate (align A to B)", (2, 2), False,
          {"alignment": (1.0, 0.0, 1.0), "centralization": (1.0, 0.0, 1.0)}, rotate, zero_is_anchor=False, slow=True),
    _spec("n_average", "average", "Average", (2, 8), False, _NONE, n_average),
    _spec("geometric_median", "average", "Geometric median", (3, 8), False,
          {"eps": (1e-6, 1e-12, 1e-2), "maxiter": (100, 1, 1000)}, geometric_median),
    _spec("add_difference", "difference", "Add difference", (2, 2), True, _NONE, add_difference),
    _spec("train_difference", "difference", "Train difference", (2, 2), True, _NONE, train_difference),
    _spec("add_opposite", "difference", "Add opposite", (2, 2), True, _NONE, add_opposite),
    _spec("clamped_add_opposite", "difference", "Add opposite (strict)", (2, 2), True, _NONE, clamped_add_opposite),
    _spec("add_perpendicular", "difference", "Add perpendicular", (2, 2), True, _NONE, add_perpendicular),
    _spec("multiply_quotient", "difference", "Multiply quotient", (2, 2), True, _NONE, multiply_quotient),
    _spec("task_arithmetic", "consensus", "Task arithmetic", (1, 8), True, _NONE, task_arithmetic),
    _spec("ties", "consensus", "TIES", (2, 8), True,
          {"k": (0.2, 0.0, 1.0), "vote_sgn": (False, None, None), "apply_stock": (False, None, None), "apply_median": (False, None, None)}, ties),
    _spec("dare", "consensus", "DARE", (1, 8), True,
          {"probability": (0.9, 0.0, 0.99), "rescale": (True, None, None), "ties": (True, None, None), "k": (1.0, 0.0, 1.0)}, dare),
    _spec("della", "consensus", "DELLA", (1, 8), True,
          {"probability": (0.9, 0.0, 0.99), "della_eps": (0.1, 0.0, 1.0), "rescale": (True, None, None), "ties": (True, None, None), "k": (1.0, 0.0, 1.0)}, della),
    _spec("breadcrumbs", "consensus", "Breadcrumbs", (1, 8), True, {"density": (0.9, 0.0, 1.0), "gamma": (0.01, 0.0, 0.5)}, breadcrumbs),
    _spec("model_stock", "consensus", "Model Stock", (2, 8), True, {"cos_eps": (1e-6, 1e-12, 1e-2)}, model_stock),
]}

# LoRA merges reuse the consensus functions on each module's full delta with no base (zeros): the inputs are the
# LoRAs' deltas weighted by their strengths. `concat` stacks the factors and is handled by the LoRA save code.
LORA_METHODS: dict[str, MethodSpec] = {
    "sum": replace(METHODS["task_arithmetic"], id="sum", label="Sum", inputs=(1, 8), needs_base=False),
    **{
        name: replace(METHODS[name], inputs=(1, 8), needs_base=False)
        for name in ("task_arithmetic", "ties", "dare", "della", "breadcrumbs")
    },
}


def validate_params(method_id: str, params: dict | None) -> dict:
    """The method's parameters with defaults filled; unknown names, wrong types and out-of-range values raise ValueError."""
    spec = METHODS.get(method_id) or LORA_METHODS.get(method_id)
    if spec is None:
        raise ValueError(f"Unknown merge method '{method_id}'.")
    given = dict(params or {})
    unknown = sorted(set(given) - set(spec.params))
    if unknown:
        known = ", ".join(spec.params) or "none"
        raise ValueError(f"Method '{method_id}' has no parameter {', '.join(repr(n) for n in unknown)} (it takes: {known}).")
    result = {}
    for name, (default, low, high) in spec.params.items():
        value = given.get(name, default)
        if isinstance(default, bool):
            if isinstance(value, bool) or value in (0, 1) and isinstance(value, (int, float)):
                result[name] = bool(value)
                continue
            raise ValueError(f"Parameter '{name}' of '{method_id}' must be true or false.")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or math.isnan(value):
            raise ValueError(f"Parameter '{name}' of '{method_id}' must be a number.")
        if (low is not None and value < low) or (high is not None and value > high):
            raise ValueError(f"Parameter '{name}' of '{method_id}' must be between {low} and {high}, not {value}.")
        result[name] = int(round(value)) if isinstance(default, int) else float(value)
    return result
