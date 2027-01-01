"""The two kinds of check the human engine makes (docs/peak-human.md section 8.2).

A `Gate` blocks: a failed gate stops the build after its stage and is returned as the structured error `{id, cause, region (the
location), fix (the suggested fix), example (a valid value)}`; nothing marks it passed but the measurement. A `Diagnostic` only
reports a number (and the band it is read against). The helpers measure with numpy and scipy only.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as _components

ADULT_AGE = 18.0


@dataclass
class Gate:
    id: str
    label: str
    value: Any
    bound: Any
    passed: bool
    region: str | None = None
    cause: str = ""
    fix: str = ""
    example: Any = None

    def to_json(self) -> dict[str, Any]:
        return _plain(asdict(self))


@dataclass
class Diagnostic:
    id: str
    label: str
    value: Any
    band: Any = None
    region: str | None = None

    def to_json(self) -> dict[str, Any]:
        return _plain(asdict(self))


class GateError(Exception):
    """A gate that refuses before any work; the graph records it as the stage's failed gate."""

    def __init__(self, gate: Gate):
        super().__init__(gate.cause or f"{gate.label} failed.")
        self.gate = gate


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def age_gate(age_years: float) -> Gate:
    """`age >= 18`; a number that is not an age fails it too."""
    try:
        age = float(age_years)
    except (TypeError, ValueError):
        age = float("nan")
    ok = math.isfinite(age) and age >= ADULT_AGE
    return Gate("age", "Age at least 18", age if math.isfinite(age) else None, f">= {ADULT_AGE:g}", ok, region="brief.age",
                cause="" if ok else f"The age {age_years!r} is not an adult age; the engine builds adults only.",
                fix="" if ok else "Set the age dial to 18 or more.", example=None if ok else 30)


def require_adult(age_years: float) -> Gate:
    """The age gate, raising `GateError` when it fails (the build refuses at its start)."""
    gate = age_gate(age_years)
    if not gate.passed:
        raise GateError(gate)
    return gate


def bounds_gate(id: str, label: str, value: float, *, lo: float | None = None, hi: float | None = None, region: str | None = None,
                fix: str = "", example: Any = None) -> Gate:
    """`lo <= value <= hi` (either side may be open); NaN fails."""
    v = float(value)
    ok = math.isfinite(v) and (lo is None or v >= lo) and (hi is None or v <= hi)
    cause = ""
    if not ok:
        cause = f"{label} is {v:g}, outside [{'-inf' if lo is None else f'{lo:g}'}, {'inf' if hi is None else f'{hi:g}'}]."
    return Gate(id, label, v if math.isfinite(v) else None, [lo, hi], ok, region=region, cause=cause, fix=fix, example=example)


def min_gate(id: str, label: str, value: float, lo: float, **kw: Any) -> Gate:
    return bounds_gate(id, label, value, lo=lo, **kw)


def max_gate(id: str, label: str, value: float, hi: float, **kw: Any) -> Gate:
    return bounds_gate(id, label, value, hi=hi, **kw)


def edge_counts(faces: np.ndarray) -> tuple[int, int]:
    """(boundary edges, non-manifold edges) of a triangle mesh: edges used once, and edges used more than twice."""
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    if not len(F):
        return 0, 0
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    return int((counts == 1).sum()), int((counts > 2).sum())


def components(faces: np.ndarray) -> int:
    """The number of connected pieces of a triangle mesh (vertices no face uses are not counted)."""
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    if not len(F):
        return 0
    used, inverse = np.unique(F, return_inverse=True)
    G = inverse.reshape(-1, 3)
    n = len(used)
    a = np.concatenate([G[:, 0], G[:, 1], G[:, 2]])
    b = np.concatenate([G[:, 1], G[:, 2], G[:, 0]])
    graph = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    return int(_components(graph, directed=False)[0])


def watertight_gate(id: str, label: str, faces: np.ndarray, *, region: str | None = None) -> Gate:
    """Zero boundary edges and zero non-manifold edges."""
    boundary, nonmanifold = edge_counts(faces)
    ok = boundary == 0 and nonmanifold == 0
    return Gate(id, label, {"boundaryEdges": boundary, "nonManifoldEdges": nonmanifold}, {"boundaryEdges": 0, "nonManifoldEdges": 0}, ok,
                region=region,
                cause="" if ok else f"{label}: {boundary} boundary edges and {nonmanifold} non-manifold edges.",
                fix="" if ok else "Close the holes and split edges shared by more than two faces before this stage's output is used.",
                example=None if ok else {"boundaryEdges": 0, "nonManifoldEdges": 0})


def components_gate(id: str, label: str, faces: np.ndarray, expected: int = 1, *, region: str | None = None) -> Gate:
    n = components(faces)
    ok = n == expected
    return Gate(id, label, n, expected, ok, region=region,
                cause="" if ok else f"{label}: {n} connected pieces, expected {expected}.",
                fix="" if ok else "Join the stray pieces to the body or remove them.", example=None if ok else expected)
