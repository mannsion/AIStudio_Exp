"""The soft layer's statics (anatomy/plan/sim/statics.py) on synthetic meshes: a slab on a sliding or a clamped base, a cap on a
sphere. Small meshes, no files."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from anatomy.plan.sim import statics  # noqa: E402
from anatomy.plan.sim import tets as simtets  # noqa: E402

NONE = statics.Fascia(np.zeros(0, np.int64), lambda p: torch.zeros(len(p), dtype=torch.float64))
FAT_ONLY = {"skin": None}
H = 30.0  # mm, the slab's height


def slab():
    """A 40 × 30 × 40 mm slab (y up) on a base at y = 0: the base vertices and the base's centre vertex."""
    v, t = simtets.grid_tets([0.0, 0.0, 0.0], [40.0, H, 40.0], [4, 3, 4])
    base = np.flatnonzero(v[:, 1] < 1e-9)
    centre = int(np.argmin(np.linalg.norm(v - [20.0, 0.0, 20.0], axis=1)))
    return v, t, base, centre


def floor(base):
    """The base on a frictionless floor y = 0: it slides but never lifts or sinks."""
    return statics.Fascia(base, lambda p: p[:, 1])


def top(v: np.ndarray) -> float:
    """The mean height of the slab's top face (its vertices picked at rest)."""
    rest, _ = simtets.grid_tets([0.0, 0.0, 0.0], [40.0, H, 40.0], [4, 3, 4])
    return float(v[rest[:, 1] > H - 1e-6][:, 1].mean())


def test_a_slab_on_a_frictionless_floor_sags_by_its_weight():
    """A column under its own weight in uniaxial stress: the top sinks ρ·g·H² / (2E) (1.35 mm for 3 kPa fat, 30 mm tall)."""
    v, t, base, centre = slab()
    out, report = statics.settle(v, t, FAT_ONLY, floor(base), pinned=[centre])
    rho, young = statics.MATERIALS["fat"]["rho"] * 1e-9, statics.MATERIALS["fat"]["E"] * 1e-3
    expected = rho * 9810.0 * H ** 2 / (2 * young)
    assert report["converged"] and report["max_step_mm"] < statics.TOLERANCE_MM
    assert H - top(out) == pytest.approx(expected, rel=0.15)
    assert np.abs(out[base][:, 1]).max() < 1e-6  # the base stays on the floor
    assert np.allclose(out[centre], v[centre])
    longer, _ = statics.settle(v, t, FAT_ONLY, floor(base), pinned=[centre], iterations=2 * report["iterations"] + 5)
    assert np.abs(longer - out).max() < 0.01  # settled: more steps do not move it


def test_a_clamped_base_holds_the_slab_stiffer_than_a_sliding_one():
    v, t, base, centre = slab()
    clamped = top(statics.settle(v, t, FAT_ONLY, NONE, pinned=base)[0])
    sliding = top(statics.settle(v, t, FAT_ONLY, floor(base), pinned=[centre])[0])
    assert sliding < clamped < H


def test_skin_membrane_holds_the_slab_up():
    v, t, base, centre = slab()
    bare = top(statics.settle(v, t, FAT_ONLY, floor(base), pinned=[centre])[0])
    clad, report = statics.settle(v, t, None, floor(base), pinned=[centre])
    assert bare < top(clad) and report["energy"] > 0


def test_near_incompressible_fat_keeps_its_volume():
    v, t, base, centre = slab()
    out, report = statics.settle(v, t, FAT_ONLY, floor(base), pinned=[centre])
    assert H - top(out) > 0.5
    assert abs(report["volume_change_percent"]) < 1.0


def test_inner_vertices_slide_on_the_fascia():
    radius = 100.0
    v, t = simtets.grid_tets([-1.0, 0.0, -1.0], [1.0, 1.0, 1.0], [6, 2, 6])
    a, depth, b = v[:, 0], v[:, 1], v[:, 2]
    direction = np.stack([a * 0.5, np.ones_like(a), b * 0.5], axis=1)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    cap = direction * (radius + 15.0 * depth)[:, None]
    rim = (np.abs(a) > 1 - 1e-9) | (np.abs(b) > 1 - 1e-9)
    inner = np.flatnonzero(depth < 1e-9)
    fascia = statics.Fascia(inner, lambda p: torch.linalg.norm(p, dim=1) - radius)
    out, report = statics.settle(cap, t, FAT_ONLY, fascia, growth=1.1, pinned=np.flatnonzero(rim))
    free = inner[~rim[inner]]
    assert report["converged"]
    assert np.abs(np.linalg.norm(out[inner], axis=1) - radius).max() < 1e-3
    assert np.linalg.norm(out[free] - cap[free], axis=1).max() > 1e-3


def test_growth_swells_a_free_body_to_exactly_its_grown_volume():
    v, t, _, _ = slab()
    out, report = statics.settle(v, t, FAT_ONLY, NONE, gravity=(0.0, 0.0, 0.0), growth=1.2, pinned=[0])
    assert report["converged"]
    assert report["volume_change_percent"] == pytest.approx(20.0, abs=0.2)
    edge = np.linalg.norm(out[1] - out[0]) / np.linalg.norm(v[1] - v[0])
    assert edge == pytest.approx(1.2 ** (1 / 3), rel=1e-3)  # a uniform swelling, no shear


def test_bad_input_is_rejected():
    v, t, base, _ = slab()
    with pytest.raises(ValueError):
        statics.settle(v, t, {"bone": {}}, NONE)
    with pytest.raises(ValueError):
        statics.settle(v, t, FAT_ONLY, NONE, growth=-1.0)
