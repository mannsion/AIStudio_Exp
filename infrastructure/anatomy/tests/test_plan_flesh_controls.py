"""The flesh dials (anatomy/plan/sim/flesh.py): how soft and how damped each body region is, on a small synthetic body: a
pinned block with a front region labelled `breast`. Small meshes, no files."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

from anatomy.plan.sim import bake, flesh  # noqa: E402
from anatomy.plan.sim import tets as simtets  # noqa: E402

PLANS = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"
NAMES = ["torso", "breast"]


def defaults() -> dict:
    records = json.loads((PLANS / "dials" / "flesh.json").read_text())["records"]
    values = {r["id"]: r["default"] for r in records}
    values["tone"] = 0.03
    return values


def body():
    """A block pinned along its back; its upper front is the breast region. Returns mesh, vertices, region labels."""
    v, t = simtets.grid_tets([-0.1, 0.0, -0.05], [0.1, 0.3, 0.15], [4, 6, 5])
    mesh = simtets.plain(v, t, "fat", pinned=np.where(v[:, 2] < -0.05 + 1e-9, 0, -1))
    simtets.embed_render(mesh, v)
    labels = ((v[:, 2] > 0.05) & (v[:, 1] > 0.1)).astype(np.int64)
    return mesh, v, labels


def run(seconds=3.2, **dial):
    mesh, v, labels = body()
    dials = {**defaults(), **dial}
    state = bake.resolve_states(["bounce"])[0]
    result = bake.simulate(mesh, [state], fps=30.0, seconds=seconds, substeps=8, settle=0.3,
                           tissue=flesh.tissue(mesh, v, labels, NAMES, dials), stretch=flesh.stretch(dials),
                           tone=dials["tone"], regions=(NAMES, labels), jiggle=dials["jiggle"])
    return result, flesh.motion_end(state)


def peak(result) -> float:
    return result["states"][0]["regions"]["breast"]["peakMm"]


def test_softer_breast_moves_further_in_bounce():
    firm, _ = run(breast_softness=0.1)
    soft, _ = run(breast_softness=0.9)
    assert peak(soft) > peak(firm) > 0.0


def test_no_jiggle_keeps_soft_regions_with_the_bones():
    free, _ = run()
    still, _ = run(jiggle=0.0)
    assert peak(still) < 0.3 * peak(free)


def test_more_damping_settles_sooner():
    low, end = run(seconds=4.0, breast_damping=0.0)
    high, _ = run(seconds=4.0, breast_damping=1.0)
    d = {k: r["soft"]["disp"][0] for k, r in (("low", low), ("high", high))}
    code = low["soft"]["code"]
    settle = {k: flesh.region_report(d[k], code, 30.0, end, threshold=0.5)["breast"]["settleSeconds"] for k in d}
    assert settle["high"] < settle["low"]


def test_same_parameters_bake_identically():
    a, _ = run()
    b, _ = run()
    assert np.array_equal(a["frames"], b["frames"])


def test_softness_bin_is_one_finite_value_per_vertex():
    mesh, v, labels = body()
    faces = mesh.tets[:, :3]
    soft = flesh.vertex_softness(labels, NAMES, faces, defaults())
    assert soft.dtype == np.dtype("<f4") and soft.shape == (len(v),) and len(soft.tobytes()) == 4 * len(v)
    assert np.isfinite(soft).all() and soft.min() >= 0.0 and soft.max() <= 1.0
    assert soft[labels == 1].mean() > soft[labels == 0].mean()
    assert flesh.vertex_softness(labels, NAMES, faces, {**defaults(), "jiggle": 0.0}).max() == 0.0


def test_dials_become_tissue_values():
    mesh, v, labels = body()
    base = flesh.tissue(mesh, v, labels, NAMES, defaults())
    centroids = mesh.vertices[mesh.tets].mean(axis=1)
    front = flesh.tet_regions(centroids, v, labels) == 1
    heavy = flesh.tissue(mesh, v, labels, NAMES, {**defaults(), "breast_mass": 1.3})
    assert np.allclose(heavy["rho"][front], 1.3 * base["rho"][front]) and np.allclose(heavy["rho"][~front], base["rho"][~front])
    longer = flesh.tissue(mesh, v, labels, NAMES, {**defaults(), "settle": 2.0})
    assert np.allclose(longer["zeta"], base["zeta"] / 2.0)
    sagged = flesh.tissue(mesh, v, labels, NAMES, {**defaults(), "sag": 1.0})
    assert sagged["gravity"].max() > base["gravity"].max()
    assert flesh.fat_modulus(1.0) < flesh.fat_modulus(0.5) < flesh.fat_modulus(0.0)
    assert flesh.skin_modulus(1.0) < flesh.skin_modulus(0.0)
    assert flesh.stretch({**defaults(), "skin_elasticity": 1.0})["skin"] > flesh.stretch({**defaults(), "skin_elasticity": 0.0})["skin"]


def test_region_report_peak_and_settle():
    fps = 10.0
    disp = np.zeros((20, 1, 3))
    disp[:6, 0, 1] = [0, 5, -4, 3, -2, 1.5]
    code = np.array([sorted(flesh.SOFT).index("breast")])
    report = flesh.region_report(disp, code, fps, end=0.2)["breast"]
    assert report["peakMm"] == pytest.approx(5.0)
    assert report["settled"] and report["settleSeconds"] == pytest.approx(0.4)  # frames 2..5 are still 1 mm or more away
    assert flesh.region_report(disp, code, fps, end=None)["breast"]["settleSeconds"] is None


def test_every_flesh_dial_is_read_and_defaults_match_the_plan():
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    records = json.loads((PLANS / "dials" / "flesh.json").read_text())["records"]
    assert {r["id"] for r in records} == set(flesh.DIAL_IDS) - {"tone"}
    assert flesh.read_dials(resolve(load_plan("human"))) == pytest.approx(defaults() | {"tone": 0.03})
