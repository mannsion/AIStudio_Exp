"""The face rig's solver and table (anatomy/plan/face_actuation.py) on fixtures: actuation keeps volume, one muscle in a cylinder
shortens along its fibres and keeps its volume, the action-unit table names all 52 ARKit shapes and only the plan's face
muscles, a blink closes a fixture lid onto the lower lid without passing through it. Small meshes, no files."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from anatomy.plan import face_actuation as fa  # noqa: E402
from anatomy.plan.sim import tets as simtets  # noqa: E402

CPU = torch.device("cpu")
NEW = ("levator_palpebrae_superioris", "depressor_septi_nasi", "medial_pterygoid", "lateral_pterygoid")


def test_actuation_shortens_along_the_fibre_at_constant_volume():
    rng = np.random.default_rng(3)
    f = rng.normal(size=(20, 3))
    a = rng.uniform(0, 1, 20)
    A = fa.actuation(f, a)
    Ainv = fa.actuation_inverse(f, a)
    unit = torch.as_tensor(f / np.linalg.norm(f, axis=1, keepdims=True))
    s = torch.as_tensor(1 - fa.SHRINK * a)
    assert torch.allclose(torch.linalg.det(A), torch.ones(20, dtype=fa.DT), atol=1e-12)
    assert torch.allclose((A @ unit[:, :, None])[..., 0], s[:, None] * unit, atol=1e-12)
    assert torch.allclose(A @ Ainv, torch.eye(3, dtype=fa.DT).expand(20, 3, 3), atol=1e-12)


def cylinder(r=5.0, length=30.0):
    v, t = simtets.grid_tets([-r, -r, 0.0], [r, r, length], [4, 4, 12])
    c = v[t].mean(1)
    t = t[np.hypot(c[:, 0], c[:, 1]) < r]
    used, t = np.unique(t, return_inverse=True)
    return v[used], t.reshape(-1, 4)


def test_one_muscle_in_a_cylinder_shortens_along_its_fibres_and_keeps_its_volume():
    v, t = cylinder()
    mu, lam = fa.materials(["muscle"] * len(t))
    pinned = np.zeros(len(v), bool)
    pinned[int(np.argmin(np.linalg.norm(v - [0.0, 0.0, 0.0], axis=1)))] = True
    solver = fa.Solver(v, t, mu=mu, lam=lam, pinned=pinned, device=CPU)
    fibers = np.tile([0.0, 0.0, 1.0], (len(t), 1))
    x, report = fa.solve_shape(solver, fibers, np.ones(len(t)), steps=3, iterations=60)
    x = x.numpy()
    s = 1 - fa.SHRINK
    length = np.ptp(x[:, 2]) / np.ptp(v[:, 2])
    width = np.ptp(x[:, 0]) / np.ptp(v[:, 0])
    volume = simtets.signed_volumes(x, solver.tets_np).sum() / simtets.signed_volumes(v, solver.tets_np).sum()
    assert length == pytest.approx(s, rel=0.02)
    assert width == pytest.approx(1 / math.sqrt(s), rel=0.03)
    assert volume == pytest.approx(1.0, abs=0.01)


def test_the_table_names_all_52_arkit_shapes_and_only_the_plans_face_muscles():
    from anatomy.plan.muscles import validate_records
    from anatomy.plan.schema import load_plan

    table = fa.load_table()
    assert len(fa.ARKIT) == 52 and len(set(fa.ARKIT)) == 52
    assert set(fa.ARKIT) <= set(table["arkit"])
    plan = load_plan("human")
    info = {i: (r["base"], r["side"]) for i, r in plan.kind("muscles").items() if r.get("group") == "face"}
    for base in NEW:
        assert f"{base}_L" in info and f"{base}_R" in info
    assert fa.table_issues(table, info) == []
    assert [i for i in validate_records(plan) if any(b in i for b in NEW)] == []
    names = fa.shape_names(table, ["arkit", "facs"])
    assert names[:52] == list(fa.ARKIT) and "AU45" in names
    assert fa.resolve(table, "mouthClose").minus == "jawOpen"
    assert fa.resolve(table, "jawOpen").jaw["opening"] > 20


def lid_fixture():
    """An arched upper lid (a muscle band along its arc, pinned at both canthi 20 mm apart, 6 mm high) over a lower lid (a
    block whose top stands 1 mm above the canthi), 4 mm deep."""
    chord, sagitta, thick, depth = 10.0, 6.0, 1.5, 4.0
    R = (chord ** 2 + sagitta ** 2) / (2 * sagitta)
    theta = math.asin(chord / R)
    yc = sagitta - R
    pu, tu = simtets.grid_tets([-theta, R, 0.0], [theta, R + thick, depth], [16, 2, 2])
    upper = np.stack([pu[:, 1] * np.sin(pu[:, 0]), yc + pu[:, 1] * np.cos(pu[:, 0]), pu[:, 2]], 1)
    lower, tl = simtets.grid_tets([-6.0, -3.0, 0.0], [6.0, 1.0, depth], [6, 2, 2])
    v = np.concatenate([upper, lower])
    t = np.concatenate([tu, tl + len(upper)])
    n_up = len(upper)
    pinned = np.zeros(len(v), bool)
    pinned[:n_up] = np.abs(np.abs(pu[:, 0]) - theta) < 1e-9
    pinned[n_up:] = lower[:, 1] < -3.0 + 1e-9
    inner = np.flatnonzero(np.abs(pu[:, 1] - R) < 1e-9)
    surface = simtets.boundary_faces(simtets.orient(v, tl + len(upper)))
    c = v[tu].mean(1)
    phi = np.arctan2(c[:, 0], c[:, 1] - yc)
    fibers = np.concatenate([np.stack([np.cos(phi), -np.sin(phi), np.zeros_like(phi)], 1), np.zeros((len(tl), 3))])
    muscle = np.concatenate([np.zeros(len(tu), np.int64), np.full(len(tl), -1)])
    return v, t, pinned, fa.Contact("eye_L:upper", inner, surface), fibers, muscle, yc


def test_a_blink_closes_a_fixture_lid_without_penetration():
    v, t, pinned, contact, fibers, muscle, yc = lid_fixture()
    labels = np.where(muscle >= 0, "muscle", "fat")
    mu, lam = fa.materials(labels)
    solver = fa.Solver(v, t, mu=mu, lam=lam, pinned=pinned, contacts=[contact], device=CPU)
    info = {"orbicularis_oculi_L": ("orbicularis_oculi", "L")}
    table = fa.load_table()
    shape = fa.resolve(table, "eyeBlinkLeft")
    assert "eye_L" in shape.closes
    params = fa.TetParams(v[solver.tets_np].mean(1), muscle, ["orbicularis_oculi_L"],
                          refs={"orbit_L": [0.0, yc, 2.0], "orbit_R": [30.0, yc, 2.0], "mouth": [0.0, -20.0, 2.0]})
    act = fa.activation_field(shape, info, params)
    assert act[muscle >= 0].min() > 0.5 and act[muscle < 0].max() == 0.0
    open_gap = fa.closure_gap(solver, solver.rest, contact, [1.0, 0.0, 0.0])
    x, report = fa.solve_shape(solver, fibers, act, steps=4, iterations=60)
    closed = fa.closure_gap(solver, x, contact, [1.0, 0.0, 0.0])
    assert open_gap > 3.0
    assert closed < 1.0
    assert solver.penetration(x) == 0.0
    assert solver.inverted(x) == 0
