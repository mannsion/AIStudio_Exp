"""The soft-tissue inverse fit (anatomy/plan/inverse/objective.py, fit.py) on synthetic bodies: a cylinder whose radius follows two
fat depots, a fake envelope, no plan build."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import field as F  # noqa: E402
from anatomy.plan.inverse import fit, objective as O  # noqa: E402

D = torch.float64
R0 = 100.0
Z = torch.tensor([0.0, 0.0, 1.0], dtype=D)
X = torch.tensor([1.0, 0.0, 0.0], dtype=D)
LOW, HIGH = 0.0, 300.0


class Cylinder(F.Node):
    """A cylinder along z whose radius is R0 plus depot a around z=0 and depot b around z=300."""

    def __init__(self, amps):
        self.amps = amps

    def radius(self, z):
        return R0 + self.amps["a"] * torch.exp(-(((z - LOW) / 60.0) ** 2)) + self.amps["b"] * torch.exp(-(((z - HIGH) / 60.0) ** 2))

    def sdf(self, p, band=F.FAR):
        return torch.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2 + 1e-18) - self.radius(p[:, 2])

    def bounds(self):
        return -torch.tensor([500.0] * 3), torch.tensor([500.0] * 3)


def level(name, z):
    return O.Level(name, "girth", name, torch.tensor([0.0, 0.0, z], dtype=D), Z, X, 400.0)


A0 = {"a": 10.0, "b": 6.0, "c": 4.0}


def fake(monkeypatch):
    monkeypatch.setattr(fit.fat, "depot_amplitudes", lambda plan, res: {k: torch.tensor(v, dtype=D) for k, v in A0.items()})
    monkeypatch.setattr(fit.fat, "depot_field", lambda plan, res, skel, amps: SimpleNamespace(amps=amps))
    monkeypatch.setattr(fit.body, "reskin", lambda build, grid, res, creases=False, thickness=None: SimpleNamespace(skin=Cylinder(grid.amps)))
    monkeypatch.setattr(fit.objective, "fat_mass", lambda env, grid: 0.1 * sum(grid.amps.values()))
    monkeypatch.setattr(fit.objective, "levels", lambda plan, res, skel, targets: {"lo": level("lo", LOW), "hi": level("hi", HIGH)})
    env = SimpleNamespace(refat=lambda field, progress=None: field, node=SimpleNamespace(amps={k: torch.tensor(v, dtype=D) for k, v in A0.items()}))
    amps0 = {k: torch.tensor(v, dtype=D) for k, v in A0.items()}
    build = SimpleNamespace(plan=None, skel=None, envelope=env, skin=Cylinder(amps0))
    return build


def test_fit_reaches_girth_targets_and_keeps_unobserved_depot(monkeypatch):
    build = fake(monkeypatch)
    start = Cylinder({k: torch.tensor(v, dtype=D) for k, v in A0.items()})
    g = {z: 2 * math.pi * float(start.radius(torch.tensor(z, dtype=D))) for z in (LOW, HIGH)}
    # the radius at each level also feels the other depot a hair; targets are 5 % over the start
    targets = {"lo": SimpleNamespace(value=g[LOW] * 1.05), "hi": SimpleNamespace(value=g[HIGH] * 1.05)}
    # the amplitudes that meet them (depot c unchanged), for the mass target
    a_new = A0["a"] + 0.05 * (R0 + A0["a"]) * 1.0
    b_new = A0["b"] + 0.05 * (R0 + A0["b"]) * 1.0
    res = SimpleNamespace(sex="F", f=lambda n: {"bodyfat": 25.0, "mass": 0.1 * (a_new + b_new + A0["c"]) / (0.8 * 0.25)}[n])
    logs = []
    grown, rep = fit.fit_soft(build, res, targets, iterations=4, prior_sd=1.0, log=logs.append)
    assert rep["converged"]
    assert len(rep["iterations"]) <= 4
    assert len(logs) == 1 + len(rep["iterations"])  # the start line, then one per accepted step
    for row in rep["rows"]:
        assert abs(row["errorPercent"]) < 1.0
        assert row["after"] > row["before"]
    assert rep["amplitudes"]["c"]["after"] == pytest.approx(A0["c"], rel=0.05)
    assert rep["amplitudes"]["a"]["after"] > A0["a"]
    assert set(rep["iterations"][0]["terms"]) == {"fit", "support", "bio", "vol"}
    assert rep["fatKg"]["after"] > rep["fatKg"]["before"]


def test_measure_cylinder_girth_and_axes():
    node = Cylinder({"a": torch.tensor(0.0, dtype=D), "b": torch.tensor(0.0, dtype=D)})
    lv = {"g": level("g", 1000.0)}
    lv["g"] = O.Level("g", "girth", "s", torch.tensor([0.0, 0.0, 1000.0], dtype=D), Z, X, 400.0)
    lv["w"] = O.Level("w", "breadth", "s", lv["g"].centre, Z, X, 400.0)
    lv["d"] = O.Level("d", "depth", "s", lv["g"].centre, Z, X, 400.0)
    m = O.measure(node, lv)
    assert float(m["g"]) == pytest.approx(2 * math.pi * R0, rel=0.005)
    assert float(m["w"]) == pytest.approx(2 * R0, rel=0.005)
    assert float(m["d"]) == pytest.approx(2 * R0, rel=0.005)


def test_kind_of():
    assert [O.kind_of(n) for n in ("hip", "hip_breadth", "chest_depth")] == ["girth", "breadth", "depth"]


def test_residual_scaling_and_rows():
    targets = {"hip": SimpleNamespace(value=1000.0), "hip_breadth": SimpleNamespace(value=400.0)}
    measured = {"hip": torch.tensor(1010.0, dtype=D), "hip_breadth": torch.tensor(408.0, dtype=D)}
    x = torch.tensor([0.35, -0.7], dtype=D)
    r, rows = O.residuals(measured, targets, x, 0.35, torch.tensor(10.3, dtype=D), 10.0, ["p", "q"])
    assert r.tolist() == pytest.approx([1.0, 1.0, 1.0, -2.0, 1.0])
    assert [(row["term"], row["name"]) for row in rows] == [("fit", "hip"), ("fit", "hip_breadth"), ("bio", "p"), ("bio", "q"), ("vol", "fat_kg")]
    assert rows[0]["target"] == 1000.0 and rows[0]["value"] == pytest.approx(1010.0)


def grid_of(radius, n=80, h=1.0):
    lo = torch.full((3,), -n * h / 2, dtype=D)
    ax = torch.arange(n, dtype=D) * h + lo[0]
    p = torch.stack(torch.meshgrid(ax, ax, ax, indexing="ij"), -1)
    return F.Grid(torch.linalg.norm(p, dim=-1) - radius, lo, h)


def test_fat_mass_of_a_known_shell():
    env = SimpleNamespace(fascia=grid_of(20.0))
    kg = float(O.fat_mass(env, grid_of(30.0)))
    expect = 4.0 / 3.0 * math.pi * (30.0 ** 3 - 20.0 ** 3) * 0.9e-6
    assert kg == pytest.approx(expect, rel=0.05)


def test_fat_mass_derivative_is_surface_area():
    env = SimpleNamespace(fascia=grid_of(20.0))
    r = torch.tensor(30.0, dtype=D, requires_grad=True)
    g = grid_of(30.0)
    g.carrier = F.Sphere(torch.zeros(3, dtype=D), r)
    with F.differentiable():
        kg = O.fat_mass(env, g)
    (d,) = torch.autograd.grad(kg, r)
    assert float(d) == pytest.approx(4.0 * math.pi * 30.0 ** 2 * 0.9e-6, rel=0.15)
