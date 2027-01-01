"""The human's DNA as dials the build reads (docs/design.md §4, §7): a depot dial scales its depot's amplitude, a segment dial
lengthens its own bone, the same dials and seed grow the same body, `depot_dna` returns the dials that regrow a fitted body, and
the silhouette support is read from the skin's polar slice (analytic value, finite-difference gradient)."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import fat, field as F  # noqa: E402
from anatomy.plan.inverse import fit, measure as M, objective as O  # noqa: E402
from anatomy.plan.resolve import dial_specs, resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402

D = torch.float64
PLAN = load_plan("human")
BONES = ("femur", "tibia", "fibula", "humerus", "radius", "ulna")


def lengths(res):
    return {b: float(res[f"{b}.max_length"]) for b in BONES}


def test_segment_dial_lengthens_only_its_bone():
    base = lengths(resolve(PLAN, {"sex": "F"}))
    for dial, bones in (("thigh", {"femur"}), ("shank", {"tibia", "fibula"}), ("upper_arm", {"humerus"}), ("forearm", {"radius", "ulna"})):
        got = lengths(resolve(PLAN, {"sex": "F", dial: 1.1}))
        for b in BONES:
            if b in bones:
                assert got[b] > base[b] * 1.05, (dial, b)
            else:
                assert got[b] == pytest.approx(base[b], rel=1e-12), (dial, b)
    assert lengths(resolve(PLAN, {"sex": "F", "shank": 1.1}))["tibia"] == pytest.approx(base["tibia"] * 1.1)
    assert lengths(resolve(PLAN, {"sex": "F", "thigh": 1.1}))["femur"] == pytest.approx(base["femur"] * 1.1)


def test_segment_dials_compose_with_legs_and_arms():
    base = lengths(resolve(PLAN, {"sex": "M"}))
    got = lengths(resolve(PLAN, {"sex": "M", "legs": 1.05, "thigh": 1.04, "shank": 1.03, "arms": 1.02, "upper_arm": 1.1, "forearm": 0.95}))
    assert got["femur"] == pytest.approx(base["femur"] * 1.05 * 1.04)
    assert got["tibia"] == pytest.approx(base["tibia"] * 1.05 * 1.03)
    assert got["humerus"] == pytest.approx(base["humerus"] * 1.02 * 1.1)
    assert got["radius"] == pytest.approx(base["radius"] * 1.02 * 0.95)
    assert got["ulna"] == pytest.approx(base["ulna"] * 1.02 * 0.95)


def test_depot_dial_scales_its_depot_only():
    base = fat.depot_amplitudes(PLAN, resolve(PLAN, {"sex": "F"}))
    got = fat.depot_amplitudes(PLAN, resolve(PLAN, {"sex": "F", "depot_gluteal": 1.5}))
    assert set(got) == set(base)
    for k in base:
        assert float(got[k]) == pytest.approx(float(base[k]) * (1.5 if k == "gluteal" else 1.0))


def test_every_depot_has_its_dial():
    ids = {f"depot_{k}" for sex in "FM" for k in fat.depot_amplitudes(PLAN, resolve(PLAN, {"sex": sex}))}
    assert ids == set(fat.DEPOT_DIALS)
    specs = dial_specs(PLAN)
    for d in fat.DEPOT_DIALS:
        assert specs[d]["default"] == 1.0 and specs[d]["min"] < 1.0 < specs[d]["max"]
        assert specs[d]["min"] <= math.exp(-fit.BOUND) and specs[d]["max"] >= math.exp(fit.BOUND)


def test_same_dials_and_seed_grow_the_same_body():
    dials = {"sex": "F", "variation": 1.0, "thigh": 1.03, "forearm": 0.97, "depot_malar": 1.2, "depot_abdominal_sub": 0.8}
    a, b = resolve(PLAN, dials, seed=7), resolve(PLAN, dials, seed=7)
    assert lengths(a) == lengths(b)
    pa, pb = fat.depot_amplitudes(PLAN, a), fat.depot_amplitudes(PLAN, b)
    assert {k: float(v) for k, v in pa.items()} == {k: float(v) for k, v in pb.items()}
    assert lengths(resolve(PLAN, dials, seed=8)) != lengths(a)


def test_depot_dna_regrows_the_fitted_amplitudes():
    res = resolve(PLAN, {"sex": "F", "depot_gluteal": 1.1})
    a0 = fat.depot_amplitudes(PLAN, res)
    fitted = {k: float(v) * (1.3 if k == "gluteal" else 0.9 if k == "buccal" else 1.0) for k, v in a0.items()}
    build = SimpleNamespace(plan=PLAN, fat_thickness=SimpleNamespace(amplitudes=fitted))
    dna = fit.depot_dna(build, res)
    assert dna["depot_gluteal"] == pytest.approx(1.1 * 1.3, abs=1e-4) and dna["depot_buccal"] == pytest.approx(0.9, abs=1e-4)
    assert dna["depot_malar"] == 1.0
    again = fat.depot_amplitudes(PLAN, resolve(PLAN, {"sex": "F", **dna}))
    for k, v in fitted.items():
        assert float(again[k]) == pytest.approx(v, rel=1e-3)
    assert fit.depot_dna(SimpleNamespace(plan=PLAN), res)["depot_gluteal"] == 1.1  # an unfitted build keeps its dials


class Elliptic(F.Node):
    """An elliptic cylinder along Y centred at (cx, cz) with semi-axes a (x) and b (z)."""

    def __init__(self, a, b, cx=0.0, cz=0.0):
        self.a, self.b, self.cx, self.cz = a, b, cx, cz

    def sdf(self, p, band=F.FAR):
        return 50.0 * (torch.sqrt(((p[:, 0] - self.cx) / self.a) ** 2 + ((p[:, 2] - self.cz) / self.b) ** 2 + 1e-18) - 1.0)

    def bounds(self):
        return -torch.tensor([400.0] * 3), torch.tensor([400.0] * 3)


Y = torch.tensor([0.0, 1.0, 0.0], dtype=D)
FRONT = torch.tensor([0.0, 0.0, 1.0], dtype=D)
U = (0.8, 0.6)


def support_of(a, b, cx=30.0, cz=-20.0, height=900.0, direction=U):
    lv = O.Level("trunk", "support", "trunk", torch.tensor([0.0, height, 0.0], dtype=D), Y, FRONT, 300.0)
    return O.measure_support(Elliptic(a, b, cx, cz), lv, O.Support("trunk", height, direction, 0.0))


def analytic(a, b, cx, cz, u):
    return cx * u[0] + cz * u[1] + math.sqrt((a * u[0]) ** 2 + (b * u[1]) ** 2)


def test_support_matches_the_analytic_ellipse_edge():
    for u in (U, (1.0, 0.0), (0.0, -1.0), (-0.6, 0.8)):
        got = float(support_of(torch.tensor(140.0, dtype=D), torch.tensor(90.0, dtype=D), direction=u))
        assert got == pytest.approx(analytic(140.0, 90.0, 30.0, -20.0, u), abs=0.2)


def test_support_gradient_matches_finite_differences():
    a = torch.tensor(140.0, dtype=D, requires_grad=True)
    b = torch.tensor(90.0, dtype=D, requires_grad=True)
    support_of(a, b).backward()

    def at(av, bv):
        return float(support_of(torch.tensor(av, dtype=D), torch.tensor(bv, dtype=D)))

    assert float(a.grad) == pytest.approx((at(140.1, 90.0) - at(139.9, 90.0)) / 0.2, rel=0.02)
    assert float(b.grad) == pytest.approx((at(140.0, 90.1) - at(140.0, 89.9)) / 0.2, rel=0.02)
    h = math.hypot(140.0 * U[0], 90.0 * U[1])
    assert float(a.grad) == pytest.approx(140.0 * U[0] ** 2 / h, rel=0.05)


def test_support_misses_when_no_surface():
    lv = O.Level("trunk", "support", "trunk", torch.tensor([0.0, 900.0, 0.0], dtype=D), Y, FRONT, 50.0)
    node = Elliptic(torch.tensor(140.0, dtype=D), torch.tensor(90.0, dtype=D))
    assert O.measure_support(node, lv, O.Support("trunk", 900.0, U, 0.0)) is None  # centre inside, r_max short of the skin
    assert O.measure_support(node, None, O.Support("trunk", 900.0, U, 0.0)) is None


def test_support_residual_is_scaled_and_weighted():
    s = O.Support("trunk", 900.0, U, 100.0, weight=2.0, view="front")
    m = torch.tensor(104.0, dtype=D)
    r, rows = O.residuals({}, {}, torch.zeros(1, dtype=D), 1.0, torch.tensor(1.0, dtype=D), 1.0, ["d"], [(s, m), (s, None)])
    assert r.tolist() == pytest.approx([4.0, 0.0, 0.0])  # 2 * 4 mm / 2 mm; the bio row; the mass row
    assert [row["term"] for row in rows] == ["support", "bio", "vol"]
