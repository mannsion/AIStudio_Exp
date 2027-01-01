"""The design solve (plan/fit.py): the conditional mean without canons, pinned dials exact and the others following their
conditional, a canon band met when the prior allows it, the report, and determinism, on a synthetic six-column prior."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from anatomy.plan.aesthetics import Canon  # noqa: E402
from anatomy.plan.fit import design_solve  # noqa: E402
from anatomy.plan.prior import Prior  # noqa: E402

COLUMNS = ("stature", "weightkg", "waistcircumference", "buttockcircumference", "bideltoidbreadth", "hipbreadth")
MEAN = np.array([1650.0, 60.0, 740.0, 960.0, 440.0, 340.0])
SD = np.array([70.0, 9.0, 70.0, 60.0, 25.0, 20.0])
CORR = np.array([
    [1.0, 0.3, 0.1, 0.2, 0.5, 0.2],
    [0.3, 1.0, 0.8, 0.8, 0.4, 0.7],
    [0.1, 0.8, 1.0, 0.7, 0.3, 0.6],
    [0.2, 0.8, 0.7, 1.0, 0.3, 0.8],
    [0.5, 0.4, 0.3, 0.3, 1.0, 0.3],
    [0.2, 0.7, 0.6, 0.8, 0.3, 1.0],
])


def prior() -> Prior:
    return Prior("F", COLUMNS, MEAN, CORR * np.outer(SD, SD), 1000)


class Val:
    def __init__(self, v):
        self.v = v

    def detach(self):
        return self

    def __float__(self):
        return float(self.v)


class Res:
    sex = "F"

    def __init__(self, **dials):
        self.dials = dials

    def f(self, name):
        return {"stature": 1650.0, "mass": 60.0}[name]

    def get(self, name, default=None):
        key = name.removeprefix("dial.")
        return Val(self.dials[key]) if key in self.dials else default


def whr_canon() -> Canon:
    return Canon("whr", "Waist to hip", "body", "ratio", ("navel_waist", "hip"), (0.68, 0.72), "", "synthetic", False)


def solve(res=None, canons=(), **kw):
    return design_solve(None, res or Res(), prior=prior(), canons=list(canons), **kw)


def test_without_canons_the_solution_is_the_conditional_mean():
    out = solve()
    cond = prior().condition({"stature": 1650.0, "weightkg": 60.0})
    for name, column in (("navel_waist", "waistcircumference"), ("hip", "buttockcircumference"),
                         ("shoulder_breadth", "bideltoidbreadth"), ("hip_breadth", "hipbreadth")):
        assert out.targets[name].value == pytest.approx(cond.mean[cond.index(column)], abs=0.05)
        assert not out.targets[name].pinned
    assert out.targets["stature"].value == 1650.0 and out.targets["mass"].unit == "kg"


def test_a_pinned_value_is_exact_and_the_others_follow_its_conditional():
    out = solve(Res(navel_waist_cm=62.0))
    assert out.targets["navel_waist"].value == 620.0 and out.targets["navel_waist"].pinned
    assert out.report["pinned"] == ["navel_waist"] and "navel_waist" not in out.report["solved"]
    cond = prior().condition({"stature": 1650.0, "weightkg": 60.0, "waistcircumference": 620.0})
    assert out.targets["hip"].value == pytest.approx(cond.mean[cond.index("buttockcircumference")], abs=0.05)
    assert out.targets["hip"].value < MEAN[3]
    # Pinning derived waist_cm pulls unpinned parent navel_waist down to match waist_cm / 0.95
    pinned_derived = solve(Res(waist_cm=60.8))
    assert pinned_derived.targets["waist"].value == pytest.approx(608.0)
    assert pinned_derived.targets["navel_waist"].value < MEAN[2] - 60.0


def test_a_canon_band_is_met_when_the_prior_allows_it():
    out = solve(canons=[whr_canon()], beauty_weight=1000.0)
    whr = out.targets["navel_waist"].value / out.targets["hip"].value
    assert 0.678 <= whr <= 0.722
    row = next(r for r in out.report["canons"] if r["id"] == "whr")
    assert row is not None
    assert out.report["terms"]["beauty"]["weight"] == 1000.0
    assert "whr" in out.targets["navel_waist"].source or "whr" in out.targets["hip"].source


def test_the_report_is_complete():
    rep = solve(canons=[whr_canon()], beauty_weight=1.0).report
    assert 0.0 <= rep["prior"]["percentile"] <= 100.0
    assert rep["prior"]["dims"] >= 1 and rep["prior"]["d2"] >= 0.0
    assert set(rep["terms"]) == {"bio", "beauty", "consistency"}
    assert isinstance(rep["converged"], bool) and rep["iterations"] >= 1 and rep["seconds"] >= 0.0
    # the measured unknowns, and the derived waist as a soft ratio of the navel waist
    assert set(rep["solved"]) == {"navel_waist", "hip", "shoulder_breadth", "hip_breadth", "waist"}


def test_the_solve_is_deterministic():
    a = solve(canons=[whr_canon()], beauty_weight=5.0)
    b = solve(canons=[whr_canon()], beauty_weight=5.0)
    assert {k: v.value for k, v in a.targets.items()} == {k: v.value for k, v in b.targets.items()}
    assert a.report["iterations"] == b.report["iterations"]
