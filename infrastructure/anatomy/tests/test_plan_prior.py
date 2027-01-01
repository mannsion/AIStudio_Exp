"""The ANSUR II covariance prior: the shipped file, conditioning (closed form), Mahalanobis distance, whitening and percentile."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")

from anatomy.plan.prior import Prior, load_prior  # noqa: E402
from anatomy.plan.schema import PlanError  # noqa: E402

PLANS = Path(__file__).resolve().parents[1] / "anatomy" / "plans" / "human"
PLAN = SimpleNamespace(folder=PLANS)


@pytest.fixture(scope="module", params=["F", "M"])
def prior(request):
    return load_prior(PLAN, request.param)


def test_the_shipped_file_is_symmetric_positive_definite(prior):
    assert prior.n > 500 and len(prior.columns) > 30
    assert prior.cov.shape == (len(prior.columns),) * 2
    assert np.allclose(prior.cov, prior.cov.T)
    assert np.linalg.eigvalsh(prior.cov).min() > 0


def test_means_are_plausible():
    assert load_prior(PLAN, "F").mean[load_prior(PLAN, "F").index("stature")] == pytest.approx(1630, abs=50)
    assert load_prior(PLAN, "M").mean[load_prior(PLAN, "M").index("stature")] == pytest.approx(1760, abs=50)
    w = load_prior(PLAN, "F")
    assert 55 < w.mean[w.index("weightkg")] < 80


def test_conditioning_on_stature_follows_the_regression():
    for sex in ("F", "M"):
        p = load_prior(PLAN, sex)
        s = p.mean[p.index("stature")]
        up = p.condition({"stature": s + 50}).mean[p.condition({"stature": s}).columns.index("crotchheight")]
        base = p.condition({"stature": s}).mean[p.condition({"stature": s}).columns.index("crotchheight")]
        assert up - base > 0.4 * 50  # taller body, longer legs: ANSUR's crotch height slope on stature is about 0.6
        assert "stature" not in p.condition({"stature": s}).columns
        assert (up - base) / 50 == pytest.approx(0.6, abs=0.15)


def test_conditioning_ignores_unknown_columns_and_shrinks_the_variance(prior):
    same = prior.condition({"nonsense": 1.0})
    assert same.columns == prior.columns
    c = prior.condition({"stature": float(prior.mean[prior.index("stature")])})
    assert c.sd("crotchheight") < prior.sd("crotchheight")


def test_mahalanobis_whiten_and_percentile(prior):
    mean = dict(zip(prior.columns, prior.mean))
    assert prior.mahalanobis(mean) == (pytest.approx(0.0, abs=1e-9), len(prior.columns))
    vals = {c: mean[c] + 0.7 * prior.sd(c) for c in ("stature", "weightkg", "waistcircumference")}
    d2, dims = prior.mahalanobis(vals)
    assert dims == 3
    z = prior.whiten(vals, ["stature", "weightkg", "waistcircumference"])
    assert float(z @ z) == pytest.approx(d2)
    ps = [prior.percentile(d, 3) for d in (0.0, 1.0, 3.0, 8.0, 20.0)]
    assert ps[0] == 0.0 and ps == sorted(ps) and ps[-1] < 100.0 + 1e-9
    assert prior.percentile(2.0, 0) == 0.0


def test_condition_matches_the_closed_form_on_a_synthetic_prior():
    cov = np.array([[4.0, 2.0, 1.0], [2.0, 3.0, 0.5], [1.0, 0.5, 2.0]])
    p = Prior("F", ("a", "b", "c"), np.array([10.0, 20.0, 30.0]), cov, 100)
    c = p.condition({"a": 12.0})
    assert c.columns == ("b", "c")
    assert c.mean == pytest.approx([20.0 + 2.0 / 4.0 * 2.0, 30.0 + 1.0 / 4.0 * 2.0])
    assert c.cov == pytest.approx(np.array([[3.0 - 4.0 / 4.0, 0.5 - 2.0 / 4.0], [0.5 - 2.0 / 4.0, 2.0 - 1.0 / 4.0]]))
    both = p.condition({"a": 12.0, "c": 31.0})
    assert both.columns == ("b",)
    gain = np.array([2.0, 0.5]) @ np.linalg.inv(cov[np.ix_([0, 2], [0, 2])])
    assert both.mean[0] == pytest.approx(20.0 + gain @ np.array([2.0, 1.0]))


def test_a_missing_file_is_a_plan_error_naming_it(tmp_path):
    with pytest.raises(PlanError, match="ansur_cov.json"):
        load_prior(SimpleNamespace(folder=tmp_path), "F")
