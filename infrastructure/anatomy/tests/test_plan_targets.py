"""Shell targets (anatomy/plan/targets.py): the ANSUR II regressions at the mean body, pinned form dials, derived
measures, slice consistency, unset (auto) form dials in resolve, validation and plan_describe, and determinism."""

import pytest

torch = pytest.importorskip("torch")

from anatomy.ops.plan_describe import describe  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import load_plan  # noqa: E402
from anatomy.plan import targets as T  # noqa: E402
from anatomy.plan.validate import validate  # noqa: E402

PLAN = load_plan("human")
ANSUR = T.load_ansur(PLAN)
FORM = [k for k, (_, dial) in T.MEASURED.items() if dial] + ["underbust", "waist", "knee", "upper_arm", "forearm"]


def body(**dials):
    return resolve(PLAN, {"sex": "F", "stature": 1627.0, "mass": 65.4, **dials})


def young(sex, column):
    return ANSUR["sexes"][sex]["measures"][column]["young"]


def test_mean_woman_reproduces_the_ansur_young_means():
    t = T.targets(PLAN, body())
    for name, (column, _) in T.MEASURED.items():
        y = young("F", column)
        assert abs(t[name].value - y["mean"]) <= 0.1 * y["sd"], name
        assert t[name].unit == "mm" and not t[name].pinned and t[name].sd > 0


def test_a_1680_mm_56_kg_woman_gets_the_regression_values():
    t = T.targets(PLAN, body(stature=1680.0, mass=56.0))
    for name, (column, _) in T.MEASURED.items():
        want, sd = T.predict(ANSUR, "F", column, 1680.0, 56.0)
        if name in T.SLICES_FIT_NAMES:
            continue  # may be clamped to fit its breadth and depth
        assert t[name].value == pytest.approx(want, abs=1e-6), name
        assert t[name].sd == pytest.approx(sd)
    assert t["bust"].value < young("F", "chestcircumference")["mean"]  # lighter than the mean woman


def test_a_set_dial_pins_its_target_and_derived_ones_follow():
    base = T.targets(PLAN, body())
    t = T.targets(PLAN, body(waist_cm=70.0, navel_waist_cm=90.0, bust_cm=100.0))
    assert t["waist"].value == pytest.approx(700.0) and t["waist"].pinned and "dial waist_cm" in t["waist"].source
    assert t["navel_waist"].value == pytest.approx(900.0) and t["navel_waist"].pinned
    assert t["bust"].pinned and t["underbust"].value == pytest.approx(1000.0 * T.UNDERBUST["F"])
    assert not t["underbust"].pinned and "UNVERIFIED" in t["underbust"].source
    assert base["hip"].value == T.targets(PLAN, body(bust_cm=100.0))["hip"].value  # other measures stay


def test_derived_measures_state_their_prior_and_follow_their_parents():
    t = T.targets(PLAN, body())
    assert t["waist"].value == pytest.approx(t["navel_waist"].value * T.WAIST_RATIO)
    assert t["knee"].value == pytest.approx((t["lower_thigh"].value + t["calf"].value) / 2 * T.KNEE_RATIO)
    biceps = T.predict(ANSUR, "F", "bicepscircumferenceflexed", 1627.0, 65.4)[0]
    assert t["upper_arm"].value == pytest.approx(biceps * T.UPPER_ARM_RATIO)
    for name in ("underbust", "waist", "knee", "upper_arm", "forearm"):
        assert t[name].source.startswith("derived") and "UNVERIFIED" in t[name].source


def test_skeleton_landmarks_set_level_heights_and_report_both():
    t = T.targets(PLAN, body(), {"navel_height": 1000.0})
    assert t["navel_height"].value == 1000.0 and "skeleton" in t["navel_height"].source and "gives" in t["navel_height"].source
    assert "skeleton" not in t["axilla_height"].source


def test_girth_limits_and_slice_consistency():
    lo, hi = T.girth_limits(300.0, 200.0)
    assert lo == pytest.approx(3.141592653589793 * (60000 ** 0.5) * 0.98) and hi == 1000.0
    # an auto girth is clamped into the limits of a pinned breadth and depth
    t = T.targets(PLAN, body(hip_breadth_cm=45.0, buttock_depth_cm=30.0))
    lo, hi = T.girth_limits(450.0, 300.0)
    assert lo <= t["hip"].value <= hi
    # a pinned girth too big for the auto breadth and depth moves them, never the pinned girth
    t = T.targets(PLAN, body(hip_cm=150.0))
    assert t["hip"].value == pytest.approx(1500.0) and t["hip"].pinned
    lo, hi = T.girth_limits(t["hip_breadth"].value, t["buttock_depth"].value)
    assert lo - 1e-6 <= 1500.0 <= hi + 1e-6 and "pinned hip" in t["hip_breadth"].source
    # a pinned girth too small
    t = T.targets(PLAN, body(hip_cm=70.0))
    lo, hi = T.girth_limits(t["hip_breadth"].value, t["buttock_depth"].value)
    assert lo - 1e-6 <= 700.0 <= hi + 1e-6
    # everything pinned and impossible: the pinned values win
    t = T.targets(PLAN, body(hip_cm=150.0, hip_breadth_cm=25.0, buttock_depth_cm=16.0))
    assert t["hip"].value == pytest.approx(1500.0) and t["hip_breadth"].value == pytest.approx(250.0)


def test_unset_form_dials_are_absent_and_the_plan_validates():
    res = body()
    assert res.get("dial.bust_cm") is None and res.get("dial.waist_cm") is None
    assert body(bust_cm=95.0).f("dial.bust_cm") == 95.0
    with pytest.raises(Exception):
        body(bust_cm=10.0)  # outside the dial's range
    report = validate(PLAN, generate=False)
    assert [e for e in report["errors"] if "form" in e or "_cm" in e] == []


def test_plan_describe_lists_the_form_dials_as_auto():
    d = describe(PLAN, "F")
    rows = {r["id"]: r for r in d["dials"]}
    for name in FORM:
        dial = T.MEASURED[name][1] if name in T.MEASURED else {"underbust": "underbust_cm", "waist": "waist_cm", "knee": "knee_cm",
                                                                "upper_arm": "upper_arm_cm", "forearm": "forearm_cm"}[name]
        if dial is None:
            continue
        assert rows[dial]["auto"] is True and rows[dial]["default"] is None and rows[dial]["group"] == "form"
    assert any(g["id"] == "form" for g in d["groups"])
    assert rows["stature"]["auto"] is False


def test_targets_are_deterministic():
    a, b = T.targets(PLAN, body(bust_cm=96.0)), T.targets(PLAN, body(bust_cm=96.0))
    assert a == b
    m = T.targets(PLAN, resolve(PLAN, {"sex": "M", "stature": 1780.0, "mass": 78.0}))
    assert m["underbust"].value == pytest.approx(m["bust"].value * T.UNDERBUST["M"])
