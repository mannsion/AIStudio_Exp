"""The body-shape fit (`fitting.fit_shape`, `fitting.Gap`): the carrier posed with a known build and a few bones lengthened
stands as the mold; on its true joints the fit must recover the build and bring the fitted body onto it. grow_skeleton's `sex`
pins the gender, and the age never goes below the carrier's adult age."""

import json

import numpy as np
import pytest

from anatomy.grow import carrier, fitting
from anatomy.grow.cli import run
from anatomy.grow.fitting import skin_mesh
from anatomy.grow.landmarks import joints as place_joints
from anatomy.grow.landmarks import measure
from anatomy.grow.meshio import Part, write_glb

BUILD = {"gender": 0.2, "weight": 0.8, "muscle": 0.7}


def _mold(tmp_path_factory, build: dict) -> tuple:
    fit = carrier.default_fit(1.7, "t")
    fit["phenotype"] = {**fit["phenotype"], **build}
    bones = dict(fit["bones"])
    for side in ("L", "R"):
        for b, k in (("upperleg01", 1.08), ("upperleg02", 1.08), ("lowerarm01", 0.92), ("lowerarm02", 0.92)):
            bones[f"{b}.{side}"] = {**bones[f"{b}.{side}"], "length": k}
    fit["bones"] = bones
    fit = carrier.place(fit)
    V, F = skin_mesh(carrier.pose(fit).vertices)
    posed = carrier.pose(fit)
    src = tmp_path_factory.mktemp("mold")
    write_glb(src / "mold.glb", [Part("mold", V, F)])
    (src / "mold.json").write_text(json.dumps({"heightM": float(V[:, 1].max())}))
    return src, V, F, posed


@pytest.fixture(scope="module")
def mold(tmp_path_factory):
    return _mold(tmp_path_factory, BUILD)


@pytest.fixture(scope="module")
def known(mold):
    """The fit from a male start on the mold's true joints (the carrier's own heads), so only the build is unknown."""
    _, V, F, truth_posed = mold
    height = float(V[:, 1].max())
    m = measure(V, F)
    start = {**carrier.DEFAULT_PHENOTYPE, "gender": 0.0}
    _, c, truth = fitting.calibrate(m, start, height)
    bones = carrier.load().bones
    js = {j: truth_posed.heads[bones.index(b)] for j, b in fitting.joint_bones(start).items()}
    middle, report = fitting.solve(m, js, c, truth, start, height, (V, F), log=lambda *_: None)
    gap = fitting.Gap((V, F), None, height)
    before = gap.measure(carrier.pose(middle).vertices)
    got = fitting.fit_shape(m, js, report, start, height, gap, log=lambda *_: None)
    return before, got


def test_the_build_is_recovered(known):
    before, got = known
    for k, v in BUILD.items():
        assert got["phenotype"][k] == pytest.approx(v, abs=0.15), (k, got["phenotype"])
    assert got["gap"]["mean"] < 2.0, got["gap"]  # the chest keeps a few mm: the shoulder girdle (spine01) is not scaled
    assert got["gap"]["mean"] < 0.5 * before["mean"], (before, got["gap"])
    assert got["phenotype"]["age"] >= carrier.ADULT_AGE


def _metrics(out) -> dict[str, float]:
    return {m["id"]: m["value"] for m in json.loads((out / "skeleton.metrics.json").read_text())["metrics"]}


def test_sex_pins_the_gender(mold, tmp_path_factory):
    out = tmp_path_factory.mktemp("female")
    run("grow_skeleton", mold[0], out, {"sex": "female"}, quiet=True)
    phenotype = json.loads((out / "fit.json").read_text())["phenotype"]
    assert phenotype["gender"] == 1.0
    assert json.loads((out / "landmarks.json").read_text())["sex"] == "female"
    assert phenotype["age"] >= carrier.ADULT_AGE
    metrics = _metrics(out)
    assert metrics["gap_after_mean"] <= metrics["gap_before_mean"] + 0.05


def test_the_age_never_goes_below_the_adult_age(mold, monkeypatch):
    """A measure that would pull the age as low as it can go: the fit stops at the carrier's adult age and never poses below."""
    _, V, F, _ = mold
    height = float(V[:, 1].max())
    m = measure(V, F)
    phenotype = {**carrier.DEFAULT_PHENOTYPE, "gender": 0.0}
    _, c, truth = fitting.calibrate(m, phenotype, height)
    js = place_joints(m, c, truth)
    _, report = fitting.solve(m, js, c, truth, phenotype, height, (V, F), log=lambda *_: None)
    ages: list[float] = []
    real = carrier.pose

    def pose(fit):
        ages.append(float(fit["phenotype"]["age"]))
        p = real(fit)
        return carrier.Posed(vertices=p.vertices + fit["phenotype"]["age"], heads=p.heads, tails=p.tails, matrices=p.matrices)

    class Younger:  # the residual is the mean x, which the pose stub raises with the age
        def freeze(self, V):
            return {}

        def residuals(self, V, flags):
            return np.array([float(V[:, 0].mean())])

        def girth_offsets(self, V, bones):
            return {}

        def measure(self, V):
            return {"mean": 0.0, "p95": 0.0, "regions": {}, "samples": 0}

    monkeypatch.setattr(carrier, "pose", pose)
    got = fitting.fit_shape(m, js, report, phenotype, height, Younger(), free=("age",), log=lambda *_: None)
    assert got["phenotype"]["age"] == pytest.approx(carrier.ADULT_AGE, abs=1e-6)
    assert min(ages) >= carrier.ADULT_AGE


def test_depth_scales_only_front_to_back():
    """A bone's `depth` widens its skin toward the front and back and leaves the sides; a fit without it poses as before."""
    fit = carrier.default_fit(1.7, "t")
    plain = carrier.pose(fit).vertices
    deep = json.loads(json.dumps(fit))
    deep["bones"]["spine03"]["depth"] = 1.3
    again = carrier.pose(json.loads(json.dumps(fit))).vertices
    assert np.array_equal(plain, again)
    moved = carrier.pose(deep).vertices
    c = carrier.load()
    own = np.where((np.argmax(c.weights, axis=1) == c.bones.index("spine03")))[0]
    own = np.intersect1d(own, c.regions["torso"])
    assert np.ptp(moved[own, 2]) > 1.1 * np.ptp(plain[own, 2])  # blended with its neighbours, so less than the full 1.3
    assert np.ptp(moved[own, 0]) == pytest.approx(np.ptp(plain[own, 0]), rel=0.02)


def test_gap_is_zero_on_the_mold_itself():
    """The carrier measured against its own skin lies on it."""
    fit = carrier.default_fit(1.7, "t")
    P = carrier.pose(fit).vertices
    gap = fitting.Gap(skin_mesh(P), None, 1.7)
    got = gap.measure(P)
    assert got["mean"] < 0.5 and set(got["regions"]) == set(fitting.SHAPE_REGIONS)


def test_the_head_keeps_its_own_build():
    """`headPhenotype`: the head's skin moves as the head's build would, the skin below the neck's base as the body's would; the
    same build twice poses bit for bit like no head build at all."""
    fit = carrier.default_fit(1.7, "t")
    body = {**fit["phenotype"], "gender": 0.3, "weight": 0.8, "age": 0.9}
    head = {**carrier.DEFAULT_PHENOTYPE, "gender": 1.0}
    plain = carrier.pose({**fit, "phenotype": body})
    same = carrier.pose({**fit, "phenotype": body, "headPhenotype": dict(body)})
    assert np.array_equal(plain.vertices, same.vertices)
    mixed = carrier.pose({**fit, "phenotype": body, "headPhenotype": head})
    alone = carrier.pose({**fit, "phenotype": head})
    c = carrier.load()
    share = carrier.head_share()
    below = share == 0.0
    assert below.sum() > 0.5 * len(share)  # the head is dense: about a third of the vertices
    assert np.allclose(mixed.vertices[below], plain.vertices[below], atol=1e-12)
    ih = c.bones.index("head")
    rigid = np.where(c.weights[:, ~carrier.head_bones()].sum(axis=1) == 0)[0]  # carried by the head's bones alone
    assert len(rigid) > 1000
    assert np.allclose(mixed.vertices[rigid] - mixed.heads[ih], alone.vertices[rigid] - alone.heads[ih], atol=1e-9)
    assert not np.allclose(mixed.vertices[rigid] - mixed.heads[ih], plain.vertices[rigid] - plain.heads[ih], atol=1e-4)
    with pytest.raises(ValueError):
        carrier.pose({**fit, "phenotype": body, "headPhenotype": {**head, "age": 0.5}})


def test_each_foot_stands_flat_on_the_floor(mold):
    """`stand`: the heel and the forefoot both on the floor under the fitted ankle; on a mold that is the carrier itself the
    ball comes out where the carrier's is. A foot measured half as wide again (an orc's broad foot) or an ankle placed 12 mm
    lower still stands flat: the floor decides the foot's thickness, the width only where the foot's girth starts."""
    _, V, F, truth_posed = mold
    height = float(V[:, 1].max())
    m = measure(V, F)
    start = {**carrier.DEFAULT_PHENOTYPE, **BUILD}
    _, c, truth = fitting.calibrate(m, start, height)
    bones = carrier.load().bones
    js = {j: truth_posed.heads[bones.index(b)] for j, b in fitting.joint_bones(start).items()}
    _, report = fitting.solve(m, js, c, truth, start, height, (V, F), log=lambda *_: None)
    for s in ("L", "R"):
        sole = report["soles"][s]
        assert sole["stood"] and abs(sole["heel"]) < 1e-3 and abs(sole["forefoot"]) < 1e-3 and sole["sole"] > -1e-3, sole
        assert sole["ball"][1] == pytest.approx(float(js[f"ball_{s}"][1]), abs=0.004)
    wide = measure(V, F)
    for s in ("L", "R"):
        wide.sizes[f"foot_width_{s}"] *= 1.5
    _, broad = fitting.solve(wide, js, c, truth, start, height, (V, F), log=lambda *_: None)
    low = {k: (v - np.array([0.0, 0.012, 0.0]) if k.startswith("ankle") else v) for k, v in js.items()}
    _, lowered = fitting.solve(m, low, c, truth, start, height, (V, F), log=lambda *_: None)
    for got in (broad, lowered):
        for s in ("L", "R"):
            sole = got["soles"][s]
            assert sole["stood"] and abs(sole["heel"]) < 1e-3 and abs(sole["forefoot"]) < 1e-3, sole
    assert broad["soles"]["L"]["widthGirth"] > 1.4 * report["soles"]["L"]["widthGirth"]
    assert broad["soles"]["L"]["girth"] == pytest.approx(report["soles"]["L"]["girth"], rel=0.05)
    assert lowered["soles"]["L"]["girth"] < report["soles"]["L"]["girth"]
