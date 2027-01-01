"""The aesthetic canons (anatomy/plan/aesthetics.py): bands per sex and style, residuals, overrides, `equal` canons, the Farkas face
measures of a synthetic face, the score rows and the dials that select them."""

import math

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import aesthetics as A  # noqa: E402
from anatomy.plan import field as F  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PlanError, load_plan  # noqa: E402

PLAN = load_plan("human")


def canon(**kw):
    base = dict(id="x", label="X", scope="body", form="ratio", terms=("a", "b"), band=(0.6, 0.8), unit="", source="s", unverified=False)
    return A.Canon(**{**base, **kw})


@pytest.mark.parametrize("sex", ["F", "M"])
@pytest.mark.parametrize("style", [s for s in A.STYLES if s != "none"])
def test_every_style_loads_for_both_sexes_with_ordered_sourced_bands(sex, style):
    canons = A.load_canons(PLAN, sex, style)
    ids = {c.id for c in canons}
    assert {"whr", "shoulder_hip", "leg_ratio", "head_units", "navel_ratio", "thirds", "gonial_angle"} <= ids
    assert ("bust_drop" in ids) == (sex == "F")
    for c in canons:
        assert c.band[0] <= c.band[1] and c.source


def test_style_none_has_no_canons_and_an_unknown_style_is_refused():
    assert A.load_canons(PLAN, "F", "none") == []
    with pytest.raises(Exception):
        A.load_canons(PLAN, "F", "baroque")


def test_a_style_without_a_band_falls_back_to_natural():
    rec = {"id": "x", "scope": "body", "form": "ratio", "terms": ["a", "b"], "bands": {"M": {"natural": [1, 2]}}}

    class P:
        def bases(self, kind):
            return {"x": rec}

    assert [c.band for c in A.load_canons(P(), "M", "hourglass")] == [(1.0, 2.0)]


def test_the_hourglass_waist_is_narrower_than_the_natural_one():
    nat = {c.id: c for c in A.load_canons(PLAN, "F", "natural")}["whr"]
    hour = {c.id: c for c in A.load_canons(PLAN, "F", "hourglass")}["whr"]
    assert hour.band[1] <= nat.band[1] and hour.band[0] <= nat.band[0]


def test_residual_is_zero_inside_positive_outside_and_scaled_by_the_band():
    c = canon()
    assert A.residual(c, {"a": 7, "b": 10}) == 0.0
    assert A.residual(c, {"a": 6, "b": 10}) == 0.0 and A.residual(c, {"a": 8, "b": 10}) == 0.0
    assert A.residual(c, {"a": 9, "b": 10}) == pytest.approx(0.5)  # 0.1 past the edge, band width 0.2
    wide = canon(band=(0.2, 1.2))
    assert A.residual(wide, {"a": 13, "b": 10}) == pytest.approx(0.1)
    assert A.residual(c, {"a": 7}) is None


def test_a_zero_width_band_scales_by_five_percent_of_its_centre():
    c = canon(band=(1.0, 1.0))
    assert A.residual(c, {"a": 1.1, "b": 1.0}) == pytest.approx(0.1 / 0.05)


def test_overrides_replace_a_band_by_the_tolerance_around_the_target():
    c = {c.id: c for c in A.load_canons(PLAN, "F", "natural", {"whr": 0.70}, tolerance=0.02)}["whr"]
    assert c.band == pytest.approx((0.686, 0.714))
    assert c.source == "dial" and not c.unverified


def test_kinds_value_difference_and_equal():
    assert A.value(canon(form="difference", terms=("a", "b")), {"a": 105, "b": 90}) == 15
    assert A.value(canon(form="value", terms=("a",)), {"a": 120}) == 120
    eq = canon(form="equal", terms=("a", "b", "c"), band=(1.0, 1.1))
    assert A.value(eq, {"a": 60, "b": 60, "c": 60}) == 1.0 and A.residual(eq, {"a": 60, "b": 60, "c": 60}) == 0.0
    assert A.value(eq, {"a": 60, "b": 66, "c": 55}) == pytest.approx(1.2)
    assert A.residual(eq, {"a": 60, "b": 66, "c": 55}) == pytest.approx(1.0)


def synthetic_face():
    """A symmetric face: x to the left, y up, z forward; all in mm."""
    return {
        "trichion": (0, 190, 0), "glabella": (0, 130, 10), "nasion": (0, 125, 8), "subnasale": (0, 65, 20), "gnathion": (0, 0, 5),
        "menton": (0, 0, 5), "pronasale": (0, 80, 35), "labrale_superius": (0, 57, 22), "stomion": (0, 45, 20),
        "labrale_inferius": (0, 33, 21), "pogonion": (0, 5, 10),
        "endocanthion_l": (16, 118, 5), "endocanthion_r": (-16, 118, 5), "exocanthion_l": (48, 118, 0), "exocanthion_r": (-48, 118, 0),
        "alare_l": (17, 70, 12), "alare_r": (-17, 70, 12), "cheilion_l": (25, 45, 10), "cheilion_r": (-25, 45, 10),
        "zygion_l": (65, 105, -20), "zygion_r": (-65, 105, -20),
        "gonion_l": (60, 20, -60), "gonion_r": (-60, 20, -60), "condylion_l": (60, 90, -60), "condylion_r": (-60, 90, -60),
        "cervical": (0, -20, -30),
    }


def test_face_measures_of_a_symmetric_face():
    m = A.face_measures(synthetic_face())
    assert m["face.en_en"] == pytest.approx(32.0) and m["face.al_al"] == pytest.approx(34.0) and m["face.ch_ch"] == pytest.approx(50.0)
    assert m["face.zy_zy"] == pytest.approx(130.0)
    assert m["face.ex_en_l"] == pytest.approx(m["face.ex_en_r"]) == pytest.approx(math.hypot(32, 5))
    assert m["face.tr_g"] == pytest.approx(math.hypot(60, 10)) and m["face.tr_gn"] == pytest.approx(math.hypot(190, 5))
    assert m["face.n_gn"] == pytest.approx(math.sqrt(125**2 + 3**2))
    # at gonion: condylion straight up (0,70,0), menton at (-60,-20,65)
    u, w = (0, 70, 0), (-60, -20, 65)
    expected = math.degrees(math.acos(sum(a * b for a, b in zip(u, w)) / (math.hypot(*u) * math.sqrt(sum(x * x for x in w)))))
    assert m["face.gonial_angle_deg"] == pytest.approx(expected)
    assert isinstance(m["face.zy_zy"], float)


def test_the_new_face_measures():
    m = A.face_measures(synthetic_face())
    assert m["face.interpupillary"] == pytest.approx(64.0)  # eye centres at x = +-32
    assert m["face.eye_mouth"] == pytest.approx(math.hypot(118 - 45, 20 - 2.5))
    assert m["face.pog_sn_perp"] == pytest.approx(-10.0)
    # the E-line runs (y, z) (5, 10) -> (80, 35): the upper lip (57, 22) lies behind it, the lower (33, 21) too
    n = (-25 / math.hypot(75, 25), 75 / math.hypot(75, 25))
    assert m["face.e_upper"] == pytest.approx((57 - 5) * n[0] + (22 - 10) * n[1])
    assert m["face.e_lower"] == pytest.approx((33 - 5) * n[0] + (21 - 10) * n[1])
    assert m["face.e_upper"] < 0
    u, w = (0, 15, 15), (0, -8, 2)
    assert m["face.nasolabial_deg"] == pytest.approx(math.degrees(math.acos(sum(a * b for a, b in zip(u, w)) / (math.hypot(*u) * math.hypot(*w)))))
    assert m["face.goode"] == pytest.approx((35 - 12) / math.sqrt(45**2 + 27**2))
    # cervical (0,-20,-30): menton is (0,20,35) away, the neck line straight down
    assert m["face.cervicomental_deg"] == pytest.approx(180 - math.degrees(math.atan2(35, 20)))


def test_face_measures_leave_out_what_lacks_a_landmark():
    lm = synthetic_face()
    del lm["alare_l"], lm["condylion_l"], lm["condylion_r"]
    m = A.face_measures(lm)
    assert "face.al_al" not in m and "face.goode" not in m and "face.en_en" in m
    assert "face.gonial_angle_deg" not in m
    assert set(A.FACE_LANDMARKS) == set(synthetic_face())


def test_face_measures_are_tensors_and_differentiable_when_a_landmark_is_one():
    lm = {k: torch.tensor(v, dtype=torch.float64) for k, v in synthetic_face().items()}
    lm["pronasale"].requires_grad_(True)
    m = A.face_measures(lm)
    assert isinstance(m["face.goode"], torch.Tensor)
    m["face.goode"].backward()
    assert lm["pronasale"].grad is not None and float(lm["pronasale"].grad.abs().sum()) > 0


CENTER, RADII = (0.0, 110.0, 0.0), (75.0, 130.0, 100.0)


def head_skin():
    return F.Ellipsoid(torch.tensor(CENTER, dtype=torch.float64), torch.tensor(RADII, dtype=torch.float64))


def skeleton_points():
    return {"glabella": (0, 150, 60), "nasion": (0, 140, 60), "menton": (0, 30, 45), "gnathion": (0, 30, 45),
            "zygion_l": (55, 120, 0), "gonion_l": (50, 40, -30), "condylion_l": (50, 90, -35)}


def test_face_landmarks_on_a_synthetic_ellipsoid_head_land_on_its_surface():
    skin = head_skin()
    lm = A.face_landmarks(skin, skeleton_points())
    assert {"trichion", "glabella", "nasion", "subnasale", "pronasale", "labrale_superius", "labrale_inferius", "stomion", "gnathion",
            "menton", "pogonion", "endocanthion_l", "endocanthion_r", "exocanthion_l", "exocanthion_r", "alare_l", "alare_r", "cheilion_l",
            "cheilion_r", "zygion_l", "zygion_r", "gonion_l", "gonion_r", "cervical"} <= set(lm)
    for name, p in lm.items():
        if name.startswith("condylion"):
            continue  # a bone point, passed through
        assert p.shape == (3,)
        assert abs(float(skin.sdf(p[None])[0])) < 0.05, name
    assert lm["zygion_r"][0] == pytest.approx(-lm["zygion_l"][0]) and lm["gonion_r"][0] < 0 < lm["gonion_l"][0]
    assert lm["endocanthion_l"][0] > 0 > lm["endocanthion_r"][0] and lm["exocanthion_l"][0] > lm["endocanthion_l"][0]
    ys = [float(lm[n][1]) for n in ("trichion", "glabella", "subnasale", "labrale_superius", "stomion", "labrale_inferius", "menton")]
    assert ys == sorted(ys, reverse=True)
    assert float(lm["pronasale"][2]) >= float(lm["subnasale"][2]) - 1e-6
    assert set(A.face_measures(lm)) >= {"face.zy_zy", "face.tr_gn", "face.eye_mouth", "face.goode", "face.e_upper", "face.gonial_angle_deg"}


def test_face_landmarks_follow_the_skin_differentiably():
    r = torch.tensor(RADII, dtype=torch.float64, requires_grad=True)
    skin = F.Ellipsoid(torch.tensor(CENTER, dtype=torch.float64), r)
    lm = A.face_landmarks(skin, skeleton_points())
    lm["nasion"][2].backward()
    assert float(r.grad[2]) == pytest.approx(1.0, abs=0.05) or float(r.grad[2]) > 0.3  # the forward hit grows with the z radius


def test_face_landmarks_refuse_a_ray_that_starts_outside_the_skin():
    pts = skeleton_points()
    pts["nasion"] = (0, 140, 500)
    with pytest.raises(PlanError):
        A.face_landmarks(head_skin(), pts)
    with pytest.raises(PlanError):
        A.face_landmarks(head_skin(), {"glabella": (0, 150, 60)})


def test_score_rows():
    canons = A.load_canons(PLAN, "F", "natural")
    rows = {r["id"]: r for r in A.score(canons, {"waist": 70, "hip": 100, "shoulder_breadth": 420})}
    assert rows["whr"]["value"] == pytest.approx(0.7) and rows["whr"]["inside"] is True and rows["whr"]["residual"] == 0.0
    assert rows["whr"]["band"] == [0.70, 0.85] and rows["whr"]["src"] and rows["whr"]["scope"] == "body"
    assert rows["shoulder_hip"]["value"] is None and rows["shoulder_hip"]["missing"] == ["hip_breadth"]
    assert rows["shoulder_hip"]["inside"] is None
    assert {"id", "label", "scope", "value", "band", "inside", "residual", "unit", "src", "unverified"} <= set(rows["whr"])


def test_dials_select_the_canons_and_weights():
    canons, beauty, face = A.canons_from_dials(PLAN, resolve(PLAN, {"sex": "F"}))
    assert beauty == 1.0 and face == 1.0
    assert {c.id: c.band for c in canons}["whr"] == (0.70, 0.85)
    canons, beauty, face = A.canons_from_dials(PLAN, resolve(PLAN, {"sex": "F", "style": "hourglass", "whr": 0.7, "bust_drop_cm": 12, "beauty_weight": 3}))
    got = {c.id: c for c in canons}
    assert beauty == 3.0 and got["whr"].band == pytest.approx((0.693, 0.707))
    assert got["bust_drop"].band == pytest.approx((118.8, 121.2))
    assert A.canons_from_dials(PLAN, resolve(PLAN, {"sex": "F", "style": "none"}))[0] == []


def test_the_new_dials_belong_to_their_groups():
    dials = PLAN.kind("dials")
    assert {d["group"] for k, d in dials.items() if k in ("style", "whr", "face_weight")} == {"aesthetics"}
    assert dials["hair_style"]["group"] == "hair" and dials["hair_density"]["default"] > 0


STYLES = [s for s in A.STYLES if s != "none"]


def test_every_canon_has_a_source_a_kind_and_a_band_for_every_style_and_sex():
    recs = PLAN.bases("canons")
    assert {"thirds", "fifths", "mouth_nose", "phi_width_length", "eye_mouth_face_length", "interocular_face_width", "gonial_angle",
            "chin_subnasale", "e_line_upper", "e_line_lower", "nasolabial_angle", "goode_ratio", "cervicomental_angle", "whr",
            "waist_chest", "shoulder_hip", "head_units", "symphysis_half", "leg_ratio", "navel_ratio", "breast_pole_ratio",
            "nipple_angle", "lumbar_curvature"} <= set(recs)
    for rec in recs.values():
        assert rec["kind"] in ("norm", "ideal") and rec["form"] in ("ratio", "difference", "value", "equal") and rec["src"]
        assert rec["bands"], rec["id"]
        for sex, bands in rec["bands"].items():
            assert sex in ("F", "M")
            assert set(bands) == set(STYLES), (rec["id"], sex)
            for style, (lo, hi) in bands.items():
                assert lo <= hi and rec["srcs"][f"{sex}.{style}"], (rec["id"], sex, style)
    assert "M" not in recs["breast_pole_ratio"]["bands"] and "M" not in recs["bust_drop"]["bands"]
    assert recs["phi_width_length"]["weight"] < 1.0


def test_kinds_resolve_norm_at_natural_and_ideal_elsewhere():
    nat = {c.id: c for c in A.load_canons(PLAN, "F", "natural")}
    hour = {c.id: c for c in A.load_canons(PLAN, "F", "hourglass")}
    assert nat["whr"].kind == "norm" and hour["whr"].kind == "ideal" and nat["e_line_upper"].kind == "ideal"
    assert hour["phi_width_length"].weight == 0.2


def test_the_design_bands_of_the_canon_list():
    c = {c.id: c.band for c in A.load_canons(PLAN, "F", "hourglass")}
    assert c["gonial_angle"] == (115, 128) and c["chin_subnasale"] == (-4, 0) and c["goode_ratio"] == (0.55, 0.6)
    assert c["cervicomental_angle"] == (105, 120) and c["nasolabial_angle"] == (95, 105) and c["head_units"] == (7.5, 8.0)
    m = {c.id: c.band for c in A.load_canons(PLAN, "M", "v_taper")}
    assert m["nasolabial_angle"] == (90, 95)
    assert c["leg_ratio"][0] <= 0.5 and c["leg_ratio"][1] >= 0.55 or c["leg_ratio"] == (0.49, 0.55)


def test_beauty_residuals_are_zero_inside_a_band_and_match_the_float_residual_outside():
    cs = [canon(), canon(id="y", form="value", terms=("c",), band=(10.0, 20.0), weight=0.5)]
    inside = A.beauty_residuals(cs, {"a": 7, "b": 10, "c": 15})
    assert inside.tolist() == [0.0, 0.0]
    out = A.beauty_residuals(cs, {"a": 9, "b": 10, "c": 25})
    assert out[0].item() == pytest.approx(A.residual(cs[0], {"a": 9, "b": 10}))
    assert out[1].item() == pytest.approx(0.5 * 0.5)  # 5 past the edge over a width of 10, weight 0.5
    below = A.beauty_residuals(cs, {"a": 5, "b": 10, "c": 5})
    assert below[0].item() == pytest.approx(0.5) and below[1].item() == pytest.approx(0.25)


def test_beauty_residuals_are_differentiable_outside_and_flat_inside():
    c = canon()
    a = torch.tensor(9.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(10.0, dtype=torch.float64, requires_grad=True)
    A.beauty_residuals([c], {"a": a, "b": b}).sum().backward()
    assert a.grad.item() == pytest.approx(1 / 10 / 0.2) and b.grad.item() == pytest.approx(-9 / 100 / 0.2)
    a2 = torch.tensor(7.0, dtype=torch.float64, requires_grad=True)
    A.beauty_residuals([c], {"a": a2, "b": torch.tensor(10.0, dtype=torch.float64)}).sum().backward()
    assert a2.grad.item() == 0.0
    t = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (60.0, 66.0, 55.0)]
    eq = canon(form="equal", terms=("p", "q", "r"), band=(1.0, 1.1))
    A.beauty_residuals([eq], dict(zip("pqr", t))).sum().backward()
    assert t[1].grad.item() > 0 > t[2].grad.item()


def test_beauty_residuals_leave_out_canons_with_missing_terms_and_an_empty_set_is_empty():
    cs = [canon(), canon(id="z", terms=("p", "q"))]
    assert A.beauty_residuals(cs, {"a": 9, "b": 10}).shape == (1,)
    assert [c.id for c in A.usable(cs, {"a": 9, "b": 10})] == ["x"]
    assert A.beauty_residuals([], {}).shape == (0,)


def test_a_face_fit_gradient_reaches_the_landmarks_through_the_canons():
    lm = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in synthetic_face().items()}
    canons = [c for c in A.load_canons(PLAN, "F", "classical") if c.scope == "face"]
    r = A.beauty_residuals(canons, A.face_measures(lm))
    assert r.shape[0] >= 10 and float(r.sum()) > 0
    r.sum().backward()
    assert any(float(v.grad.abs().sum()) > 0 for v in lm.values())
