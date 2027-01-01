"""The pelvis zone (anatomy/human/pelvis_zone.py): the tables it is sampled from, the adult gate, and, on a grown body, the emergent
dimensions against the table, the watertightness of the zone apart from its box faces, and the skin's freedom from self-intersection.
The grown-body tests need the GPU (the engine's fields are built on it) and skip without CUDA."""
import numpy as np
import pytest
import torch

from anatomy.human import pelvis_zone as P
from anatomy.human.gates import GateError

CUDA = torch.cuda.is_available()
BRIEFS = {
    "female": {"sex": "female", "age": 25.0, "stature_mm": 1680.0, "mass_kg": 60.0, "bodyfat": 28.0},
    "male": {"sex": "male", "age": 25.0, "stature_mm": 1770.0, "mass_kg": 75.0, "bodyfat": 18.0},
}


def test_every_draw_lies_in_its_table_row():
    t = P.tables()
    for sex in ("female", "male"):
        for seed in range(40):
            d = P.dimensions(sex, seed)
            assert set(d) == set(t[sex])
            for k, v in d.items():
                row = t[sex][k]
                lo = row.get("lo", row["mean"] - 2.5 * row["sd"])
                hi = row.get("hi", row["mean"] + 2.5 * row["sd"])
                assert lo <= v <= hi, (sex, k, v)


def test_draws_follow_the_seed_and_centre_on_the_mean():
    a, b = P.dimensions("female", 3), P.dimensions("female", 3)
    assert a == b and a != P.dimensions("female", 4)
    t = P.tables()
    for sex, names in (("female", ("labia_minora_length", "vagina_width_3", "anus_to_clitoris")), ("male", ("penis_flaccid_length", "scrotum_length"))):
        draws = [P.dimensions(sex, s) for s in range(300)]
        for k in names:
            row = t[sex][k]
            m = float(np.mean([d[k] for d in draws]))
            assert abs(m - row["mean"]) < 0.25 * row["sd"], (k, m)
            assert 0.4 * row["sd"] < float(np.std([d[k] for d in draws])) < 1.05 * row["sd"]


def test_vaginal_widths_move_together_and_the_stature_leans_the_penis():
    w = np.array([[d[f"vagina_width_{k}"] for k in (1, 3, 5)] for d in (P.dimensions("female", s) for s in range(300))])
    assert np.corrcoef(w[:, 0], w[:, 2])[0, 1] > 0.3
    short = np.mean([P.dimensions("male", s, stature_z=-1.5)["penis_flaccid_length"] for s in range(200)])
    tall = np.mean([P.dimensions("male", s, stature_z=1.5)["penis_flaccid_length"] for s in range(200)])
    assert tall > short


def test_calibration_values_are_named_and_flagged_in_the_table():
    t = P.tables()
    flagged = [k for sex in ("female", "male") for k, v in t[sex].items() if v.get("calibration")]
    assert "mons_fat" in flagged and "glans_length" in flagged
    assert all(len(v) == 3 and isinstance(v[1], str) for v in P.CALIBRATION.values())


@pytest.mark.parametrize("age", [17.9, 12, 0, float("nan"), None])
def test_it_refuses_anyone_under_eighteen(age):
    with pytest.raises(GateError):
        P.zone(None, {"sex": "female", "age": age}, 0)


def _stage_build(sex):
    from anatomy.human import stages as ST

    return ST._build_of({**BRIEFS[sex], "age": 25.0}, 0)


@pytest.fixture(scope="module", params=["female", "male"])
def grown(request):
    if not CUDA:
        pytest.skip("the engine's fields are built on the GPU")
    sex = request.param
    build = _stage_build(sex)
    return sex, P.zone(build, BRIEFS[sex], 0, h=1.0)


def test_the_zone_is_one_watertight_skin_apart_from_its_box_faces(grown):
    from anatomy.human.gates import components

    sex, z = grown
    assert components(z.faces) == 1
    assert z.numbers["measured_boundary_edges_off_box"] == 0
    assert z.numbers["measured_nonmanifold_edges"] == 0
    assert z.numbers["measured_boundary_edges"] > 0  # it leaves through the box faces, as a zone does


def test_the_skin_does_not_cross_itself(grown):
    o3d = pytest.importorskip("open3d")
    sex, z = grown
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(z.vertices), o3d.utility.Vector3iVector(z.faces.astype(np.int32)))
    assert not mesh.is_self_intersecting()


def test_the_pelvic_floor_hiatus_is_the_measured_one(grown):
    sex, z = grown
    t = P.tables()[sex]
    assert abs(z.numbers["hiatus_t_mm"] - z.targets["hiatus_t"]) < 5.0
    assert abs(z.numbers["hiatus_ap_mm"] - z.targets["hiatus_ap"]) < 8.0
    assert t["hiatus_t"]["lo"] - 5 < z.numbers["hiatus_t_mm"] < t["hiatus_t"]["hi"] + 5


def test_female_dimensions_come_out_inside_the_table(grown):
    sex, z = grown
    if sex != "female":
        pytest.skip("female")
    t = P.tables()["female"]
    n = z.numbers
    agd = n["measured_glans_to_anus_mm"]
    assert t["anus_to_clitoris"]["lo"] <= agd <= t["anus_to_clitoris"]["hi"]
    # the lumen's lateral widths and perimeters at the stations, against the design's own five and Luo's spread
    for k in (2, 3, 4):
        w = n[f"measured_vagina_width_{k}_mm"]
        want = z.targets[f"vagina_width_{k}"]
        assert abs(w - want) < 0.3 * want + 3.0, (k, w, want)
    assert z.targets["vagina_anterior_length"] - 20.0 < n["measured_vagina_wall_length_mm"] < z.targets["vagina_posterior_length"] + 20.0
    assert abs(n["labia_minora_length_L_mm"] - n["labia_minora_length_R_mm"]) > 0.0  # natural asymmetry


def test_male_dimensions_come_out_at_the_measured_values(grown):
    sex, z = grown
    if sex != "male":
        pytest.skip("male")
    n = z.numbers
    assert abs(n["measured_penis_length_mm"] - z.targets["penis_flaccid_length"]) < 0.1 * z.targets["penis_flaccid_length"]
    assert abs(n["measured_penis_girth_mm"] - z.targets["penis_flaccid_girth"]) < 0.12 * z.targets["penis_flaccid_girth"]
    assert abs(n["testis_L_volume_ml"] - z.targets["testis_volume_left"]) < 0.5
    assert n["measured_testis_stagger_mm"] > 4.0  # the left hangs lower than the right
    assert 40.0 < n["measured_scrotum_length_mm"] < 110.0
