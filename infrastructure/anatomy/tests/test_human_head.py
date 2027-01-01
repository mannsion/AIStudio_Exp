"""The head zone (anatomy/human/head.py, head_features.py): the identity sampler, the T-Table rows, the feature solids and the emergent
measures against the tables. The zone itself runs on the GPU (it grows a body first) and is skipped without CUDA."""
import math

import numpy as np
import pytest
import torch

from anatomy.human import head as H, head_features as HF

T = HF.tables()


def pts(*rows):
    return torch.tensor(rows, dtype=torch.float32)


# ------------------------------------------------------------------------------------------------------------------ identity

def test_identity_is_a_pure_function_of_the_seed():
    a, b = HF.identity("F", 25, 7), HF.identity("F", 25, 7)
    assert a.dials == b.dials and a.sides == b.sides and a.depth_z == b.depth_z
    c = HF.identity("F", 25, 8)
    assert c.dials != a.dials


def test_two_seeds_are_two_people():
    a, b = HF.identity("M", 30, 1), HF.identity("M", 30, 2)
    differing = sum(abs(a.dials[k] - b.dials[k]) > 1e-6 for k in HF.DIALS)
    assert differing == len(HF.DIALS)


@pytest.mark.parametrize("sex", ["F", "M"])
def test_dials_follow_the_tables_over_many_seeds(sex):
    people = [HF.identity(sex, 25, s) for s in range(400)]
    priors = HF.dial_priors(sex, 25)
    for name in ("nose_width", "mouth_width", "fissure_width", "intercanthal", "ear_length", "upper_vermilion", "face_height"):
        values = np.array([p.dials[name] for p in people])
        m, sd = priors[name]
        assert abs(values.mean() - m) < 0.25 * sd, name
        assert 0.7 * sd < values.std() < 1.15 * sd, name


def test_nobody_is_an_outlier_in_every_dial_at_once():
    for s in range(200):
        p = HF.identity("F", 25, s)
        assert np.linalg.norm(p.z) <= HF.RADIUS_CAP * math.sqrt(len(HF.DIALS)) * 0.5 + 1.0 + 1e-6
        assert np.abs(p.z).max() <= 2.6 + 1e-9


def test_correlated_dials_correlate():
    z = np.array([[HF.identity("F", 25, s).dials[k] for k in ("upper_vermilion", "lower_vermilion", "ear_length", "ear_width")] for s in range(600)])
    r = np.corrcoef(z.T)
    assert r[0, 1] > 0.3 and r[2, 3] > 0.3 and abs(r[0, 2]) < 0.2


def test_asymmetry_is_small_and_present():
    sides = np.array([[HF.identity("F", 25, s).sides[k] for k in HF.ASYMMETRY] for s in range(300)])
    assert (np.abs(sides).mean(0) > 0).all()
    sd = sides.std(0) * 2.0
    for k, v in zip(HF.ASYMMETRY, sd):
        assert 0.6 * HF.ASYMMETRY[k] < v < 1.5 * HF.ASYMMETRY[k], k


def test_age_moves_the_dials_the_tables_say():
    young, old = HF.dial_priors("F", 25), HF.dial_priors("F", 65)
    assert old["ear_length"][0] - young["ear_length"][0] == pytest.approx(T["age"]["ear_length"] * 40, abs=1e-6)
    assert old["fissure_height"][0] < young["fissure_height"][0]
    assert old["upper_vermilion"][0] < young["upper_vermilion"][0]


# ------------------------------------------------------------------------------------------------------------------ T-Table

def test_t_table_rows_are_the_published_pooled_means():
    pooled = {"glabella": 5.5, "nasion": 6.0, "rhinion": 3.0, "subnasale": 13.5, "mid_philtrum": 11.5, "labrale_sup": 12.0, "labrale_inf": 13.5, "sulcus": 11.0,
              "pogonion": 11.0, "gnathion": 7.5, "menton": 7.0, "vertex": 5.0, "opisthocranion": 6.0, "supraorbital": 7.0, "infraorbital": 6.5, "gonion": 12.5,
              "supracanine": 10.5, "infracanine": 11.0, "supra_m2": 26.0, "infra_m2": 22.0, "mid_ramus": 19.5, "mid_body": 11.0, "metopion": 4.5}
    f, m = {r["id"]: r for r in HF.depth_table("F", 22)}, {r["id"]: r for r in HF.depth_table("M", 22)}
    rows = {r["id"]: r for r in T["t_table"]["landmarks"]}
    for k, v in pooled.items():
        assert rows[k]["mean"] == v
        factor = rows[k].get("upright", 1.0)
        assert f[k]["mean"] == pytest.approx(factor * (v - 0.5 * rows[k]["mf"]), abs=1e-6)
        assert m[k]["mean"] == pytest.approx(factor * (v + 0.5 * rows[k]["mf"]), abs=1e-6)


def test_men_are_thicker_at_the_lips_women_at_the_infraorbital():
    f, m = {r["id"]: r for r in HF.depth_table("F", 25)}, {r["id"]: r for r in HF.depth_table("M", 25)}
    assert m["mid_philtrum"]["mean"] > f["mid_philtrum"]["mean"] + 1.0
    assert f["infraorbital"]["mean"] > m["infraorbital"]["mean"]


def test_the_cheek_and_philtrum_age_as_the_ct_series():
    y, o = {r["id"]: r for r in HF.depth_table("F", 22)}, {r["id"]: r for r in HF.depth_table("F", 58)}
    assert o["mid_philtrum"]["mean"] < y["mid_philtrum"]["mean"] - 2.0
    assert o["infraorbital"]["mean"] > y["infraorbital"]["mean"] + 1.0
    assert o["gonion"]["mean"] > y["gonion"]["mean"] + 3.0


def test_paired_rows_come_in_pairs_and_share_most_of_their_variation():
    rows = HF.depth_table("F", 25, HF.identity("F", 25, 3))
    ids = [r["id"] for r in rows]
    assert "malar" in ids and "malar_R" in ids and "glabella_R" not in ids
    d = np.array([[HF.identity("F", 25, s).depth_z["gonion"], HF.identity("F", 25, s).depth_z["gonion_R"]] for s in range(300)])
    assert np.corrcoef(d.T)[0, 1] > 0.5


def test_a_learned_model_can_replace_the_thickness_class():
    # the interface a skull-to-skin model answers: `thickness(points)` for (N, 3) points
    assert callable(getattr(H.TissueDepth, "thickness")) and callable(getattr(H.TissueDepth, "cap"))


def test_tissue_depth_hits_its_rows_and_is_smooth_between():
    rows = [{"value": v} for v in (6.0, 12.0, 6.0)]
    points = np.array([[0.0, 0.0, 0.0], [30.0, 0.0, 0.0], [60.0, 0.0, 0.0]])
    normals = np.array([[0.0, 0.0, 1.0]] * 3)
    td = H.TissueDepth(rows, points, normals, lambda ray: ray[:, 2] - 0.0, ridge=0.02)   # a deep layer that is the plane z = 0 (m = 0)
    dev = H._device()
    at = lambda x: float(td.thickness(torch.tensor([[float(x), 0.0, 0.0]], device=dev))[0])
    assert at(0.0) == pytest.approx(6.0, abs=0.8) and at(30.0) == pytest.approx(12.0, abs=0.8) and at(60.0) == pytest.approx(6.0, abs=0.8)
    xs = np.linspace(0, 60, 61)
    v = np.array([at(x) for x in xs])
    assert np.abs(np.diff(v, 2)).max() < 0.8       # no ringing between the rows
    assert 6.0 < at(15.0) < 12.0 and 6.0 < at(45.0) < 12.0
    far = float(td.thickness(torch.tensor([[400.0, 0.0, 0.0]], device=dev))[0])
    assert far == pytest.approx(td.prior, abs=0.01)  # far from every row the prior cover
    # the cap: near a row its value and a millimetre and a half, far from every row none
    assert float(td.cap(torch.tensor([[0.0, 0.0, 0.0]], device=dev))[0]) < 14.0 and float(td.cap(torch.tensor([[900.0, 0.0, 0.0]], device=dev))[0]) > 50.0


def test_deep_layer_that_already_holds_the_depth_leaves_no_superficial_thickness():
    rows = [{"value": 9.0}]
    td = H.TissueDepth(rows, np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), lambda ray: ray[:, 2] - 9.0, floor=1.5, ridge=0.02)
    assert td.deep[0] == pytest.approx(9.0, abs=0.3) and td.target[0] == pytest.approx(1.5, abs=0.4)


# ------------------------------------------------------------------------------------------------------------------ the face's height

def test_face_warp_is_monotone_and_invertible():
    w = H.FaceWarp(1585.0, 1467.0, 0.9)
    y = np.linspace(1400, 1700, 400)
    out = w.fwd(y)
    assert (np.diff(out) > 0).all()
    assert np.allclose(w.inv(out), y, atol=1e-9)
    assert w.fwd(1600.0) == 1600.0 and w.fwd(1585.0) == 1585.0
    assert (1585.0 - w.fwd(1467.0)) == pytest.approx(0.9 * (1585.0 - 1467.0))
    assert w.fwd(1450.0) - w.fwd(1467.0) == pytest.approx(1450.0 - 1467.0)   # under the menton: shifted, not scaled


# ------------------------------------------------------------------------------------------------------------------ primitives

def test_smooth_min_max():
    a, b = torch.tensor([1.0, -2.0, 0.5]), torch.tensor([3.0, -1.0, 0.4])
    assert torch.allclose(HF.smin(a, b, 0.0), torch.minimum(a, b))
    assert (HF.smin(a, b, 1.0) <= torch.minimum(a, b) + 1e-6).all()
    assert torch.allclose(HF.smin(a, b, 2.0), HF.smin(b, a, 2.0))
    assert (HF.smax(a, b, 1.0) >= torch.maximum(a, b) - 1e-6).all()
    assert float(HF.smoothstep(torch.tensor(0.5), 0.0, 1.0)) == 0.5


def test_ellipsoid_and_tube_signs():
    p = pts([0, 0, 0], [10, 0, 0], [0, 6, 0], [20, 0, 0])
    e = HF.ellipsoid(p, [0, 0, 0], [10, 6, 4])
    assert e[0] < 0 and abs(float(e[1])) < 1e-4 and abs(float(e[2])) < 1e-4 and e[3] > 0
    t = HF.tube(pts([0, 0, 0], [5, 0, 0], [5, 3, 0], [0, 0, 5]), [[0, 0, 0], [10, 0, 0]], [2.0, 2.0])
    assert t[0] < 0 and t[1] < 0 and t[2] == pytest.approx(1.0, abs=1e-5) and t[3] == pytest.approx(3.0, abs=1e-5)


def test_triangle_distance():
    tri = ([0, 0, 0], [10, 0, 0], [0, 10, 0])
    d = HF.triangle_distance(pts([2, 2, 3], [-3, 0, 0], [20, 0, 0], [2, 2, -4]), *tri)
    assert [round(float(x), 4) for x in d] == [3.0, 3.0, 10.0, 4.0]


# ------------------------------------------------------------------------------------------------------------------ features

def test_the_eye_is_a_globe_under_lids_with_a_fissure():
    centre = [30.0, 1575.0, 53.0]
    p = pts(centre, [30, 1575, 53 + 11.7], [30, 1575, 53 + 12.3], [30, 1575 + 8, 53 + 14], [30, 1575, 53 + 20])
    e = HF.eye_parts(p, centre, 1, width=29.6, height=10.0, tilt_deg=7.0)
    assert e.globe[0] < 0 and e.globe[2] < 0.3 and e.globe[4] > 0
    assert e.lids[1] < 0                                  # the lids' solid stands outside the sclera
    assert e.hole[1] < 0 and e.hole[3] > 0                # the fissure's lens is open at the middle, closed an upper-lid's height above
    # mirrored: the right eye is the left's image
    r = HF.eye_parts(pts([-30, 1575, 64.7]), [-30.0, 1575.0, 53.0], -1, width=29.6, height=10.0, tilt_deg=7.0)
    assert float(r.hole[0]) == pytest.approx(float(e.hole[1]), abs=1e-4)


def test_fissure_width_and_height_follow_the_dials():
    centre = [0.0, 0.0, 0.0]
    xs = torch.linspace(-20, 20, 801)
    line = torch.stack([xs, torch.zeros_like(xs), torch.full_like(xs, 14.0)], -1)
    e = HF.eye_parts(line, centre, 1, width=30.0, height=10.0, tilt_deg=0.0)
    open_ = (e.hole < 0).numpy()
    assert open_.any()
    width = float(xs[open_].max() - xs[open_].min())
    assert 26.0 < width < 31.0
    ys = torch.linspace(-12, 12, 481)
    col = torch.stack([torch.full_like(ys, -15.0 + 30 * 0.4), ys, torch.full_like(ys, 14.0)], -1)
    h = HF.eye_parts(col, centre, 1, width=30.0, height=10.0, tilt_deg=0.0).hole < 0
    height = float(ys[h].max() - ys[h].min())
    assert 7.5 < height < 12.0


def test_the_nose_has_a_tip_and_real_nostrils():
    n = HF.NoseSpec(radix=np.array([0.0, 1585.0, 73.0]), rhinion=np.array([0.0, 1560.0, 80.0]), sn=np.array([0.0, 1530.0, 81.0]), prn=np.array([0.0, 1540.0, 97.0]),
                    alare=np.array([15.0, 1533.0, 83.0]), ans=np.array([0.0, 1534.0, 72.0]), width=31.0, tip_radius=3.3, nostril=1.0, flare=1.0)
    p = pts([0, 1540, 95], [0, 1540, 105], [0, 1560, 75], [0, 1560, 84], [6.0, 1533.5, 86.0], [6.0, 1530, 80])
    solid, carve, parts = HF.nose_parts(p, n)
    assert solid[0] < 0 and solid[1] > 0                  # the tip is inside the solid, a few mm in front of it is air
    assert solid[2] < 0                                   # the dorsum
    assert "septum" in parts and "medial1" in parts and "lateral-1" in parts and "ala1" in parts
    grid = torch.cartesian_prod(torch.linspace(0, 12, 25), torch.linspace(1526, 1540, 29), torch.linspace(78, 96, 37))
    s, c, _ = HF.nose_parts(grid, n)
    assert (c < 0).any()                                  # the nostril channel exists
    inside = grid[(c < 0)]
    assert float(inside[:, 1].max() - inside[:, 1].min()) > 6.0     # and runs up into the vestibule, not a dimple


def test_the_closed_mouth_has_a_cleft_and_lips_stand_proud():
    xs = np.linspace(24.0, -24.0, 17)
    fis = np.stack([xs, np.full_like(xs, 1507.0), np.full_like(xs, 80.0)], 1)
    L = HF.LipSpec(fis, 1507.0, 6.6, 9.0, 11.0, 1.0, 1530.0, 1490.0, 82.0, 48.0, 1.0, np.array([[20, 1530, 76], [30, 1508, 70], [32, 1495, 66.0]]))
    p = pts([0, 1507, 80], [0, 1507, 70], [0, 1507, 84], [0, 1514, 80], [0, 1500, 80], [0, 1507, 90])
    disp, slot, rolls = HF.lip_fields(p, L)
    assert slot[0] < 0 and slot[2] < 0                      # the closure line is a slot cut in the skin and open to the front
    assert slot[1] > 0 and slot[5] > 0                      # shut behind (the teeth) and nothing beyond the skin
    assert slot[3] > 0 and slot[4] > 0
    assert rolls[3] < 0 and rolls[4] < 0                    # the upper and lower vermilion above and below it
    assert disp.isfinite().all()


def test_the_ear_is_an_auricle_with_a_canal():
    spec = HF.EarSpec(meatus=np.array([68.0, 1560.0, -22.0]), outward=np.array([1.0, 0.0, 0.0]), up=np.array([0.0, 0.97, -0.24]), back=np.array([0.0, -0.24, -0.97]),
                      length=60.0, width=36.0, angle=26.0, lobule=1.0, helix=1.0)
    grid = torch.cartesian_prod(torch.linspace(60, 92, 33), torch.linspace(1520, 1600, 81), torch.linspace(-70, -5, 66))
    solid, canal = HF.ear_parts(grid, spec)
    inside = grid[solid < 0]
    assert len(inside) > 500
    span = inside.max(0).values - inside.min(0).values
    assert 45.0 < float(span[1]) < 75.0                     # the length
    assert float(inside[:, 0].max()) > 68.0 + 8.0           # it stands off the head
    assert (canal < 0).any()


def test_neck_solid_is_a_cylinder_capped_under_the_jaw():
    p = pts([0, 1450, -30], [60, 1450, -30], [0, 1520, -30])
    d = HF.neck_solid(p, [0, 1500, -20], [0, 1428, -45], 45.0, 50.0, 50.0, 55.0, 1496.0)
    assert d[0] < 0 and d[1] > 0 and d[2] > 0


# ------------------------------------------------------------------------------------------------------------------ measures

def test_measure_reads_breadths_off_a_mesh():
    rng = np.random.default_rng(0)
    face = rng.uniform(-1, 1, (4000, 3)) * np.array([66.0, 14.0, 10.0]) + np.array([0, 1553, 10.0])
    vault = rng.uniform(-1, 1, (4000, 3)) * np.array([73.0, 20.0, 60.0]) + np.array([0, 1597, -50.0])
    spine = np.stack([np.zeros(300), np.full(300, 1597.0), np.linspace(-110, 72, 300)], 1)
    V = np.concatenate([face, vault, spine])
    out = HF.measure(V, {"zygion": np.array([62.0, 1553.0, 10.0]), "euryon": np.array([69.0, 1597.0, -20.0]), "glabella": np.array([0.0, 1597.0, 72.0]), "opisthocranion": np.array([0.0, 1597.0, -110.0])})
    assert out["face_width"] == pytest.approx(2 * 66.0, abs=2.0)
    assert out["head_width"] == pytest.approx(2 * 73.0, abs=2.5)
    assert out["head_length"] == pytest.approx(182.0, abs=1.0)


# ------------------------------------------------------------------------------------------------------------------ the zone

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the head zone grows a body and runs on CUDA")


def _within(value, row, sex, n_sd=2.5):
    m, sd = row[sex] if sex in row else row["both"]
    return abs(value - m) <= n_sd * sd


@pytest.fixture(scope="module")
def female_zone():
    from anatomy.plan import body
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    plan = load_plan("human")
    res = resolve(plan, {"sex": "F", "stature": 1680, "mass": 60, "bodyfat": 28, "age": 25}, 0)
    build = body.grow(plan, res, plan.get("poses", "A")["joints"], "muscles")
    return H.zone(build, {"sex": "female", "age": 25}, 1, h=1.2), build


@needs_gpu
def test_zone_is_a_closed_head_that_leaves_through_the_neck(female_zone):
    z, _ = female_zone
    V, F = z.vertices, z.faces
    assert np.isfinite(V).all() and len(F) > 50_000
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, inv, counts = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    boundary = e[counts[inv] == 1]
    b = V[np.unique(boundary.ravel())]
    on_face = (b[:, 1] < z.lo[1] + 4.0) | (np.abs(b[:, 0]) > z.hi[0] - 1.5) | (b[:, 2] < z.lo[2] + 1.5) | (b[:, 2] > z.hi[2] - 1.5)
    assert len(b) > 0 and on_face.all()                      # the only openings are the box's faces under the neck (floor, and the sides and back where the shoulders' slope leaves the box)
    assert (counts <= 2).all()
    assert V[:, 1].max() < z.hi[1] and V[:, 1].min() >= z.lo[1] - 2.5


@needs_gpu
def test_zone_measures_are_in_the_tables(female_zone):
    z, _ = female_zone
    n, norms = z.numbers, T["norms"]
    assert _within(n["face_width"], norms["face_width"], "F")
    assert _within(n["head_width"], norms["head_width"], "F")
    assert _within(n["n_gn"], norms["menton_sellion"], "F", 3.0)
    assert _within(n["nose_width"], norms["nose_width"], "F", 3.0)
    assert _within(n["n_sn"], norms["nose_length"], "F", 3.0)
    assert _within(n["sn_sto"], norms["upper_lip_height"], "F", 3.0)
    assert 10.0 < n["tip_projection"] < 22.0
    assert n["t_mae_mm"] < 3.0 and n["t_within_3mm"] > 0.6          # the skin lies at the T-Table depths on the skull's landmarks


@needs_gpu
def test_zone_is_the_same_person_for_one_seed(female_zone):
    z, build = female_zone
    again = H.zone(build, {"sex": "female", "age": 25}, 1, h=1.2)
    assert np.allclose(again.vertices[:100], z.vertices[:100], atol=1e-3) and again.numbers["face_width"] == pytest.approx(z.numbers["face_width"], abs=1e-3)
    other = H.zone(build, {"sex": "female", "age": 25}, 2, h=1.2)
    assert abs(other.numbers["nose_width"] - z.numbers["nose_width"]) + abs(other.numbers["face_width"] - z.numbers["face_width"]) > 0.3
