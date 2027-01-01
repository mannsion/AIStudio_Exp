"""The pelvic soft tissue of the human plan (anatomy/plan/volumes/pelvic.py, plans/human/volumes/pelvic.json,
muscles/pelvic.json, dials/genitalia.json): the vaginal stations and length at rest against Luo 2016, the canal open from the
introitus and its strain limit, the labial cleft and the minora kept clear, the erect/flaccid ratios (Veale) and the
shaft's girth, the testis volumes, the foreskin gap in every coverage state, the anal canal length, the nsfw-off envelope,
left/right symmetry and the pelvic floor recipes, on a temporary plan of the pelvis and this region's fragments."""

import json
import math
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F, muscles  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import iter_measures, load_plan, measure_issues  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402
from anatomy.plan.volumes import VolumeContext, build_volumes, discover  # noqa: E402
from anatomy.plan.volumes.pelvic import section_perimeter  # noqa: E402

HUMAN = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"
D = torch.float64
FLIP = torch.tensor([-1.0, 1.0, 1.0], dtype=D)
FEMUR = {"id": "femur", "class": "measures",
         "dims": {"head_diameter": {"F": [42.9, 3.1], "M": [48.9, 3.4], "src": "PMC5470124 (stand-in)", "scale": "B"}}}
# Luo 2016 MRI rest widths (mean, sd) by station; wall lengths; Veale ratios (spec/pelvis-genitalia.md §3.3, §5.1)
STATIONS = [(17, 5), (24, 4), (30, 7), (41, 9), (45, 12)]
ANTERIOR, POSTERIOR = (63, 9), (98, 18)
LENGTH_RATIO, GIRTH_RATIO = 13.12 / 9.16, 11.66 / 9.31
GENITAL = {"anus", "anal_wall", "mons", "pubic_fat", "vagina", "vaginal_wall", "cervix", "vestibule", "urethral_meatus",
           "hymenal_ring", "clitoral_glans", "clitoral_hood", "clitoral_body", "penis", "penile_root", "glans", "penile_meatus",
           "foreskin", "scrotum"}


def need_pelvis():
    if not (HUMAN / "bones" / "pelvis.json").is_file() or not (HUMAN / "joints" / "pelvis.json").is_file():
        pytest.skip("the pelvis region (bones/pelvis.json, joints/pelvis.json) is not in the human plan yet")


def pelvic_plan(folder: Path):
    need_pelvis()
    folder.mkdir(parents=True, exist_ok=True)
    species = json.loads((HUMAN / "plan.json").read_text())
    species["closure"] = {"stature": False}  # no spine or skull here to close the stature on
    (folder / "plan.json").write_text(json.dumps(species))
    for kind in ("bones", "joints", "dials", "volumes", "muscles"):
        (folder / kind).mkdir(exist_ok=True)
    shutil.copy(HUMAN / "bones" / "pelvis.json", folder / "bones" / "pelvis.json")
    shutil.copy(HUMAN / "joints" / "pelvis.json", folder / "joints" / "pelvis.json")
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    shutil.copy(HUMAN / "dials" / "genitalia.json", folder / "dials" / "genitalia.json")
    shutil.copy(HUMAN / "volumes" / "pelvic.json", folder / "volumes" / "pelvic.json")
    shutil.copy(HUMAN / "muscles" / "pelvic.json", folder / "muscles" / "pelvic.json")
    (folder / "bones" / "zz_standin.json").write_text(json.dumps({"records": [FEMUR]}))
    return load_plan(folder)


def build(folder, **dials):
    plan = pelvic_plan(folder)
    res = resolve(plan, dials)
    sk = build_skeleton(plan, res)
    return plan, res, sk, build_volumes(plan, res, sk, None, dtype=D)


def one(folder, rid, **dials):
    """Only the volumes of one record (cheaper than every record)."""
    plan = pelvic_plan(folder)
    res = resolve(plan, dials)
    sk = build_skeleton(plan, res)
    rec = plan.get("volumes", rid)
    return {v.id: v for v in discover()[rec["generator"]](VolumeContext(plan, res, sk, None, rec, D))}


def sdf(vol, p):
    return F.evaluate(vol.node, p.to(D))


def grid_near(vol, band, voxel):
    """Grid points within `band` of a volume's surface."""
    lo, hi = vol.node.bounds()
    pts, _ = F.grid_points(lo - 1.0, hi + 1.0, voxel, dtype=D)
    with torch.no_grad():
        d = sdf(vol, pts)
    return pts[d.abs() < band]


def test_records_are_well_formed(tmp_path):
    plan = pelvic_plan(tmp_path)
    mine = set(plan.bases("volumes")) | set(plan.bases("muscles"))
    issues = [i for kind, base, name, v in iter_measures(plan) if base in mine for i in measure_issues(v, f"{base}.{name}")]
    for base, rec in plan.bases("muscles").items():
        issues += measure_issues(rec["volume"]["mass"], f"{base}.volume.mass")
    assert issues == []
    assert muscles.validate_records(plan) == []
    assert {r["group"] for r in plan.bases("muscles").values()} == {"pelvic_floor"}
    for res in (resolve(plan, {"sex": "F"}), resolve(plan, {"sex": "M"})):
        for rec in plan.bases("volumes").values():
            for name in rec.get("derived") or {}:
                assert math.isfinite(res.f(f"{rec['base']}.{name}")), name


def test_station_widths_and_canal_length_at_rest(tmp_path):
    v = one(tmp_path, "vagina", sex="F")["vagina"]
    m = v.meta
    for (mean, sd), w, r in zip(STATIONS, m["widths"].tolist(), m["rest_radius"].tolist()):
        assert abs(w - mean) <= sd, (w, mean)
        assert r == pytest.approx(w / math.pi, rel=1e-9)  # rest radius from the collapsed perimeter
    assert torch.allclose(m["lateral"], m["widths"] / 2)  # collapsed at rest
    assert float(m["ap"].min()) * 2 > 0.5  # the walls a slit apart, above the 0.5 mm extraction voxel
    assert abs(float(m["anterior_mm"]) - ANTERIOR[0]) <= ANTERIOR[1]
    assert abs(float(m["posterior_mm"]) - POSTERIOR[0]) <= POSTERIOR[1]
    assert float(m["anterior_mm"]) <= float(m["axis_mm"]) <= float(m["posterior_mm"])
    axis = m["axis"]
    assert float(torch.linalg.norm(axis[1:] - axis[:-1], dim=1).sum()) == pytest.approx(float(m["axis_mm"]), rel=0.01)


def test_canal_is_open_from_the_introitus(tmp_path):
    vols = one(tmp_path, "vagina", sex="F")
    v = vols["vagina"]
    axis = v.meta["axis"]
    k = int(0.7 * axis.shape[0])
    with torch.no_grad():
        assert float(sdf(v, axis[:k]).max()) < 0
        assert float(sdf(v, v.meta["opening"][None])[0]) < 0
        assert float(sdf(vols["vaginal_wall"], axis[:k]).min()) > 0  # the wall is around the lumen, not in it
    assert {"carve"} <= set(v.tags) and "canal_wall" in vols["vaginal_wall"].tags


def test_stretch_respects_the_strain_limit(tmp_path):
    m1 = one(tmp_path / "a", "vagina", sex="F", canal_stretch=1.5)["vagina"].meta
    m3 = one(tmp_path / "b", "vagina", sex="F", canal_stretch=3.0)["vagina"].meta
    assert torch.allclose(m1["lateral"], m1["rest_radius"] * 1.5)
    assert float(m3["stretch"]) == pytest.approx(float(m3["stretch_limit"]))
    assert torch.allclose(m3["lateral"], m3["rest_radius"] * float(m3["stretch_limit"]))
    assert torch.allclose(m3["ap"], m3["lateral"])  # opened round
    a3 = one(tmp_path / "c", "anus", sex="F", anal_stretch=3.0)["anus"].meta
    assert float(a3["stretch"]) == pytest.approx(float(a3["stretch_limit"]))


def test_labial_cleft_is_open_and_the_minora_are_clear(tmp_path):
    vols = one(tmp_path / "L", "labia_L", sex="F", labia_minora_protrusion=2)
    vols.update(one(tmp_path / "R", "labia_R", sex="F", labia_minora_protrusion=2))
    gap = float(vols["labia_majora_L"].meta["cleft_gap"])
    mid = vols["labia_majora_L"].meta["midline"]
    off = torch.linspace(-15.0, 15.0, 13, dtype=D)
    dy, dz = torch.meshgrid(off, off, indexing="ij")
    shift = torch.stack([0 * dy, dy, dz], -1).reshape(-1, 3)
    pts = (mid[:, None, :] + shift[None]).reshape(-1, 3) * torch.tensor([0.0, 1.0, 1.0], dtype=D)  # on the midline plane
    with torch.no_grad():
        for name in ("labia_majora_L", "labia_majora_R", "labia_minora_L", "labia_minora_R"):
            assert float(sdf(vols[name], pts).min()) >= gap / 2 - 1e-6, name
        near = grid_near(vols["labia_minora_L"], 0.25, 0.6)
        assert near.shape[0] > 100
        assert float(sdf(vols["labia_majora_L"], near).min()) >= gap - 0.25 - 1e-4


def test_glans_to_anus_and_perineum_within_the_spread(tmp_path):
    m = one(tmp_path, "clitoris", sex="F")["clitoral_glans"].meta
    assert 59.5 <= float(m["glans_to_anus_mm"]) <= 96.1  # meta-analysis range (spec §3.2)
    assert 3 <= float(m["perineum_mm"]) <= 55  # Kreklau range (spec §3.1)
    assert float(m["glans_to_meatus_mm"]) == pytest.approx(22.63)


def test_erect_and_flaccid_ratios(tmp_path):
    f = one(tmp_path / "f", "penis", sex="M", erection=0.0)["penis"]
    e = one(tmp_path / "e", "penis", sex="M", erection=1.0)["penis"]
    lf, le = float(f.meta["length_mm"]), float(e.meta["length_mm"])
    cf, ce = float(f.meta["girth_mm"]), float(e.meta["girth_mm"])
    assert lf == pytest.approx(91.6) and cf == pytest.approx(93.1)
    assert le / lf == pytest.approx(LENGTH_RATIO, rel=1e-9)
    assert ce / cf == pytest.approx(GIRTH_RATIO, rel=1e-9)
    assert 1.7 <= (le * ce * ce) / (lf * cf * cf) <= 5.0  # Udelson 2007 range of the volume ratio
    for v in (f, e):
        c = v.meta["centreline"]
        assert float(torch.linalg.norm(c[1:] - c[:-1], dim=1).sum()) == pytest.approx(float(v.meta["shaft_mm"]), rel=0.01)


def test_section_perimeter_and_the_built_girth(tmp_path):
    # three coincident unit circles smooth-unioned: -k ln 3 e^(-d/k) = d - k ln 3, a circle of radius 1 + k ln 3
    assert section_perimeter(0.0, 0.0, 1.0, 0.0, 1.0, 0.1) == pytest.approx(2 * math.pi * (1 + 0.1 * math.log(3)), rel=1e-3)
    v = one(tmp_path, "penis", sex="M")["penis"]
    c = v.meta["centreline"]
    k = c.shape[0] // 2
    t = c[k + 1] - c[k - 1]
    t = t / torch.linalg.norm(t)
    a = torch.linalg.cross(t, torch.tensor([1.0, 0.0, 0.0], dtype=D))
    a = a / torch.linalg.norm(a)
    b = torch.linalg.cross(t, a)
    th = torch.linspace(0.0, 2 * math.pi, 361, dtype=D)[:-1]
    u = torch.cos(th)[:, None] * a + torch.sin(th)[:, None] * b
    lo, hi = torch.zeros(360, dtype=D), torch.full((360,), 3.0 * float(v.meta["radius"]), dtype=D)
    with torch.no_grad():
        for _ in range(40):
            m = 0.5 * (lo + hi)
            inside = sdf(v, c[k] + m[:, None] * u) < 0
            lo, hi = torch.where(inside, m, lo), torch.where(inside, hi, m)
    ring = c[k] + (0.5 * (lo + hi))[:, None] * u
    perimeter = float(torch.linalg.norm(torch.roll(ring, -1, 0) - ring, dim=1).sum())
    assert perimeter == pytest.approx(float(v.meta["girth_mm"]), rel=0.02)


def test_testis_volumes(tmp_path):
    vols = one(tmp_path / "a", "scrotum", sex="M")
    assert float(vols["testis_L"].meta["volume_ml"]) == pytest.approx(10.2, rel=1e-9)
    assert float(vols["testis_R"].meta["volume_ml"]) == pytest.approx(10.6, rel=1e-9)
    big = one(tmp_path / "b", "scrotum", sex="M", testis_volume=15.0)
    assert float(big["testis_L"].meta["volume_ml"]) == pytest.approx(15.0 * 10.2 / 10.4, rel=1e-9)
    with torch.no_grad():
        for side in ("L", "R"):
            assert float(sdf(vols["scrotum"], vols[f"testis_{side}"].meta["centre"][None])[0]) < 0  # inside the sac


@pytest.mark.parametrize("state", [0, 1, 2, 3])
def test_foreskin_leaves_a_gap_in_every_state(tmp_path, state):
    vols = one(tmp_path / "g", "glans", sex="M", foreskin=state)
    fs = one(tmp_path / "f", "foreskin", sex="M", foreskin=state)["foreskin"]
    gap = float(fs.meta["gap_mm"])
    near = grid_near(vols["glans"], 0.2, 0.5)
    assert near.shape[0] > 100
    with torch.no_grad():
        assert float(sdf(fs, near).min()) >= gap - 0.2 - 1e-4
        tip, axis = vols["glans"].meta["tip"], vols["glans"].meta["axis"]
        assert float(sdf(fs, (tip + axis * 1.0)[None])[0]) > 0  # open at the tip
    assert float(fs.meta["coverage"]) == state


def test_foreskin_coverage_grows_with_the_state(tmp_path):
    ends = [float(one(tmp_path / str(s), "foreskin", sex="M", foreskin=s)["foreskin"].meta["end_mm"]) for s in range(4)]
    assert ends == sorted(ends) and len(set(ends)) == 4


def test_penis_and_scrotum_stay_apart_at_rest(tmp_path):
    vols = one(tmp_path / "p", "penis", sex="M")
    sc = one(tmp_path / "s", "scrotum", sex="M")["scrotum"]
    near = grid_near(vols["penis"], 0.3, 1.0)
    base = vols["penis"].meta["base"]
    near = near[torch.linalg.norm(near - base, dim=1) > 30.0]
    assert near.shape[0] > 100
    with torch.no_grad():
        assert float(sdf(sc, near).min()) >= 0.8 - 0.3 - 1e-4


@pytest.mark.parametrize("sex,length", [("F", 31.0), ("M", 36.0)])
def test_anal_canal_length(tmp_path, sex, length):
    vols = one(tmp_path, "anus", sex=sex)
    m = vols["anus"].meta
    assert float(m["length_mm"]) == pytest.approx(length)
    assert float(torch.linalg.norm(m["top"] - m["verge"])) == pytest.approx(length)
    with torch.no_grad():
        mids = m["verge"] + (m["top"] - m["verge"]) * torch.linspace(0.0, 0.95, 8, dtype=D)[:, None]
        assert float(sdf(vols["anus"], mids).max()) < 0
    assert "carve" in vols["anus"].tags and "canal_wall" in vols["anal_wall"].tags


@pytest.mark.parametrize("sex", ["F", "M"])
def test_nsfw_off_builds_the_envelope_and_no_genitalia(tmp_path, sex):
    *_, off = build(tmp_path / "off", sex=sex, nsfw=False)
    assert set(off) == {"perineal_body", "envelope"}
    assert not [v.id for v in off.values() if "carve" in v.tags]
    *_, on = build(tmp_path / "on", sex=sex)
    assert "envelope" not in on and "perineal_body" in on
    assert GENITAL & set(on)
    other = "penis" if sex == "F" else "labia_majora_L"
    assert other not in on


def test_left_and_right_mirror(tmp_path):
    vols = one(tmp_path / "L", "labia_L", sex="F")
    vols.update(one(tmp_path / "R", "labia_R", sex="F"))
    vols.update(one(tmp_path / "c", "clitoris", sex="F"))
    g = torch.Generator().manual_seed(7)
    for left, right in (("labia_majora_L", "labia_majora_R"), ("labia_minora_L", "labia_minora_R"),
                        ("clitoral_crus_L", "clitoral_crus_R"), ("vestibular_bulb_L", "vestibular_bulb_R")):
        lo, hi = vols[left].node.bounds()
        p = lo + (hi - lo) * torch.rand(400, 3, generator=g, dtype=D)
        with torch.no_grad():
            assert torch.allclose(sdf(vols[left], p), sdf(vols[right], p * FLIP), atol=1e-6), left


def test_pelvic_floor_paths_resolve(tmp_path):
    plan = pelvic_plan(tmp_path)
    for sex in ("F", "M"):
        res = resolve(plan, {"sex": sex})
        sk = build_skeleton(plan, res)
        bones.make_bones(plan, res, sk, dtype=D)
        lengths = muscles.muscle_lengths(plan, res, sk)
        assert set(lengths) == set(plan.kind("muscles"))
        for mid, L in lengths.items():
            assert bool(torch.isfinite(L).all()) and float(L.min()) > 5.0, mid


def test_mons_depot_follows_bmi(tmp_path):
    plan = pelvic_plan(tmp_path)
    lean = resolve(plan, {"sex": "F", "mass": 45.0, "stature": 1700.0})  # BMI 15.6
    heavy = resolve(plan, {"sex": "F", "mass": 110.0, "stature": 1650.0})  # BMI 40.4
    assert lean.f("mons.depot_mm") == pytest.approx(7.5)
    assert heavy.f("mons.depot_mm") == pytest.approx(25.0)
    t = {}
    for name, dials in (("lean", {"mass": 45.0, "stature": 1700.0}), ("heavy", {"mass": 110.0, "stature": 1650.0})):
        t[name] = float(one(tmp_path / name, "mons", sex="F", **dials)["mons"].meta["thickness_mm"])
    assert t["heavy"] > 2.5 * t["lean"]


def test_suspensory_ligament_joins_the_symphysis_to_the_root(tmp_path):
    vols = one(tmp_path, "penis", sex="M")
    lig = vols["suspensory_ligament"]
    a, b = lig.meta["from_symphysis"], lig.meta["to_root"]
    assert float(torch.linalg.norm(a - b)) > 3.0
    with torch.no_grad():
        assert float(sdf(lig, (0.5 * (a + b))[None]).max()) < 0  # the band passes through its own midpoint
        assert float(sdf(lig, a[None]).max()) < 1.0 and float(sdf(lig, b[None]).max()) < 1.0


def test_surface_volumes_carry_their_canonical_region(tmp_path):
    vols = one(tmp_path / "L", "labia_L", sex="F")
    vols.update(one(tmp_path / "c", "clitoris", sex="F"))
    vols.update(one(tmp_path / "m", "mons", sex="F"))
    assert vols["labia_majora_L"].meta["region"] == "genital_skin"
    assert vols["labia_minora_L"].meta["region"] == "genital_mucosa"
    assert vols["clitoral_glans"].meta["region"] == "genital_mucosa"
    assert vols["clitoral_hood"].meta["region"] == "genital_skin"
    assert "region" not in vols["mons"].meta  # the pad is the pubis: the canonical mesh keeps one flow over it


def test_genitocrural_fold_lies_between_the_cleft_and_the_thigh(tmp_path):
    plan = pelvic_plan(tmp_path / "p")
    tuber_x = float(resolve(plan, {"sex": "F"}).f("pelvis.tuber_x"))
    maj = one(tmp_path / "L", "labia_L", sex="F")["labia_majora_L"].meta
    fold = maj["genitocrural_x"]
    assert float(fold.min()) > float(maj["cleft_gap"]) / 2
    assert float(fold.max()) < tuber_x  # the majus ends inside the ischial tuberosities: the medial thigh takes over beyond


def test_pelvic_diaphragm_is_a_sling_from_pubis_through_ischium_to_coccyx():
    recs = {r["id"]: r for r in json.loads((HUMAN / "muscles" / "pelvic.json").read_text())["records"]}
    ends = {}
    for mid in ("puborectalis", "pubococcygeus", "iliococcygeus", "coccygeus"):
        text = json.dumps(recs[mid]["heads"])
        ends[mid] = {k for k in ("arcus_tendineus_anterior", "arcus_tendineus_posterior", "obturator_center", "ischial_spine",
                                 "coccyx.tip", "sacrum.apex", "sacrum.s3_lateral", "anus.top_y") if k in text}
    assert "arcus_tendineus_anterior" in ends["puborectalis"] and "anus.top_y" in ends["puborectalis"]  # pubis, behind the anorectal junction
    assert "arcus_tendineus_anterior" in ends["pubococcygeus"] and "coccyx.tip" in ends["pubococcygeus"]
    assert "arcus_tendineus_posterior" in ends["iliococcygeus"] and "coccyx.tip" in ends["iliococcygeus"]
    assert "ischial_spine" in ends["coccygeus"] and "coccyx.tip" in ends["coccygeus"]
    assert recs["puborectalis"]["homology"] == "pelvic_floor_sling"
