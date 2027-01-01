"""The soft body: segment coordinates on the inner surface, layers that nest (bone ⊂ inner ⊂ fat ⊂ skin), the fat law and
its fascia clamps, breast volumes calibrated to their dial, skin circumferences against 2πr, tissue masses, and every soft
dial read; on a stand-in body (blob and rod bones with capsule muscles, every joint the human soft data names) written to a
temporary folder, once with small test regions and once with the human plan's own soft-tissue files."""

import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("skimage")

from anatomy.plan import body as body_mod, bones, field as F, frames  # noqa: E402
from anatomy.plan.body import build_body, circumferences, segment_point, tissue_masses  # noqa: E402
from anatomy.plan.fat import depot_amplitudes, region_thickness  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import iter_measures, load_plan, measure_issues  # noqa: E402

D = torch.float64
HUMAN = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"
SOFT = ["fat/regions.json", "fascia/body.json", "skin/regions.json", "volumes/torso.json"]
LS = ["L", "R"]


@bones.generator("body_test_rod")
def _rod(ctx):
    return bones.BoneShape(F.Capsule(ctx.param("a"), ctx.param("b"), ctx.param("r")))


@bones.generator("body_test_blob")
def _blob(ctx):
    return bones.BoneShape(F.Ellipsoid(ctx.param("center"), ctx.param("radii")))


def rod(id, frame, b, r, anchors=None, sides=None):
    rec = {"id": id, "class": "long", "generator": "body_test_rod", "frame": frame, "anchors": anchors or {},
           "shape": {"a": [0, 0, 0], "b": b, "r": r}}
    if sides:
        rec["sides"] = sides
    return rec


def blob(id, frame, center, radii, anchors=None, sides=None):
    rec = {"id": id, "class": "irregular", "generator": "body_test_blob", "frame": frame, "anchors": anchors or {},
           "shape": {"center": center, "radii": radii}}
    if sides:
        rec["sides"] = sides
    return rec


def at(pos):
    return {"pos": pos}


def joint(id, parent, child, anchor, sides=None):
    rec = {"id": id, "type": "ball", "parent": parent, "child": child, "at": anchor, "dofs": []}
    if sides:
        rec["sides"] = sides
    return rec


def seg(s, t, a, frm=None, reach=None):
    d = {"segment": s, "t": t, "around": a}
    if frm:
        d["from"] = frm
    if reach:
        d["reach"] = reach
    return d


def write(path: Path, kind: str, records, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": f"aistudio.bodyplan.{kind}/1", **meta, "records": records}))


def stand_in(folder: Path, soft: str):
    human = json.loads((HUMAN / "plan.json").read_text())
    (folder / "plan.json").write_text(json.dumps({
        "schema": "aistudio.bodyplan/1", "id": "stand_in", "sexes": ["F", "M"], "size": human["size"],
        "flexibility": human["flexibility"], "root": {"pos": [0, 900, 0]}}))
    j = lambda id, **kw: {"joint": id, **kw}  # noqa: E731
    write(folder / "bones" / "stand_in.json", "bones", [
        blob("pelvis", "root", [0, 30, -10], [150, 110, 100], {"acetabulum": at([90, 0, 0]), "s1": at([0, 60, -50])}),
        blob("lumbar", j("lumbosacral"), [0, 85, 30], [120, 120, 95], {"top": at([0, 170, 0])}),
        blob("chest", j("t12_l1"), [0, 130, 50], [140, 160, 110], {"c7": at([0, 260, 0]), "sc": at([25, 250, 120])}),
        rod("neck", j("c7_t1"), [0, 110, 10], 50, {"occiput": at([0, 120, 10])}),
        blob("head", j("atlanto_occipital"), [0, 80, 30], [75, 100, 95]),
        rod("clavicle", j("sternoclavicular"), [205, 10, -40], 10, {"acromion": at([205, 10, -40])}, LS),
        rod("humerus", j("glenohumeral"), [0, -300, 0], 14, {"elbow": at([0, -300, 0])}, LS),
        rod("forearm", j("humeroulnar"), [0, -240, 0], 12, {"wrist": at([0, -240, 0])}, LS),
        blob("hand", j("wrist"), [0, -60, 0], [42, 65, 15], {"mcp": at([0, -100, 0])}, LS),
        rod("fingers", j("mcp3"), [0, -80, 0], 8, None, LS),
        rod("femur", j("hip"), [0, -420, 0], 13, {"knee": at([0, -420, 0])}, LS),
        rod("tibia", j("knee"), [0, -390, 0], 12, {"ankle": at([0, -390, 0])}, LS),
        blob("foot", j("ankle"), [0, -40, 60], [40, 30, 110], {"mtp": at([0, -60, 150])}, LS),
        blob("toes", j("mtp2"), [0, -5, 25], [35, 12, 25], None, LS)])
    write(folder / "joints" / "stand_in.json", "joints", [
        joint("lumbosacral", "pelvis", "lumbar", "s1"), joint("t12_l1", "lumbar", "chest", "top"),
        joint("c7_t1", "chest", "neck", "c7"), joint("atlanto_occipital", "neck", "head", "occiput"),
        joint("sternoclavicular", "chest", "clavicle", "sc", LS), joint("glenohumeral", "clavicle", "humerus", "acromion", LS),
        joint("humeroulnar", "humerus", "forearm", "elbow", LS), joint("wrist", "forearm", "hand", "wrist", LS),
        joint("mcp3", "hand", "fingers", "mcp", LS), joint("hip", "pelvis", "femur", "acetabulum", LS),
        joint("knee", "femur", "tibia", "knee", LS), joint("ankle", "tibia", "foot", "ankle", LS),
        joint("mtp2", "foot", "toes", "mtp", LS)])
    write(folder / "muscles" / "stand_in.json", "muscles", [
        {"id": "thigh", "sides": LS, "group": "thighs", "bone": "femur", "from": [0, -40, 0], "to": [0, -380, 0], "r": 55},
        {"id": "calf", "sides": LS, "group": "calves", "bone": "tibia", "from": [0, -40, 0], "to": [0, -340, 0], "r": 45},
        {"id": "upper_arm", "sides": LS, "group": "arms", "bone": "humerus", "from": [0, -30, 0], "to": [0, -270, 0], "r": 38},
        {"id": "forearm", "sides": LS, "group": "forearms", "bone": "forearm", "from": [0, -20, 0], "to": [0, -200, 0],
         "r": 30}])
    (folder / "dials").mkdir()
    for name in ("identity.json", "soft.json"):
        shutil.copy(HUMAN / "dials" / name, folder / "dials" / name)
    if soft == "human":
        for rel in SOFT:
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(HUMAN / rel, folder / rel)
        # the human envelope on a coarse grid: the stand-in's shapes are smooth, and the test stays quick
        fat = json.loads((folder / "fat" / "regions.json").read_text())
        if "envelope" in fat:
            fat["envelope"]["voxel_mm"] = 5.0
            (folder / "fat" / "regions.json").write_text(json.dumps(fat))
        return load_plan(folder)
    human_fat = json.loads((HUMAN / "fat" / "regions.json").read_text())
    tref = lambda f, m: {"F": [f, 0], "M": [m, 0], "scale": "A", "unverified": True, "note": "test"}  # noqa: E731
    write(folder / "fat" / "test.json", "fat", [
        {"id": "belly", "at": seg(["lumbosacral", "t12_l1"], 0.5, 0, "outside", 400), "dims": {"t_ref_mm": tref(22, 12)},
         "bf_slope": {"F": 0.8, "M": 0.8}, "sigma_mm": 40, "dial": "dial.fat_belly", "trunk": True},
        {"id": "thigh", "sides": LS, "at": seg(["hip", "knee"], 0.5, 0), "dims": {"t_ref_mm": tref(18, 7)},
         "bf_slope": {"F": 0.6, "M": 0.4}, "sigma_mm": 50, "dial": "dial.fat_thighs"}], law=human_fat["law"])
    write(folder / "fascia" / "test.json", "fascia", [
        {"id": "iliotibial_band", "sides": ["R"], "path": [seg(["hip", "knee"], 0.2, 90), seg(["hip", "knee"], 0.8, 90)],
         "width_mm": 40}])
    write(folder / "skin" / "test.json", "skin", [
        {"id": "limbs", "at": {"joint": "lumbosacral"}, "dims": {"thickness_mm": {"both": [1.6, 0], "src": "test"}},
         "sigma_mm": 100},
        {"id": "navel", "at": seg(["lumbosacral", "t12_l1"], 0.2, 0, "outside", 400), "depth_mm": 8, "width_mm": 14}],
        defaults={"thickness_mm": 1.6})
    (folder / "volumes").mkdir()
    shutil.copy(HUMAN / "volumes" / "torso.json", folder / "volumes" / "torso.json")
    return load_plan(folder)


def standin_muscles(plan, res, skel, wrap, dtype):
    out = {}
    for mid, rec in plan.kind("muscles").items():
        M = skel.bones[f"{rec['bone']}_{rec['side']}"]
        a = frames.apply(M, torch.tensor(rec["from"], dtype=D))
        b = frames.apply(M, torch.tensor(rec["to"], dtype=D))
        out[mid] = SimpleNamespace(node=F.Capsule(a, b, float(rec["r"])).named(mid, layer="muscle"), layer=1,
                                   group=rec["group"], side=rec["side"])
    return out


def build(plan, dials=None, **kw):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(body_mod, "_muscle_builder", lambda: standin_muscles)
        return build_body(plan, resolve(plan, dials or {}), dtype=D, **kw)


@pytest.fixture(scope="module")
def own(tmp_path_factory):
    plan = stand_in(tmp_path_factory.mktemp("own"), "own")
    return plan, build(plan)


@pytest.fixture(scope="module")
def human(tmp_path_factory):
    plan = stand_in(tmp_path_factory.mktemp("human"), "human")
    return plan, build(plan)


def nest_check(body, extra):
    torch.manual_seed(0)
    lo, hi = (b.detach().clamp(-2000, 3000) for b in body.outer.bounds())
    near = (extra[None] + 25.0 * torch.randn(20, extra.shape[0], 3, dtype=D)).reshape(-1, 3)
    p = torch.cat([lo + torch.rand(3000, 3, dtype=D) * (hi - lo), near])
    v = {name: F.evaluate(body.layers[name], p) for name in ("bone", "inner", "fat", "skin")}
    assert bool((v["bone"] < 0).any()) and bool((v["fat"] < 0).any())
    for a, b in (("bone", "inner"), ("inner", "fat"), ("fat", "skin")):
        bad = (v[a] < 0) & ~(v[b] < 0)
        assert int(bad.sum()) == 0, f"{a} ⊄ {b} at {p[bad][:3].tolist()}"


def test_segment_point_lands_on_the_inner_surface(own):
    _, body = own
    inner = body.layers["inner"]
    med = segment_point(body.skel, inner, ["hip", "knee"], 0.5, 270, "L")
    lat = segment_point(body.skel, inner, ["hip", "knee"], 0.5, 90, "L")
    other = segment_point(body.skel, inner, ["hip", "knee"], 0.5, 270, "L", mode="outside", reach=300)
    right = segment_point(body.skel, inner, ["hip", "knee"], 0.5, 90, "R")
    pts = torch.stack([med, lat, other, right])
    assert float(F.evaluate(inner, pts).abs().max()) < 0.05
    assert float(med[0]) == pytest.approx(90 - 55, abs=0.5)  # the left thigh's medial muscle surface
    assert float(lat[0]) == pytest.approx(90 + 55, abs=0.5)
    assert float(other[0]) == pytest.approx(-90 - 55, abs=0.5)  # from outside, the first surface is the right thigh's
    assert float(right[0]) == pytest.approx(-90 - 55, abs=0.5)  # lateral on the right is −x
    assert float(F.evaluate(inner, body.fat_thickness.anchors).abs().max()) < 0.05


def test_layers_nest(own, human):
    for _, body in (own, human):
        nest_check(body, body.fat_thickness.anchors.detach())


def test_fat_thickness_follows_the_law(own):
    plan, body = own
    t = region_thickness

    def belly(**dials):
        return float(t(plan, resolve(plan, dials))["belly"])
    assert belly() == pytest.approx(22.0)  # F at the reference body fat (30 %)
    assert belly(bodyfat=40) == pytest.approx(30.0)  # the table's 40 % column
    assert belly(sex="M", bodyfat=10) == pytest.approx(4.0)  # the table's M 10 % column
    assert belly(sex="M") == pytest.approx(12.0)
    assert belly(fat_belly=1.5) == pytest.approx(33.0)
    assert belly(age=50) == pytest.approx(22.0 * 1.2)  # trunk: +0.1 per decade above 30
    assert float(t(plan, resolve(plan, {"age": 50}))["thigh_L"]) == pytest.approx(18.0 * 0.9)  # limbs: −0.05 per decade
    ft = body.fat_thickness
    i = ft.ids.index("belly")
    assert float(ft.value(ft.anchors[i:i + 1])) == pytest.approx(22.0, rel=1e-4)


def test_a_fascia_path_clamps_the_thickness(own):
    _, body = own
    ft = body.fat_thickness
    pin = next(p for p in ft.pins if p.id == "iliotibial_band_R")
    assert float(ft.value(pin.points.detach()).abs().max()) < 1e-6
    mirrored = pin.points.detach() * torch.tensor([-1.0, 1.0, 1.0], dtype=D)  # the left thigh has no band here
    assert torch.allclose(ft.value(mirrored), torch.full((mirrored.shape[0],), 18.0, dtype=D), rtol=1e-4)


def test_breast_volume_matches_the_dial_and_places_the_nipple(own):
    plan, body = own
    tissue = F.Union([q.node for q in body.parts if q.layer in ("bone", "muscle")])
    for side in LS:
        vol = body.volumes[f"breast_{side}"]
        lo, hi = vol.node.bounds()
        pts, _ = F.grid_points(lo, hi, 1.0, dtype=D)
        n = 0
        for k in range(0, pts.shape[0], F.CHUNK):
            q = pts[k:k + F.CHUNK]
            q = q[F.evaluate(vol.node, q, 1.0) < 0]
            n += int((F.evaluate(tissue, q, 1.0) >= 0).sum()) if q.shape[0] else 0
        assert n / 1000.0 == pytest.approx(450.0, rel=0.03)
        assert vol.meta["measured_ml"] == pytest.approx(450.0, rel=0.01)
        assert vol.meta["sn_mm"] == pytest.approx(210.0, abs=6.0)
        assert {"areola_" + side, "nipple_" + side} <= set(body.volumes)
        assert vol.meta["curves"]["inframammary"].shape == (7, 3)
    nl, nr = body.volumes["breast_L"].meta["nipple"], body.volumes["breast_R"].meta["nipple"]
    assert float(torch.linalg.norm(nl - nr)) == pytest.approx(205.0, abs=6.0)
    assert float(nl[0]) == pytest.approx(-float(nr[0]), abs=0.5)
    male = build(plan, {"sex": "M"}, parts=("bone", "muscle", "volume"))
    assert not any("breast" in v.tags for v in male.volumes.values()) and "viscera" in male.volumes


def test_a_cylinder_like_thigh_measures_2_pi_r(own):
    _, body = own
    got = circumferences(body, ["thigh"])["thigh"]["mm"]
    r = 55.0 + 18.0 + 1.6  # muscle capsule + the thigh's fat at 30 % body fat + skin
    assert got == pytest.approx(2 * math.pi * r, rel=0.01)


def test_tissue_masses_count_every_layer(own):
    _, body = own
    m = tissue_masses(body, voxel=6.0)
    for name in ("bone", "muscle", "volume", "fat", "skin"):
        assert m["layers"][name]["mass_kg"] > 0
    assert m["tissue_kg"] + m["residual_kg"] == pytest.approx(m["mass_kg"])
    assert m["volumes"]["breast_L"]["volume_cm3"] == pytest.approx(450.0, rel=0.15)


def test_the_human_soft_data_resolves_on_the_stand_in(human):
    plan, body = human
    inner = body.layers["inner"]
    for t in (body.fat_thickness, body.skin_thickness):
        assert float(F.evaluate(inner, t.anchors.detach()).abs().max()) < 0.5
        assert bool(torch.isfinite(t.values).all()) and float(t.values.min()) >= 0
    for pin in body.fat_thickness.pins:
        assert float(F.evaluate(inner, pin.points.detach()).abs().max()) < 0.5
    assert body.creases is not None and {"breast_L", "breast_R", "viscera"} <= set(body.volumes)
    lean = region_thickness(plan, resolve(plan, {"sex": "M"}))
    assert "pec_L" in lean and "mons_pubis" not in lean
    assert "mons_pubis" in region_thickness(plan, resolve(plan, {}))


def test_the_human_soft_data_is_well_formed(tmp_path):
    shutil.copy(HUMAN / "plan.json", tmp_path / "plan.json")
    for rel in SOFT + ["dials/identity.json", "dials/soft.json"]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(HUMAN / rel, tmp_path / rel)
    plan = load_plan(tmp_path)
    issues = []
    for kind, base, name, m in iter_measures(plan):
        if kind in ("fat", "skin", "volumes", "fascia"):
            issues += measure_issues(m, f"{kind}.{base}.{name}")
    assert issues == []
    soft = {r["id"] for r in json.loads((HUMAN / "dials" / "soft.json").read_text())["records"]}
    for rid, rec in plan.kind("fat").items():
        names = rec.get("dial") or []
        assert {n.removeprefix("dial.") for n in ([names] if isinstance(names, str) else names)} <= soft, rid
    from anatomy.plan import fat, skin, volumes
    assert fat.validate_records(plan) + skin.validate_records(plan) + volumes.validate_records(plan) == []


def test_every_soft_dial_is_read(own, human):
    plan, body = human
    specs = json.loads((HUMAN / "dials" / "soft.json").read_text())["records"]
    for spec in specs:
        assert spec.get("read_by") or spec.get("applies"), spec["id"]
    res = resolve(plan, {})
    fat_dials = {spec["id"] for spec in specs if spec["group"] == "fat" and not spec.get("applies")} | {"pec_fat"}
    # every fat region of the human plan, the head's compartments (fat/face.json) included: values only, no skeleton; a depot
    # dial (the DNA's fitted fat) is read by its depot's amplitude
    full = load_plan("human")
    for d in sorted(fat_dials):
        changed = False
        read = depot_amplitudes if d.startswith("depot_") else region_thickness
        for sex in ("F", "M"):
            base = read(full, resolve(full, {"sex": sex}))
            moved = read(full, resolve(full, {"sex": sex, d: 2.0}))
            changed |= any(float(moved[k]) != pytest.approx(float(v)) for k, v in base.items())
        assert changed, f"no fat region or depot reads {d}"
    for spec in specs:
        for app in spec.get("applies") or []:
            for pattern in app.get("multiply", []):
                assert pattern in res.ns, f"{spec['id']} multiplies {pattern}, which is not resolved"
    more = resolve(plan, {"visceral": 2.0})
    assert float(more["viscera.visceral_ml"]) == pytest.approx(2.0 * float(res["viscera.visceral_ml"]))
    shape = json.dumps([r.get("shape") for r in plan.kind("volumes").values()])
    for d in ("breast_volume_L", "breast_volume_R", "breast_gland", "ptosis", "nipple_scale"):
        assert f"dial.{d}" in shape, d
    # the breast reads them: a fuller, lower, larger-nippled breast moves its measures
    own_plan, own_body = own
    other = build(own_plan, {"breast_volume_L": 300, "ptosis": 2.5, "nipple_scale": 1.5, "breast_gland": 0.7},
                  parts=("bone", "muscle", "volume"))
    a, b = own_body.volumes["breast_L"].meta, other.volumes["breast_L"].meta
    assert b["volume_ml"] == pytest.approx(300.0) and b["measured_ml"] == pytest.approx(300.0, rel=0.01)
    assert b["sn_mm"] > a["sn_mm"] + 15 and b["density"] > a["density"]
    lo_a, hi_a = own_body.volumes["areola_L"].node.bounds()
    lo_b, hi_b = other.volumes["areola_L"].node.bounds()
    assert float((hi_b - lo_b).max()) > 1.3 * float((hi_a - lo_a).max())
    muscles = Path(body_mod.__file__).parent / "muscles.py"
    if not muscles.is_file():
        pytest.skip("anatomy/plan/muscles.py (the reader of the build dials) is not written yet")
    src = muscles.read_text()
    assert "dial.hyp_" in src and "dial.tone" in src
