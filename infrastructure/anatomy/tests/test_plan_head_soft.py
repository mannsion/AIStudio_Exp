"""The head's soft tissue (anatomy/plan/volumes/head.py) on a temporary copy of the human plan: the soft-tissue depth at every
T-Table landmark of the built head within one sd at the mean dials (and still after the face's fairing), the globe inside the
orbit, the teeth inside the lips at rest, the mouth-width and nose-projection rules, the ears on porion, left/right symmetry
and an open palpebral fissure.

The head is composed the way anatomy/plan/body.py composes it (bones and skin-covered volumes under the fat and skin
layers, less the bones a volume encloses, `bare` volumes outside them, `carve` volumes subtracted from them, and the
volumes that target measured depths calibrated against the result). The copy drops the general `face` fat region of
fat/regions.json: the facial compartments of fat/face.json replace it (its wide blend reaches the nose and ears)."""

import json
import shutil

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import field as F, frames  # noqa: E402
from anatomy.plan.body import SURFACE_TAGS, _fat_field, calibrate_volumes, join_surfaces, soft_of, surface_on_rays  # noqa: E402
from anatomy.plan.bones import make_bones  # noqa: E402
from anatomy.plan.fat import fat_node  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, load_plan, mean_sd  # noqa: E402
from anatomy.plan.skeleton import build_skeleton  # noqa: E402
from anatomy.plan.skin import skin_node, skin_thickness  # noqa: E402
from anatomy.plan.volumes import VolumeContext, discover  # noqa: E402
from anatomy.plan.volumes import head as H  # noqa: E402

D = torch.float64
NEEDS = ["bones/cranium.json", "bones/face.json", "volumes/head.json", "fat/face.json", "skin/face.json", "dials/head.json"]


def _plan(tmp):
    src = PLANS / "human"
    missing = [n for n in NEEDS if not (src / n).is_file()]
    if missing:
        pytest.skip(f"the human plan lacks {', '.join(missing)}")
    dst = tmp / "human"
    shutil.copytree(src, dst)
    regions = dst / "fat" / "regions.json"
    if regions.is_file():
        doc = json.loads(regions.read_text())
        doc["records"] = [r for r in doc["records"] if r["id"] != "face"]
        regions.write_text(json.dumps(doc))
    # only the head's volumes: the other regions' volumes are not under test
    vdir = dst / "volumes"
    for f in vdir.glob("*.json"):
        if f.name != "head.json":
            f.unlink()
    return load_plan(dst)


class Head:
    def __init__(self, plan, dials):
        self.plan = plan
        self.res = resolve(plan, dials)
        self.skel = build_skeleton(plan, self.res)
        self.bones = make_bones(plan, self.res, self.skel, D)
        self.inner = F.Union([b.world for b in self.bones.values()])
        gens = discover()
        self.vols = {}
        self.ctx = None
        for rid, rec in plan.kind("volumes").items():
            ctx = VolumeContext(plan, self.res, self.skel, self.inner, rec, D)
            self.ctx = self.ctx or ctx
            for v in gens[rec["generator"]](ctx) or []:
                assert v.id not in self.vols
                self.vols[v.id] = v
        vols = list(self.vols.values())
        enclosed = {b for v in vols for b in v.meta.get("encloses", ())}
        surfaces = [v for v in vols if set(v.tags) & SURFACE_TAGS and "carve" not in v.tags]
        covered = ([b.world for bid, b in self.bones.items() if bid not in enclosed]
                   + [v.node for v in vols if not (set(v.tags) & SURFACE_TAGS or "carve" in v.tags)])
        self.bare = [v.node for v in vols if "bare" in v.tags]
        carve = F.Union([v.node for v in vols if "carve" in v.tags])
        all_inner = F.Union(covered + [v.node for v in surfaces])
        fat_t = _fat_field(plan, self.res, self.skel, all_inner, None)
        skin_t = skin_thickness(plan, self.res, self.skel, all_inner)
        skin = join_surfaces(F.Subtract(skin_node(fat_node(covered, fat_t), skin_t), carve), surfaces)
        self.soft = soft_of(skin, surfaces)
        calibrate_volumes(vols, self.soft)
        self.outer = skin

    def frame(self, side=None):
        return H._axes(self.ctx, "skull", side)

    def lm(self, ref, side=None):
        return H.lm(self.ctx, ref, side)

    def mirror(self, p, vector=False):
        return H._mirror(self.ctx, "skull", p, vector)


@pytest.fixture(scope="module")
def head(tmp_path_factory):
    plan = _plan(tmp_path_factory.mktemp("head"))
    return Head(plan, {"sex": "F"})


def test_depth_at_every_ttable_landmark_within_one_sd(head):
    dep = H._depth(head.ctx)
    rec = head.plan.bases("volumes")["face_envelope"]
    reach = dep.values + 25.0
    hit = surface_on_rays(head.soft, dep.bone, dep.dirs, reach, True, step=0.5, clear=2.0)
    measured = torch.sqrt(((hit - dep.bone) ** 2).sum(-1))
    rows = {r["id"]: r for r in rec["shape"]["rows"]}
    bad = []
    for i, name in enumerate(dep.names):
        base = name[:-2] if name[-2:] in ("_L", "_R") and name[:-2] in rows else name
        mean, sd = mean_sd(rec["dims"][rows[base]["dim"]], "F")
        if abs(float(measured[i]) - mean) > sd:
            bad.append(f"{name}: {float(measured[i]):.1f} mm vs {mean} ± {sd}")
    assert not bad, "; ".join(bad)


def test_the_globe_sits_inside_the_orbit(head):
    for side in ("L", "R"):
        e = H._eye(head.ctx, side)
        lat, up, ant = head.frame(side)
        c = e["c"]
        dac, ec = head.lm("skull.dacryon", side), head.lm("skull.ectoconchion", side)
        orb = head.lm("skull.orbitale", side)
        assert float((dac @ lat)) < float(c @ lat) < float(ec @ lat)
        assert float(orb @ up) < float(c @ up) < float(orb @ up) + float(head.res["skull.OBH"])
        bones = H._bones(head.ctx, H.FACE_BONES + H.VAULT_BONES)
        assert float(F.evaluate(bones, c[None])) > 0
        dirs = torch.nn.functional.normalize(torch.randn(400, 3, generator=torch.Generator().manual_seed(1), dtype=D), dim=1)
        surf = c[None] + dirs * e["radii"].min()
        inside = F.evaluate(bones, surf) < -1.0
        assert float(inside.to(D).mean()) < 0.1


def test_teeth_sit_inside_the_lips_at_rest(head):
    for jaw in ("upper", "lower"):
        for k in (1, 2, 3):
            for side in ("L", "R"):
                t = H._tooth(head.ctx, jaw, k, side)
                front = t["centre"] + t["out"] * (t["bl"] / 2 + 1.5)
                assert float(F.evaluate(head.soft, front[None])) < 0, f"{t['code']}{side} is not covered"
                assert float(F.evaluate(t["crown"], t["centre"][None])) < 0


def test_mouth_width_is_the_intercanine_width_over_0_75(head):
    lips = head.vols["lip_upper"].meta
    c3 = [H._tooth(head.ctx, "upper", 3, s)["tip"] for s in ("L", "R")]
    icw = float(torch.sqrt(((c3[0] - c3[1]) ** 2).sum()))
    width = float(torch.sqrt(((lips["cheilion_L"] - lips["cheilion_R"]) ** 2).sum()))
    assert lips["intercanine_mm"] == pytest.approx(icw, abs=1e-6)
    assert width == pytest.approx(icw / 0.75, abs=1e-3)
    assert icw == pytest.approx(float(head.res["maxilla.intercanine_upper"]), abs=4.0)


def test_the_teeth_meet_in_occlusion(head):
    """The lower incisal edge 1.5–3.5 mm above the upper (overbite) and behind it (overjet), the lower first molar's buccal
    edge within 0–3 mm above the upper's: the arches meet, neither apart nor through each other."""
    lat, up, ant = head.frame()
    u1, l1 = H._tooth(head.ctx, "upper", 1, "L"), H._tooth(head.ctx, "lower", 1, "L")
    u6, l6 = H._tooth(head.ctx, "upper", 6, "L"), H._tooth(head.ctx, "lower", 6, "L")
    overbite = float((l1["tip"] - u1["tip"]) @ up)
    overjet = float((u1["edge"] - l1["edge"]) @ ant)
    assert 1.5 <= overbite <= 3.5, overbite
    assert 1.0 <= overjet <= 5.0, overjet
    assert 0.0 <= float((l6["edge"] - u6["edge"]) @ up) <= 3.0


def test_mouth_width_dial(tmp_path):
    plan = _plan(tmp_path)
    wide = Head(plan, {"sex": "F", "mouth_width": 1.1})
    m = H._mouth(wide.ctx)
    assert float(m["W"]) == pytest.approx(float(m["icw"]) / 0.75 * 1.1, abs=1e-6)


def test_nose_projection_follows_rynn(head):
    lat, up, ant = head.frame()
    nz = H._nose(head.ctx)
    rhi, ss, ns = head.lm("nasal.rhinion"), head.lm("maxilla.subspinale"), head.lm("maxilla.nasospinale")
    n = head.lm("skull.nasion")
    Y = float(torch.sqrt(((rhi - ss) ** 2).sum()))
    X = float(torch.sqrt(((n - ns) ** 2).sum()))
    prn = nz["pronasale"]
    assert float((prn - ns) @ ant) == pytest.approx(0.83 * Y - 3.5, abs=1e-6)
    assert float((n - prn) @ up) == pytest.approx(0.9 * X - 2.0, abs=1e-6)
    assert abs(float(F.evaluate(head.outer, prn[None]))) < 1.5  # the skin passes through the pronasale


def test_ears_hang_on_porion(head):
    for side in ("L", "R"):
        v = head.vols[f"ear_{side}"]
        lat, _, _ = head.frame(side)
        po = head.lm("skull.porion", side)
        off = v.meta["meatus"] - po
        assert float(off @ lat) == pytest.approx(10.0, abs=1e-6)
        assert float(torch.sqrt((off * off).sum())) == pytest.approx(10.0, abs=1e-6)
        assert abs(float(F.evaluate(v.node, v.meta["meatus"][None]))) < 8.0
        assert v.meta["length_mm"] == pytest.approx(58.7 * float(head.res["stature_ratio"]), rel=1e-6)


def test_left_and_right_mirror(head):
    for a, b in (("eye_L", "eye_R"), ("ear_L", "ear_R")):
        ka = "centre" if "centre" in head.vols[a].meta else "meatus"
        assert torch.allclose(head.mirror(head.vols[a].meta[ka]), head.vols[b].meta[ka], atol=1e-6)
    for k in range(1, 8):
        tl, tr = H._tooth(head.ctx, "upper", k, "L"), H._tooth(head.ctx, "upper", k, "R")
        assert torch.allclose(head.mirror(tl["centre"]), tr["centre"], atol=1e-6)
    env = head.vols["face_envelope"].node
    pts = torch.stack([head.vols["eye_L"].meta["apex"], head.vols["lip_upper"].meta["cheilion_L"],
                       H._depth(head.ctx).skin("zygion_L"), H._depth(head.ctx).skin("gonion_L")])
    mir = torch.stack([head.mirror(p) for p in pts])
    assert torch.allclose(F.evaluate(env, pts), F.evaluate(env, mir), atol=1e-3)


def test_eyelids_leave_the_fissure_open_and_clear_the_globe(head):
    for side in ("L", "R"):
        e = H._eye(head.ctx, side)
        lids = H._lids(head.ctx, side)
        ant = e["ant"]
        ray = e["apex"][None] + torch.linspace(0.3, 4.0, 8, dtype=D)[:, None] * ant[None]
        assert bool((F.evaluate(lids["upper"], ray) > 0).all())
        assert bool((F.evaluate(lids["lower"], ray) > 0).all())
        assert bool((F.evaluate(head.outer, ray[2:]) > 0).all())  # open through the skin
        # the lids stay off the globe by the gap
        dirs = torch.nn.functional.normalize(torch.randn(600, 3, generator=torch.Generator().manual_seed(2), dtype=D), dim=1)
        dirs = dirs[(dirs @ ant) > 0.3]
        surf = F.project(e["body"], e["c"][None] + dirs * 12.0, iterations=6)
        for lid in (lids["upper"], lids["lower"]):
            assert float(F.evaluate(lid, surf).min()) > 0.5
        upper = head.vols[f"eyelid_{side}"]
        assert upper.meta["curves"]["fold"].shape == (11, 3)


def test_the_faired_face_keeps_every_ttable_depth(head):
    """Last in the module: the fairing (`Volume.finalize`) replaces the face's envelope with its faired surface in place, and
    the composed skin still sits within one sd of every T-Table row (the rows are held; the face between them relaxes)."""
    vol = head.vols["face_envelope"]
    vol.finalize()
    F.clear_bounds(head.soft)
    assert isinstance(vol.meta["solid"], F.Grid)
    test_depth_at_every_ttable_landmark_within_one_sd(head)
