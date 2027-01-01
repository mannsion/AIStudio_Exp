"""Cranium: the skull record's craniometric dims and anchors, the vault grown from them (GOL, XCB, BBH, BNL, AUB and WFB
measured off the generated bones for both sexes), the Frankfurt plane, the vertex, the vault plates tiling the shell without
gaps or overlaps, left/right symmetry, the atlanto-occipital DOFs and the ossicles in the tympanic cavity, on a temporary
plan holding the cranium fragments and a stand-in atlas."""

import json
import shutil
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from anatomy.plan import bones, field as F  # noqa: E402
from anatomy.plan.resolve import resolve  # noqa: E402
from anatomy.plan.schema import PLANS, iter_measures, ledger, load_plan, measure_issues  # noqa: E402
from anatomy.plan.skeleton import anchor_local, build_skeleton  # noqa: E402

D = torch.float64
HUMAN = PLANS / "human"
VAULT = ["frontal", "parietal_L", "parietal_R", "temporal_L", "temporal_R", "occipital", "sphenoid"]
CRANIAL = VAULT + ["ethmoid", "malleus_L", "malleus_R", "incus_L", "incus_R", "stapes_L", "stapes_R"]
MIRROR = torch.tensor([-1.0, 1.0, 1.0], dtype=D)


def cranium_plan(folder):
    shutil.copy(HUMAN / "plan.json", folder / "plan.json")
    (folder / "dials").mkdir()
    shutil.copy(HUMAN / "dials" / "identity.json", folder / "dials" / "identity.json")
    for kind in ("bones", "joints"):
        (folder / kind).mkdir()
        shutil.copy(HUMAN / kind / "cranium.json", folder / kind / "cranium.json")
    (folder / "bones" / "atlas.json").write_text(json.dumps({"schema": "aistudio.bodyplan.bones/1", "records": [
        {"id": "c1", "class": "segment", "frame": "root", "anchors": {"occiput": {"pos": [0, "1500*closure.stature", 0]}}}]}))
    return load_plan(folder)


@pytest.fixture(scope="module", params=["F", "M"])
def head(request, tmp_path_factory):
    plan = cranium_plan(tmp_path_factory.mktemp(f"cranium_{request.param}"))
    res = resolve(plan, {"sex": request.param})
    sk = build_skeleton(plan, res)
    made = bones.make_bones(plan, res, sk, dtype=D)
    return SimpleNamespace(plan=plan, res=res, sk=sk, made=made, o=sk.rest["skull"][:3, 3])


def grid(xs, ys, zs):
    X, Y, Z = torch.meshgrid(xs, ys, zs, indexing="ij")
    return torch.stack([X, Y, Z], -1).reshape(-1, 3)


def ar(lo, hi, step):
    return torch.arange(float(lo), float(hi) + 1e-9, step, dtype=D)


def field(head, names, p, band=2.0):
    return torch.stack([F.evaluate(head.made[n].world, p, band) for n in names]).min(0).values


def anchor(head, name):
    return head.sk.anchor("skull", name, posed=False)[:3, 3]


def mark(head, ref):
    return head.sk.landmark(ref, posed=False)


def on_surface(head, names, p, tol=0.75):
    return abs(float(field(head, names, p[None], band=5.0)[0])) < tol


def test_skull_measures_are_well_formed_and_scaled(tmp_path):
    plan = cranium_plan(tmp_path)
    issues = [i for kind, base, name, m in iter_measures(plan) if base == "skull" for i in measure_issues(m, f"skull.{name}")]
    assert issues == []
    unverified = {r["field"] for r in ledger(plan) if r["id"] == "skull"}
    assert {"dims.BPL_raw", "dims.NPH_raw", "dims.PAC_raw", "dims.OCC_raw", "dims.robusticity", "dims.ancestry_x"} <= unverified
    assert "dims.GOL_raw" not in unverified
    f, m = resolve(plan, {"sex": "F"}), resolve(plan, {"sex": "M"})
    # the Thai sample's lengths scaled to the plan's ANSUR population (ancestry_z)
    assert f.f("skull.GOL") == pytest.approx(164.0 * f.f("skull.ancestry_z"))
    assert m.f("skull.GOL") == pytest.approx(172.6 * m.f("skull.ancestry_z"))
    # bony GOL = ANSUR head length (189.8 F / 199.5 M) less the T-Table glabella + opisthocranion soft tissue (11.5 mm)
    assert f.f("skull.GOL") == pytest.approx(189.8 - 11.5, abs=3.0)
    assert 178.0 <= f.f("skull.GOL") <= 184.0
    assert m.f("skull.GOL") == pytest.approx(199.5 - 11.5, abs=3.0)
    assert f.f("skull.ZYB") == pytest.approx(124.0, abs=1.5)  # bone; ANSUR's living 133.8 less ~5 mm of tissue per side
    assert f.f("skull.robusticity") == pytest.approx(0.25) and m.f("skull.robusticity") == pytest.approx(0.75)
    big = resolve(plan, {"sex": "M", "head_size": 1.08})
    assert big.f("skull.GOL") == pytest.approx(1.08 * m.f("skull.GOL"))
    for name in ("vertex", "nasion", "porion", "tmj_axis", "zygion"):
        a = anchor_local(plan, m, "skull", name)[:3, 3]
        b = anchor_local(plan, big, "skull", name)[:3, 3]
        assert torch.allclose(b, 1.08 * a, atol=1e-9)  # every skull length multiplies by dial.head_size
    assert set(plan.bones) >= set(CRANIAL) and plan.get("bones", "skull")["class"] == "segment"
    assert len([b for b, rec in plan.bones.items() if rec["class"] != "segment"]) == 14


def test_generated_landmarks_are_declared(head):
    for b in CRANIAL:
        rec = head.plan.get("bones", b)
        assert set(head.made[b].shape.landmarks) == set(rec["landmarks"]), b
    assert "skull" not in head.made


def test_vault_measures_match_the_dims(head):
    r = head.res.f
    o = head.o
    # GOL: farthest vault point from glabella in the midsagittal plane
    g = mark(head, "frontal.glabella")
    assert on_surface(head, ["frontal"], g)
    p = grid(ar(0, 0, 1.0), ar(-30, 175, 0.5), ar(-110, 135, 0.5)) + o
    inside = p[field(head, VAULT, p) < 0]
    gol = float(torch.linalg.norm(inside - g, dim=1).max())
    assert gol == pytest.approx(r("skull.GOL"), rel=0.02)
    # XCB: widest extent across the plane through euryon
    cz, cy = r("skull.env_cz"), r("skull.env_cy")
    p = grid(ar(-95, 95, 0.5), ar(cy - 30, cy + 30, 0.5), ar(cz, cz, 1.0)) + o
    inside = p[field(head, VAULT, p) < 0]
    xcb = float(inside[:, 0].max() - inside[:, 0].min())
    assert xcb == pytest.approx(r("skull.XCB"), rel=0.02)
    # landmark chords, each landmark on its bone's surface
    ba = mark(head, "occipital.basion_point")
    n = mark(head, "frontal.nasion_point")
    br = anchor(head, "bregma")
    assert on_surface(head, ["occipital"], ba) and on_surface(head, ["frontal"], n)
    assert on_surface(head, ["frontal", "parietal_L", "parietal_R"], br)
    assert float(torch.linalg.norm(br - ba)) == pytest.approx(r("skull.BBH"), rel=0.02)
    assert float(torch.linalg.norm(n - ba)) == pytest.approx(r("skull.BNL"), rel=0.02)
    au_l, au_r = mark(head, "temporal_L.auriculare"), mark(head, "temporal_R.auriculare")
    assert on_surface(head, ["temporal_L"], au_l) and on_surface(head, ["temporal_R"], au_r)
    assert float(torch.linalg.norm(au_l - au_r)) == pytest.approx(r("skull.AUB"), rel=0.02)
    ft = mark(head, "frontal.frontotemporale")
    ft_r = (ft - o) * MIRROR + o
    assert on_surface(head, ["frontal"], ft) and on_surface(head, ["frontal"], ft_r)
    assert float(torch.linalg.norm(ft - ft_r)) == pytest.approx(r("skull.WFB"), rel=0.02)
    for ref in ("occipital.opisthocranion_point", "temporal_L.porion_point", "occipital.opisthion", "occipital.condyle"):
        assert on_surface(head, [ref.split(".")[0]], mark(head, ref)), ref


def test_frankfurt_plane_is_level(head):
    assert torch.allclose(head.sk.rest["skull"][:3, :3], torch.eye(3, dtype=D), atol=1e-12)
    y = float(anchor(head, "porion")[1])
    assert float(anchor(head, "orbitale")[1]) == pytest.approx(y, abs=1e-9)
    for ref in ("temporal_L.porion_point", "temporal_R.porion_point"):
        assert float(mark(head, ref)[1]) == pytest.approx(y, abs=1e-9)


def test_vertex_is_the_highest_point_of_the_vault(head):
    v = anchor(head, "vertex")
    p = grid(ar(-12, 12, 0.5), ar(-6, 3, 0.25), ar(-20, 20, 0.5)) + v
    inside = p[field(head, CRANIAL, p) < 0]
    assert inside.shape[0] > 0
    assert float(inside[:, 1].max()) == pytest.approx(float(v[1]), abs=1.0)
    column = inside[((inside[:, 0] - v[0]).abs() <= 1.0) & ((inside[:, 2] - v[2]).abs() <= 1.0)]
    assert float(column[:, 1].max()) == pytest.approx(float(v[1]), abs=1.0)


def test_vault_plates_tile_the_shell(head):
    pieces = []
    for b in VAULT:
        piece = head.made[b].shape.meta["vault_piece"]
        pieces.append(F.Mirror(piece) if b.endswith("_R") else piece)
    shell = head.made["frontal"].shape.meta["vault_shell"]
    lo, hi = shell.bounds()
    torch.manual_seed(0)
    p = lo.to(D) + torch.rand(400_000, 3, dtype=D) * (hi - lo).to(D)
    p = p[F.evaluate(shell, p, 2.0) < -0.05]
    assert p.shape[0] > 10_000
    d = torch.stack([F.evaluate(piece, p, 2.0) for piece in pieces])
    assert float(d.min(0).values.max()) <= 0.55  # every shell point lies within half a 1 mm suture of a plate
    assert int(((d < -0.02).sum(0) > 1).sum()) == 0  # no point belongs to two plates
    assert bool(((d < 0).sum(1) > 100).all())  # every plate holds part of the shell


def test_left_and_right_are_mirrors(head):
    o = head.o
    torch.manual_seed(1)
    p = o + (torch.rand(6000, 3, dtype=D) - 0.5) * torch.tensor([180.0, 220.0, 230.0], dtype=D) + torch.tensor([0, 60.0, 15.0], dtype=D)
    q = (p - o) * MIRROR + o
    for left, right in [("parietal_L", "parietal_R"), ("temporal_L", "temporal_R"), ("malleus_L", "malleus_R"),
                        ("incus_L", "incus_R"), ("stapes_L", "stapes_R")]:
        a = F.evaluate(head.made[left].world, p)
        b = F.evaluate(head.made[right].world, q)
        assert torch.allclose(a, b, atol=1e-6), left
    for b in ("frontal", "occipital", "sphenoid", "ethmoid"):
        w = head.made[b].world
        assert torch.allclose(F.evaluate(w, p), F.evaluate(w, q), atol=1e-4), b
    for name in ("porion_point", "mastoid_tip", "auriculare"):
        assert torch.allclose((mark(head, f"temporal_L.{name}") - o) * MIRROR + o, mark(head, f"temporal_R.{name}"), atol=1e-9)


def test_the_head_nods_and_bends_on_the_atlas(head):
    j = head.plan.get("joints", "atlanto_occipital")
    assert [d["name"] for d in j["dofs"]] == ["flexion", "lateral"]
    nod = build_skeleton(head.plan, head.res, pose={"atlanto_occipital": {"flexion": 10}})
    assert float(nod.anchor("skull", "nasion")[1, 3]) < float(anchor(head, "nasion")[1]) - 5
    bend = build_skeleton(head.plan, head.res, pose={"atlanto_occipital": {"lateral": 10}})
    assert float(bend.anchor("skull", "vertex")[0, 3]) > float(anchor(head, "vertex")[0]) + 5  # toward the left


def test_ossicles_sit_in_the_tympanic_cavity(head):
    me = mark(head, "temporal_L.middle_ear")
    names = ["malleus_L", "incus_L", "stapes_L"]
    for b in names:
        for name in head.made[b].shape.landmarks:
            q = mark(head, f"{b}.{name}")
            assert float(torch.linalg.norm(q - me)) < 8.0
            assert float(F.evaluate(head.made["temporal_L"].world, q[None])[0]) > 0  # in the air of the cavity
    p = grid(ar(-6, 6, 0.15), ar(-6, 6, 0.15), ar(-7, 4, 0.15)) + me
    d = torch.stack([F.evaluate(head.made[b].world, p, 1.0) for b in names])
    assert bool(((d < 0).sum(1) > 0).all())
    assert int(((d < -0.02).sum(0) > 1).sum()) == 0  # the ossicles touch but never overlap
    inner = p[d.min(0).values < 0]
    assert float(F.evaluate(head.made["temporal_L"].world, inner, 1.0).min()) > -0.05  # nor do they enter the temporal
