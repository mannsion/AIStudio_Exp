"""The body's order: grow_body (the solve, the body's boundary fitted to the sculpt), grow_flesh reads its body.npz, and grow_skin goes over
all of it (the skin's base is the body's surface; it checks itself against the flesh). On a synthetic mold: the carrier with its skeleton found
by grow_skeleton, flesh made of boxes inside it."""

import json
import shutil

import numpy as np
import pytest

from anatomy.grow import carrier
from anatomy.grow import skin as solver
from anatomy.grow.cli import run
from anatomy.grow.fitting import skin_mesh
from anatomy.grow.meshio import Part, write_glb

CUBE = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])


def box(lo, hi):
    """A closed box with its faces turned out."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    x, y, z = ([lo[k], hi[k]] for k in range(3))
    v = np.array([[x[0], y[0], z[0]], [x[1], y[0], z[0]], [x[1], y[1], z[0]], [x[0], y[1], z[0]],
                  [x[0], y[0], z[1]], [x[1], y[0], z[1]], [x[1], y[1], z[1]], [x[0], y[1], z[1]]])
    f = CUBE.copy()
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    centre = v.mean(axis=0)
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3.0 - centre) < 0
    f[flip] = f[flip][:, ::-1]
    return v, f


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    fit = carrier.default_fit(1.6, "t")
    fit["phenotype"] = {**fit["phenotype"], "gender": 1.0}
    fit = carrier.place(fit)
    truth = carrier.pose(fit)
    V, F = skin_mesh(truth.vertices)
    src = tmp_path_factory.mktemp("mold")
    write_glb(src / "mold.glb", [Part("mold", V, F)])
    (src / "mold.json").write_text(json.dumps({"heightM": float(V[:, 1].max())}))
    skel = tmp_path_factory.mktemp("skel")
    run("grow_skeleton", src, skel, {"symmetric": True, "sex": "female"}, quiet=True)
    body_in = tmp_path_factory.mktemp("body_in")
    shutil.copyfile(src / "mold.glb", body_in / "mold.glb")
    for name in ("fit.json", "landmarks.json"):
        shutil.copyfile(skel / name, body_in / name)
    body = tmp_path_factory.mktemp("body")
    answer = run("grow_body", body_in, body, {"fairness": 0.5, "symmetry": 0.5, "detail": False, "colour": "teal"}, quiet=True)
    return body_in, body, answer


def test_the_body_writes_its_three_files_and_gates_the_surface(made):
    body_in, body, answer = made
    written = {p.name for p in body.iterdir() if p.is_file()} - {p.name for p in body_in.iterdir()}
    assert written == {"body.npz", "body.glb", "body.metrics.json"}, written  # no look.png: the flesh stage's is the one
    with np.load(body / "body.npz") as d:
        n = len(carrier.load().weights)
        assert d["vertices"].shape == (n, 3) and d["trust"].shape == (n,) and d["deviation"].shape == (n,) and d["prior"].shape == (n, 3)
        assert d["passes"].ndim == 2 and d["passes"].shape[1] == 6 and len(d["passes"]) >= solver.PASSES
        assert np.isfinite(d["vertices"]).all()
    gates = {g["id"]: g for g in json.loads((body / "body.metrics.json").read_text())["gates"]}
    assert {"deviation_mean", "deviation_p95", "roughness", "self_intersections", "flipped"} <= set(gates)
    for k in ("deviation_mean", "deviation_p95", "roughness", "flipped"):
        assert gates[k]["ok"], gates[k]  # a mold that is the carrier is met


def _flesh(folder, body_npz, push: float = 0.0):
    """Bones, muscles and the fat's inner boundary inside the body: boxes in the trunk (a muscle's front `push` metres past the skin), and
    the fat's boundary the body drawn 12 mm in."""
    c = carrier.load()
    V = np.load(body_npz)["vertices"]
    trunk = V[c.regions["torso"]]
    mid = trunk.mean(axis=0)
    half = 0.5 * (trunk.max(axis=0) - trunk.min(axis=0))
    lo_b, hi_b = mid - np.array([0.02, 0.15, 0.02]), mid + np.array([0.02, 0.15, 0.02])
    write_glb(folder / "bones.glb", [Part("spine", *box(lo_b, hi_b))])
    front = float(trunk[np.abs(trunk[:, 0] - mid[0]) < 0.03][:, 2].max())  # the trunk's front on the middle line
    lo_m = mid - np.array([0.06, 0.08, 0.04])
    hi_m = np.array([mid[0] + 0.06, mid[1] + 0.08, front - 0.02 + push])
    write_glb(folder / "muscles.glb", [Part("pectoral", *box(lo_m, hi_m))])
    faces = solver.skin_faces(c)
    n = solver.vertex_normals(V, faces)
    inner = V - 0.003 * n
    ids = np.unique(faces)
    remap = np.full(len(V), -1)
    remap[ids] = np.arange(len(ids))
    write_glb(folder / "fat.glb", [Part("fat", inner[ids], remap[faces])])


def _skin_in(made, tmp_path, push: float = 0.0, body_edit=None):
    body_in, body, _ = made
    src = tmp_path / "skin_in"
    src.mkdir(parents=True)
    for name in ("mold.glb", "fit.json", "landmarks.json"):
        shutil.copyfile(body_in / name, src / name)
    if body_edit is None:
        shutil.copyfile(body / "body.npz", src / "body.npz")
    else:
        with np.load(body / "body.npz") as d:
            np.savez(src / "body.npz", **body_edit({k: d[k] for k in d.files}))
    _flesh(src, body / "body.npz", push)
    return src


def test_the_skin_is_the_bodys_surface_with_the_flesh_checked_under_it(made, tmp_path):
    body_in, body, _ = made
    src = _skin_in(made, tmp_path)
    out = tmp_path / "skin"
    run("grow_skin", src, out, {"detail": False, "fairness": 0.1}, quiet=True)  # fairness is the body's: ignored
    with np.load(out / "skin.npz") as s, np.load(body / "body.npz") as b:
        assert np.array_equal(s["vertices"], b["vertices"]) and np.array_equal(s["prior"], b["prior"])  # one run: nothing solved twice
        assert np.array_equal(s["trust"], b["trust"]) and np.array_equal(s["deviation"], b["deviation"], equal_nan=True)
    for name in ("skin.glb", "skin.metrics.json", "look.png", "skin.deviation.glb", "skin.trust.glb"):
        assert (out / name).is_file(), name
    gates = {g["id"]: g for g in json.loads((out / "skin.metrics.json").read_text())["gates"]}
    assert {"cover_least", "cover_flesh_out", "cover_fat_out", "deviation_mean", "flipped", "self_intersections"} <= set(gates)
    for k in ("cover_least", "cover_flesh_out", "deviation_mean", "flipped"):
        assert gates[k]["ok"], gates[k]
    metrics = {m["id"]: m["value"] for m in json.loads((out / "skin.metrics.json").read_text())["metrics"]}
    assert metrics["cover_fat_out_share"] < 2.0  # (the boundary drawn 3 mm in folds through the thin plates, the ears)
    assert 3.0 < metrics["cover_least_mm"] and metrics["cover_median_mm"] > 8.0


def test_a_muscle_pushed_through_the_skin_fails_the_cover(made, tmp_path):
    src = _skin_in(made, tmp_path, push=0.06)
    out = tmp_path / "skin"
    run("grow_skin", src, out, {"detail": False}, quiet=True)
    gates = {g["id"]: g for g in json.loads((out / "skin.metrics.json").read_text())["gates"]}
    assert not gates["cover_flesh_out"]["ok"] or not gates["cover_least"]["ok"], (gates["cover_flesh_out"], gates["cover_least"])
    metrics = {m["id"]: m["value"] for m in json.loads((out / "skin.metrics.json").read_text())["metrics"]}
    assert metrics["cover_min_mm"] < 0.0 and metrics["cover_flesh_out_share"] > 0.0


def test_the_skin_refuses_a_body_from_other_inputs_and_missing_flesh(made, tmp_path):
    other = _skin_in(made, tmp_path / "other_case", body_edit=lambda d: {**d, "prior": d["prior"] + 0.002})
    with pytest.raises(Exception, match="not made from these inputs"):
        run("grow_skin", other, tmp_path / "o1", {"detail": False}, quiet=True)
    bare = _skin_in(made, tmp_path / "bare_case")
    (bare / "muscles.glb").unlink()
    with pytest.raises(Exception, match="muscles.glb"):
        run("grow_skin", bare, tmp_path / "o2", {"detail": False}, quiet=True)


def test_the_cover_is_the_distance_to_the_nearest_flesh_and_negative_where_it_stands_out():
    c = carrier.load()
    V = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    faces = solver.skin_faces(c)
    ids = c.regions["torso"]
    n = solver.vertex_normals(V, faces)
    # a closed body of its own: the skin drawn 20 mm in is the flesh, the skin 8 mm in is the fat's boundary
    used = np.unique(faces)
    remap = np.full(len(V), -1)
    remap[used] = np.arange(len(used))
    inner = lambda d: (V[used] - d * n[used], remap[faces])  # noqa: E731
    got = solver.tissue_cover(V, faces, ids, inner(0.020), inner(0.008))
    assert 17.0 < np.median(got["coverMm"]) < 23.0 and 5.0 < np.median(got["fatMm"]) < 11.0
    assert not got["coreOut"].any() and not got["fatOut"].any()
    out = solver.tissue_cover(V, faces, ids, inner(-0.010), inner(0.008))  # the flesh 10 mm outside the skin
    assert out["coreOut"].mean() > 0.9 and np.median(out["coverMm"]) < -5.0


# ---- the head's front proportions from the portrait (anatomy/grow/head_map.py) ----------------------------------------------------

PORTRAIT_TOP, PORTRAIT_HEIGHT, PORTRAIT_MID = 100.0, 1000.0, 1000.0  # the synthetic portrait's head: pixels


def _uv_to_px(uv):
    uv = np.asarray(uv, float)
    return np.stack([PORTRAIT_MID + uv[..., 0] * PORTRAIT_HEIGHT, PORTRAIT_TOP + uv[..., 1] * PORTRAIT_HEIGHT], axis=-1)


@pytest.fixture(scope="module")
def head_case():
    """The carrier's head, and a "design" of it drawn as a portrait: the same head with the face's features lowered and the middle widened
    by a smooth map (a known answer), as a bald head on a white background with its ears, a neck and its 68 points in pixels."""
    from PIL import Image, ImageDraw, ImageFilter

    from anatomy.grow import head_map as hm

    c = carrier.load()
    V0 = carrier.pose(carrier.place(carrier.default_fit(1.6, "t"))).vertices
    sets = hm.head_sets(c)
    top, chin, mid, height = hm.skin_frame(V0, c, sets)
    v = np.clip((top - V0[:, 1]) / height, 0.0, 1.0)
    bump = np.sin(np.pi * v)
    V1 = V0.copy()
    moved = sets["all"]
    V1[moved, 1] -= 0.04 * height * bump[moved]  # the features lower (the eyes by about 4 % of the head's height: still an adult's, which the map insists on)
    V1[moved, 0] = mid + (V0[moved, 0] - mid) * (1.0 + 0.1 * bump[moved])  # the middle wider
    drawn = hm.skin_side(V1, c, sets, (top, chin, mid, height))
    mask = Image.new("L", (2000, 1800), 0)
    draw = ImageDraw.Draw(mask)
    skin = 255
    outline = [tuple(p) for p in _uv_to_px(drawn.outline["l"])] + [tuple(p) for p in _uv_to_px(np.array([[0.0, 1.0]]))] \
        + [tuple(p) for p in _uv_to_px(drawn.outline["r"])[::-1]]
    draw.polygon(outline, fill=skin)
    draw.rectangle([tuple(_uv_to_px([-0.28, 0.9])), tuple(_uv_to_px([0.28, 1.6]))], fill=skin)
    faces = c.faces.astype(np.int64)
    for key in ("ear_l", "ear_r"):
        flag = np.zeros(len(V1), bool)
        flag[sets[key]] = True
        for tri in faces[flag[faces].all(axis=1)]:
            uv = np.stack([(V1[tri, 0] - mid) / height, (top - V1[tri, 1]) / height], axis=1)
            draw.polygon([tuple(p) for p in _uv_to_px(uv)], fill=skin)
    mask = mask.filter(ImageFilter.MaxFilter(11))  # (a few pixels wider joins an ear to its head)
    image = Image.composite(Image.new("RGB", mask.size, (222, 170, 140)), Image.new("RGB", mask.size, (255, 255, 255)), mask)
    points = {k: _uv_to_px(p) for k, p in drawn.named.items()}
    rows = np.linspace(0.45, 0.95, 8)
    for k, v_k in enumerate(rows):
        for jaw, side in ((k, "l"), (16 - k, "r")):
            u = np.interp(v_k, drawn.outline[side][:, 1], drawn.outline[side][:, 0])
            points[f"jaw_{jaw}"] = _uv_to_px([u, v_k])
    points["jaw_8"] = _uv_to_px([0.0, 1.0])
    return c, V0, V1, np.asarray(image, np.float32) / 255.0, points


def test_the_head_takes_the_portraits_proportions_with_no_fold(head_case):
    from anatomy.grow import head_map as hm

    c, V0, V1, rgb, points = head_case
    out, info = hm.fit(V0, c, rgb, points, True)
    assert info["applied"], info
    assert info["map"]["minDet"] >= hm.MIN_DET and not info["map"]["folds"]
    m = info["measures"]
    for key in ("brows", "eyes", "nose_base", "mouth"):  # the features: far off before, within 2 % of the head's height after
        v = m["v"][key]
        assert abs(v["before"] - v["portrait"]) > 0.02 and abs(v["after"] - v["portrait"]) < 0.02, (key, v)
    assert m["iou"]["after"] > m["iou"]["before"] and m["iou"]["after"] > 0.97
    faces = solver.skin_faces(c)
    contact = solver.contact_vertices(c)
    assert solver.flipped(out, V0, faces) < 12  # the few triangles about an ear's root the blend turns over (a thin ear's sheets) ...
    out, _ = solver.unfold(V0, out, faces, contact)  # ... are eased away, as the op does (its last word)
    assert solver.flipped(out, V0, faces) == 0 and solver.self_intersections(out, faces, V0, contact) == 0
    sets = hm.head_sets(c)
    before, after = hm.skin_frame(V0, c, sets), hm.skin_frame(out, c, sets)
    assert abs(before[0] - after[0]) < 5e-4 and abs(before[1] - after[1]) < 1.5e-3  # the head's top and chin (to a millimetre) stay where they were
    base = sets["neck"][V0[sets["neck"], 1] < V0[sets["neck"], 1].min() + 0.003]
    assert np.abs(out[base] - V0[base]).max() < 1e-4  # nothing moves at the neck's base
    rest = np.setdiff1d(np.arange(len(V0)), sets["all"])
    assert np.array_equal(out[rest], V0[rest])  # the body below the head is the same


def test_a_head_without_a_portrait_or_with_no_bald_face_in_it_is_left_as_it_is(head_case):
    from anatomy.grow import head_map as hm

    c, V0, _, rgb, points = head_case
    hairy = rgb.copy()
    hairy[int(PORTRAIT_TOP):int(PORTRAIT_TOP + 0.22 * PORTRAIT_HEIGHT), 800:1200] = 0.05  # the skull under dark hair: its outline is not the head's
    for picture, marks in ((None, None), (rgb, {}), (rgb, {k: p for k, p in points.items() if not k.startswith("jaw_")}),
                           (np.ones_like(rgb), points), (hairy, points)):
        out, info = hm.fit(V0, c, picture, marks, True)
        assert not info["applied"] and info["reason"]
        assert np.array_equal(out, V0) and out is not V0


def test_the_eyeballs_move_rigidly_and_the_ears_as_similarities(head_case):
    from scipy import spatial

    from anatomy.grow import head_map as hm

    c, V0, _, rgb, points = head_case
    out, info = hm.fit(V0, c, rgb, points, True)
    sets = hm.head_sets(c)

    def scales(ids):
        a, b = V0[ids[:60]], out[ids[:60]]
        d0 = np.linalg.norm(a[:, None] - a[None], axis=2)
        d1 = np.linalg.norm(b[:, None] - b[None], axis=2)
        k = d0 > 1e-4
        return d1[k] / d0[k]

    for side in ("l", "r"):
        ratio = scales(sets[f"eyeball_{side}"])
        assert ratio.std() < 1e-6 and abs(ratio.mean() - info[f"eyeball_{side}"]["radiusScale"]) < 1e-6  # never squashed
        assert 0.8 < ratio.mean() < 1.25
    faces = c.faces.astype(np.int64)
    for side, key in (("l", "ear_r"), ("r", "ear_l")):
        ear = sets[key]
        assert info[f"ear_{side}"]["similarity"]
        root = V0[ear][hm._rings(faces, ear, len(V0)) == 0]
        tip = ear[spatial.cKDTree(root).query(V0[ear])[0] > hm.EAR_BLEND]
        assert len(tip) > 20
        ratio = scales(tip)
        assert ratio.std() < 1e-6 and abs(ratio.mean() - info[f"ear_{side}"]["scale"]) < 1e-6  # one similarity beyond the root: never sheared


def test_the_map_reaches_its_targets_and_the_weight_fades_over_the_neck():
    from anatomy.grow import head_map as hm

    rng = np.random.default_rng(3)
    src = rng.uniform(-0.6, 0.6, (40, 2))
    dst = src + 0.04 * np.stack([np.sin(3 * src[:, 1]), np.cos(2 * src[:, 0])], axis=1)
    f = hm.Map(src, dst, 1e-6)
    assert np.abs(f(src) - dst).max() < 1e-3  # exact where it is not regularised
    grid = np.stack(np.meshgrid(np.linspace(-0.6, 0.6, 30), np.linspace(-0.6, 0.6, 30)), axis=-1).reshape(-1, 2)
    assert np.linalg.det(f.jacobian(grid)).min() > 0.5
    stiff = hm.Map(src, dst, 1.0)
    assert np.abs(stiff(src) - dst).max() > np.abs(f(src) - dst).max()  # a larger lambda reaches less
    y = np.array([1.6, 1.5, 1.45, 1.4, 1.3])
    w = hm.weight(y, 1.5, 1.4)
    assert w[0] == 1.0 and w[1] == 1.0 and w[3] == 0.0 and w[4] == 0.0 and 0.0 < w[2] < 1.0
    arc = hm._arc(np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), 5)
    assert np.allclose(arc, [[0, 0], [0, 0.5], [0, 1], [0.5, 1], [1, 1]])


def test_the_sculpt_carried_through_the_map_moves_as_the_skins_own_vertices_did(head_case):
    from anatomy.grow import head_map as hm

    c, V0, _, rgb, points = head_case
    out, info = hm.fit(V0, c, rgb, points, True)
    stored = hm.pack(info["record"])
    sets = hm.head_sets(c)
    ids = np.setdiff1d(sets["all"], np.concatenate([sets["eyeball_l"], sets["eyeball_r"]]))  # (the eyeballs are rigid with their lids, not carried by the map)
    carried = hm.carry(V0[ids], stored, c)
    assert np.abs(carried - out[ids]).max() < 1e-9  # the same map, the same relief scale, the same ear similarities
    far = V0[~np.isin(np.arange(len(V0)), sets["all"])][:200]  # the body, the arms, the legs: not carried
    assert np.array_equal(hm.carry(far, stored, c), far)
    assert set(stored) == {"headmap_src", "headmap_dst", "headmap_share", "headmap_before", "headmap_surface", "headmap_ids", "headmap_meta"}


def test_a_cone_ear_beside_a_good_one_is_measured_and_replaced_by_the_good_ear_mirrored(head_case):
    from anatomy.grow import head_map as hm

    c, V0, _, _, _ = head_case
    sets = hm.head_sets(c)
    assert hm.ear_form(V0, c, sets)["verdict"] is None  # the carrier's own ears are alike and good
    root = sets["ear_r"][hm._rings(c.faces.astype(np.int64), sets["ear_r"], len(V0)) == 0]

    def cone(V, key, sign):
        V = V.copy()
        side = np.abs(V[root if key == "ear_r" else sets["ear_l"][hm._rings(c.faces.astype(np.int64), sets["ear_l"], len(V)) == 0], 0]).mean()
        V[sets[key], 0] = sign * (side + (np.abs(V[sets[key], 0]) - side) * 3.0)  # stands three times as far off the head, to a point
        return V

    bad = cone(V0, "ear_r", -1.0)
    form = hm.ear_form(bad, c, sets)
    assert form["verdict"] == "ear_r" and form["ear_r"]["ratio"] < hm.EAR_CONE_D <= form["ear_l"]["ratio"]
    fixed = hm.mirror_ear(bad, c, sets, "ear_r")
    assert hm.ear_form(fixed, c, sets)["verdict"] is None
    mid = hm.skin_frame(V0, c, sets)[2]
    twin = V0[c.mirror[sets["ear_r"]]] * np.array([-1.0, 1.0, 1.0]) + np.array([2.0 * mid, 0.0, 0.0])
    tip = hm.spatial.cKDTree(bad[root]).query(bad[sets["ear_r"]])[0] > hm.EAR_BLEND
    assert np.abs((fixed[sets["ear_r"]] - twin)[tip] - (fixed[sets["ear_r"]] - twin)[tip].mean(axis=0)).max() < 1e-9  # the good ear's shape, set on the bad root
    assert np.array_equal(fixed[sets["ear_l"]], bad[sets["ear_l"]])  # the good ear is not touched
    both = cone(bad, "ear_l", 1.0)
    assert hm.ear_form(both, c, sets)["verdict"] == "both"  # both are left as they are: the caller says so


def _stretch(points, key, dy=0.0, sx=1.0):
    out = {k: np.array(p, float) for k, p in points.items()}
    for k, p in out.items():
        if k.startswith(key):
            p[1] += dy
            p[0] = PORTRAIT_MID + (p[0] - PORTRAIT_MID) * sx
    return out


def test_a_pale_skull_in_a_white_room_has_its_top_found_within_a_hundredth(head_case):
    from anatomy.grow import head_map as hm

    c, V0, _, rgb, points = head_case
    pale = rgb.copy()
    background = pale[2, 2].copy()
    skin = np.abs(pale - background).max(axis=2) > 0.05
    rows = np.arange(len(pale))[:, None]
    fade = np.clip(0.06 + 0.94 * (rows - PORTRAIT_TOP) / (0.18 * PORTRAIT_HEIGHT), 0.06, 1.0)  # the top fifth of the head lit to a hair from white
    pale = np.where(skin[..., None], background + (pale - background) * fade[..., None], pale)
    side = hm.portrait_side(pale, points)
    print("top by the matte", side.tops["matte"], "by the dome", side.tops["dome"], "chosen", side.top, "by", side.tops["method"])
    assert abs(side.top - PORTRAIT_TOP) < 0.01 * PORTRAIT_HEIGHT
    plain = hm.portrait_side(rgb, points)
    assert abs(plain.top - PORTRAIT_TOP) < 0.01 * PORTRAIT_HEIGHT and plain.tops["method"] == "matte"


def test_the_map_is_refused_for_each_reason_and_the_head_stays_as_solved(head_case):
    from anatomy.grow import head_map as hm

    c, V0, _, rgb, points = head_case
    refused = {}
    cases = {"no_portrait": (None, None), "face_points": (rgb, {k: p for k, p in points.items() if not k.startswith("nose_")}),
             "no_matte": (np.ones_like(rgb), points), "eye_span": (rgb, _stretch(_stretch(points, "left_eye_", sx=1.9), "right_eye_", sx=1.9)),
             "share_brows": (rgb, _stretch(points, "left_brow_", dy=0.12 * PORTRAIT_HEIGHT) | _stretch(points, "right_brow_", dy=0.12 * PORTRAIT_HEIGHT)),
             "top_unsure": (rgb, _stretch(points, "left_eye_", dy=0.3 * PORTRAIT_HEIGHT) | _stretch(points, "right_eye_", dy=0.3 * PORTRAIT_HEIGHT))}
    hairy = rgb.copy()
    hairy[int(PORTRAIT_TOP):int(PORTRAIT_TOP + 0.22 * PORTRAIT_HEIGHT), 800:1200] = 0.05
    cases["not_bald"] = (hairy, points)
    for code, (picture, marks) in cases.items():
        out, info = hm.fit(V0, c, picture, marks, True)
        refused[code] = info.get("code")
        assert not info["applied"] and np.array_equal(out, V0), code
    assert refused == {k: k for k in cases}, refused


def _outline(half):
    v = np.linspace(0.0, 0.97, 200)
    curve = np.stack([half(v), v], axis=1)
    return {"l": curve * np.array([-1.0, 1.0]), "r": curve}


def _side(half):
    from anatomy.grow import head_map as hm

    return hm.Side(0.0, 1.0, 0.0, 1.0, {}, _outline(half), {"l": None, "r": None}, np.zeros((1, 1), bool))


def test_the_guards_refuse_a_head_that_moves_too_far_or_a_skull_that_is_squeezed_to_a_cone_or_dented():
    from anatomy.grow import head_map as hm

    dome = lambda peak: (lambda v: 0.36 * np.sqrt(np.clip(1.0 - ((peak - v) / peak) ** 2, 0.0, 1.0)) * (v <= peak) + 0.36 * (v > peak) * np.clip(1.0 - (v - peak) * 0.8, 0.3, 1.0))
    cone = lambda v: 0.36 * np.minimum(v / 0.40, 1.0) * (v <= 0.40) + 0.36 * (v > 0.40) * np.clip(1.0 - (v - 0.4) * 0.8, 0.3, 1.0)
    pinched = lambda v: dome(0.35)(v) - 0.06 * np.exp(-((v - 0.16) / 0.04) ** 2)
    before = _side(dome(0.35))
    portrait = before
    assert hm.guards(before, _side(dome(0.36)), portrait, (133.0, 133.5)) is None  # (a small move is nothing)
    assert hm.guards(before, _side(dome(0.60)), portrait, (133.0, 133.5))[0] == "widest_moved"
    assert hm.guards(before, _side(dome(0.36)), portrait, (131.7, 138.0))[0] == "profile_moved"
    assert hm.guards(before, _side(cone), portrait, (133.0, 133.5))[0] == "skull_less_round"
    assert hm.guards(before, _side(pinched), portrait, (133.0, 133.5))[0] == "skull_dented"


def test_a_skull_the_matte_lost_is_completed_by_the_dome_when_its_pixels_show_it_and_not_when_they_do_not():
    from anatomy.grow import head_map as hm

    yy, xx = np.mgrid[0:1400, 0:2000]
    head = ((xx - 1000.0) / 330.0) ** 2 + ((yy - 560.0) / 460.0) ** 2 <= 1.0  # a dome whose top is row 100
    points = {"jaw_8": np.array([1000.0, 1100.0])}
    for k in range(6):
        points[f"right_eye_{k}"], points[f"left_eye_{k}"] = np.array([900.0, 600.0]), np.array([1100.0, 600.0])
    for k in range(5):
        points[f"right_brow_{k}"], points[f"left_brow_{k}"] = np.array([900.0, 480.0]), np.array([1100.0, 480.0])
    lost = head & (yy > 160)  # the matte ends sixty rows under the top
    faint = np.where(head & ~lost, 2.5, np.where(head, 12.0, 0.2)).astype(np.float32)  # the lost top still 2.5 from the ground; the ground 0.2
    found, tops = hm.portrait_top(lost, faint, points, 1000.0)
    assert tops["method"] == "dome" and tops["completed"] and abs(found - 100.0) < 0.01 * 1000.0, tops
    bare = np.where(head, 12.0, 0.2).astype(np.float32)
    bare[head & ~lost] = 0.3  # the same cut, the lost pixels the ground's own colour: nothing there to complete
    found, tops = hm.portrait_top(lost, bare, points, 1000.0)
    assert tops["method"] == "matte" and abs(found - 160.0) < 2.0 and tops["domeEvidence"] < hm.DOME_EVIDENCE
    assert abs(tops["dome"] - 100.0) < 15.0 and tops["range"][0] < 100.0 < tops["range"][1]  # (each method's row is reported)
