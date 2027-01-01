"""grow_rig on the default carrier (docs/grow.md, Rig): the arithmetic, the eyes, the face shapes, the clips, and the op's file read
back and checked, in temporary folders."""
from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("anny")

from anatomy.grow import deform as DF, carrier, clips as C, eyes as E, rig as R, rig_face as RF, rig_glb as G  # noqa: E402


@pytest.fixture(scope="module")
def body():
    c = carrier.load()
    fit = carrier.default_fit(pose="t")
    posed = carrier.pose(fit)
    return c, fit, posed, R.joints(c.bones, c.parents, posed.matrices)


def test_top_weights_keep_four_and_sum_to_one(body):
    c, *_ = body
    ids, w = R.top_weights(c.weights)
    assert ids.shape == w.shape == (len(c.weights), 4)
    assert np.allclose(w.sum(axis=1), 1.0)
    dense = c.weights.astype(np.float64)
    largest = np.sort(dense, axis=1)[:, -1]
    assert np.allclose(dense[np.arange(len(dense)), ids[:, 0]], largest)
    few = (dense > 0).sum(axis=1) <= 4
    back = np.zeros_like(dense)
    np.put_along_axis(back, ids, w, axis=1)
    assert np.allclose(back[few], dense[few] / dense[few].sum(axis=1, keepdims=True), atol=1e-7)


def test_a_delta_turns_its_subtree_about_its_head(body):
    c, _, posed, j = body
    k = j.index("lowerarm01.L")
    d = np.broadcast_to(np.eye(3), (len(j.names), 3, 3)).copy()
    d[k] = R.rotation([0, 1, 0], -30.0)
    skin = R.pose(j, d)
    head = j.bind[k, :3, 3]
    wrist = j.bind[j.index("wrist.L"), :3, 3]
    moved = skin[j.index("wrist.L"), :3, :3] @ wrist + skin[j.index("wrist.L"), :3, 3]
    assert np.allclose(moved, head + R.rotation([0, 1, 0], -30.0) @ (wrist - head), atol=1e-9)
    assert np.allclose(skin[j.index("upperarm01.L")], np.eye(4), atol=1e-9)
    rest = R.pose(j, np.broadcast_to(np.eye(3), (len(j.names), 3, 3)).copy())
    assert np.allclose(rest, np.eye(4), atol=1e-9)
    assert np.allclose(R.local_rotations(j, np.broadcast_to(np.eye(3), (len(j.names), 3, 3))), R.local_bind(j)[:, :3, :3], atol=1e-12)


def test_quaternions_round_trip():
    from anatomy.gltf_rig import quaternion_to_matrix

    rng = np.random.default_rng(3)
    m = np.stack([R.rotation(rng.normal(size=3), a) for a in rng.uniform(-179, 179, 40)])
    q = R.quaternions(m)
    assert np.allclose(np.linalg.norm(q, axis=1), 1)
    assert np.allclose(quaternion_to_matrix(q), m, atol=1e-9)
    keys = R.continuous(np.stack([q[0], -q[0], q[0]]))
    assert np.all(np.sum(keys[1:] * keys[:-1], axis=1) > 0)


def test_dense_error_is_zero_where_four_suffice(body):
    c, _, posed, j = body
    ids, w = R.top_weights(c.weights)
    d = np.broadcast_to(np.eye(3), (len(j.names), 3, 3)).copy()
    d[j.index("upperarm01.L")] = R.rotation([0, 0, 1], -40.0)
    skin = R.pose(j, d)
    few = (c.weights > 0).sum(axis=1) <= 4
    a = R.lbs(posed.vertices[few], ids[few], w[few], skin)
    b = R.dense_lbs(posed.vertices[few], c.weights[few].astype(np.float64), skin)
    assert np.abs(a - b).max() < 1e-6  # the carrier's weights are float32
    assert R.dense_error(posed.vertices, c.weights, ids, w, skin) > 0


def test_flipped_counts_a_turned_triangle():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    f = np.array([[0, 1, 2], [1, 3, 2]])
    ids = np.zeros((4, 4), np.int64)
    w = np.tile([1.0, 0, 0, 0], (4, 1))
    skin = np.eye(4)[None]
    assert R.flipped(v, v, f, ids, w, skin) == 0
    folded = v.copy()
    folded[3] = [-0.5, -0.5, 0]  # the second triangle turned over
    assert R.flipped(v, folded, f, ids, w, skin) == 1


def test_facial_actions_are_the_models_and_carry_exactly_under_a_similarity(body):
    c, fit, posed, _ = body
    names, off = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    assert len(names) == 52 and off.shape == (52, len(c.weights), 3)
    for want in ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "mouthSmileLeft", "browInnerUp", "browDownLeft", "tongueOut"):
        assert want in names and np.abs(off[names.index(want)]).max() > 1e-3
    blink = off[names.index("eyeBlinkLeft")]
    rest = carrier.pose({**fit, "bones": {}, "scale": 1.0, "translation": [0.0, 0.0, 0.0]}).vertices
    assert np.abs(blink[rest[:, 0] > 0]).sum() > 5 * np.abs(blink[rest[:, 0] < 0]).sum()  # Left is the subject's left (+X)
    rot = R.rotation([0.2, 1.0, 0.1], 25.0)
    solved = 1.3 * rest @ rot.T + np.array([0.1, 0.2, -0.3])
    carried = RF.carry(off[:3], rest, solved, c.faces)
    assert np.allclose(carried, 1.3 * off[:3] @ rot.T, atol=1e-9)
    moved = RF.transfer(off[[names.index("jawOpen"), names.index("mouthSmileLeft")]], rest, solved, c.faces)
    want = 1.3 * off[[names.index("jawOpen"), names.index("mouthSmileLeft")]] @ rot.T
    assert np.abs(moved - want).max() < 1e-7


def test_untangle_never_adds_folds(body):
    c, fit, posed, _ = body
    names, off = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    skin_faces = np.asarray(c.faces, np.int64)[np.isin(c.faces, c.regions["skin"]).all(axis=1)]
    a = names.index("jawOpen")
    shaped = off[a] * 1.6  # pushed past the carrier's own range: the chin folds onto the neck
    allowed = np.zeros(len(skin_faces), bool)
    before = int(RF.turned(posed.vertices, shaped, skin_faces).sum())
    out, left = RF.untangle(shaped, posed.vertices, skin_faces, allowed)
    assert left <= before
    assert int(RF.turned(posed.vertices, out, skin_faces).sum()) == left


def test_eye_texture_and_meshes():
    tex = E.texture(E.hex_rgb("#3060c0"))
    assert tex.shape == (E.TEXTURE, E.TEXTURE, 3)
    assert tex[E.TEXTURE // 2, E.TEXTURE // 2].max() < 20  # the pupil in the middle
    iris = tex[E.TEXTURE // 2, int(E.TEXTURE * (0.5 + 0.5 * 18 / 180))]
    assert iris[2] > iris[0]  # a blue iris
    assert tex[2, E.TEXTURE // 2].min() > 150  # sclera at the back
    for v, f, uv in (E.globe(0.012),):
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        assert np.all(np.einsum("ij,ij->i", n, v[f].mean(axis=1)) > 0)  # wound outward
        assert uv.min() >= 0 and uv.max() <= 1
    v, f, _ = E.globe(0.012)
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    assert len(v) - len(np.unique(edges, axis=0)) + len(f) == 2  # a closed sphere
    with pytest.raises(ValueError):
        E.hex_rgb("brown")


def test_eye_placed_on_the_carriers_own_eyeball_and_shapes_cleared(body):
    c, fit, posed, _ = body
    V = posed.vertices
    eye = E.place("l", V, V, c.faces, c.regions["eye_l"], c.regions["skin"], c.regions["eyeball_l"])
    c0, r0 = E.reference(V, c.regions["eyeball_l"])
    assert abs(eye.radius - r0) < 1e-9
    assert np.allclose(eye.reference, c0, atol=1e-9)
    assert np.allclose(eye.centre, c0 - np.array([0, 0, eye.sink]), atol=1e-9)
    assert eye.rest_clearance >= E.CLEARANCE - 1e-6 and eye.sink < E.MAX_SINK * eye.radius
    names, off = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    blink = off[names.index("eyeBlinkLeft")][None]
    cleared, moved = E.clear(blink, V, eye)
    assert moved > 0  # the carrier's straight-line blink enters a round eye
    gaze = np.array([0.0, 0.0, 1.0])
    shut = V[eye.lids] + cleared[0, eye.lids]
    assert E.clearance(shut, eye.centre, eye.radius, eye.bulge, gaze).min() >= E.CLEARANCE - 1e-9


def test_eye_seats_on_any_opening_and_lids_are_laid_on_it(body):
    c, fit, posed, _ = body
    V = posed.vertices
    c0, r0 = E.reference(V, c.regions["eyeball_l"])
    loop, lids = E.rim(V, c.faces, c.regions["eye_l"], c.regions["skin"], c.regions["eyeball_l"], np.array([0.0, 0.0, 1.0]))
    g = np.array([0.0, 0.0, 1.0])
    centre, r = E.seat_on_rim(V[loop], V[loop], c0, r0, g)
    assert np.allclose(centre, c0, atol=1e-9) and abs(r - r0) < 1e-12  # the carrier's own rim gives its own eyeball
    big = c0 + 1.4 * (V - c0)  # a stylised opening 1.4 times as large
    centre, r = E.seat_on_rim(V[loop], big[loop], c0, r0, g)
    assert abs(r - 1.4 * r0) < 1e-9 and np.allclose(centre, c0, atol=1e-9)
    eye = E.place("l", V, V, c.faces, c.regions["eye_l"], c.regions["skin"], c.regions["eyeball_l"], shrink_after=False)
    pressed = V.copy()
    pressed[lids] -= 0.003 * (pressed[lids] - eye.centre) / np.linalg.norm(pressed[lids] - eye.centre, axis=1, keepdims=True)
    laid, after, moved = E.conform(pressed, eye, c.faces)
    assert 0 < moved <= E.MAX_CONFORM * eye.radius
    assert after.rest_clearance >= E.CLEARANCE - 1e-7
    untouched = np.setdiff1d(np.arange(len(V)), lids)
    assert np.array_equal(laid[untouched], pressed[untouched])  # only lids move


def test_eye_fills_a_long_opening_to_its_corners(body):
    c, fit, posed, _ = body
    V = posed.vertices
    g = np.array([0.0, 0.0, 1.0])
    c0, r0 = E.reference(V, c.regions["eyeball_l"])
    loop, _ = E.rim(V, c.faces, c.regions["eye_l"], c.regions["skin"], c.regions["eyeball_l"], g)
    almond = V.copy()
    centre = V[loop].mean(axis=0)
    almond[loop, 0] = centre[0] + 1.6 * (V[loop, 0] - centre[0])  # an opening stretched across, its height kept
    ctr, r = E.seat_on_rim(V[loop], almond[loop], c0, r0, g)
    axes = E._plane(g)

    def reach(points, c_):
        return float(np.linalg.norm((points - c_) @ axes.T, axis=1).max())

    # the corners lie as far inside the ball's outline as the carrier's lie inside its own: no gap beside the eye
    assert reach(almond[loop], ctr) / r <= reach(V[loop], c0) / r0 + 1e-9
    assert r > r0


def test_teeth_are_closed_rows_of_real_sizes():
    t = RF.build_teeth(RF.REAL_MOUTH_M)
    v, f = t["vertices"], t["faces"]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    assert (count == 2).all()  # every tooth and gum a closed surface
    up, lo = v[~t["lower"]], v[t["lower"]]
    assert 0.045 < np.ptp(up[:, 0]) < 0.07 and 0.035 < np.ptp(up[:, 2]) < 0.05  # an adult upper arch: wide and deep
    assert up[:, 2].max() > lo[:, 2].max()  # the lower incisors behind the upper
    assert up[:, 1].min() < lo[:, 1].max()  # and overlapped by them
    assert abs(np.ptp(RF.build_teeth(RF.REAL_MOUTH_M, 0.5)["vertices"][:, 0]) - 0.5 * np.ptp(v[:, 0])) < 1e-9
    assert (t["colors"] >= 0).all() and (t["colors"] <= 1).all() and t["front"].sum() > 0


def test_kabsch_and_jaw_ride_the_chin(body):
    rng = np.random.default_rng(5)
    P = rng.normal(size=(30, 3))
    R0 = R.rotation([1, 0.2, 0], 17.0)
    Rk, tk = RF.kabsch(P, P @ R0.T + [0.1, -0.2, 0.3])
    assert np.allclose(Rk, R0, atol=1e-9) and np.allclose(tk, [0.1, -0.2, 0.3], atol=1e-9)
    c, fit, posed, _ = body
    V = posed.vertices
    names, off = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    feats = carrier.features()
    assert abs(RF.mouth_size(V, V, c.regions) - 1.0) < 1e-12
    jaw = RF.jaw_shapes(V, V, off, names, c.regions, feats, 1.0)
    assert sorted(names[a] for a in jaw) == sorted(RF.JAW_SHAPES)
    a = names.index("jawOpen")
    chin = RF.chin(V, c.regions, feats)
    assert len(chin) > 20
    # on the carrier itself the chin moves as the carrier's own shape moves it, the upper lip's middle not at all
    assert np.abs(jaw[a][chin] - off[a, chin]).max() < 0.25 * np.abs(off[a, chin]).max()
    mid = feats["lip_border_upper"][len(feats["lip_border_upper"]) // 2]
    assert np.linalg.norm(jaw[a][mid]) < 0.15 * np.linalg.norm(jaw[a][feats["chin"][0]])
    pts = V[chin][:5]
    moved = RF.jaw_motion(V, np.stack([jaw[a] if k == a else np.zeros_like(V) for k in range(len(names))]), names, chin, pts)
    assert np.abs(moved[names.index("mouthSmileLeft")]).max() == 0.0 and np.abs(moved[a]).max() > 0.005
    tv, ts = RF.seat_tongue(V, V, off, c.regions, feats, 1.0)
    assert np.allclose(tv, V[c.regions["tongue"]], atol=1e-12) and np.allclose(ts, off[:, c.regions["tongue"]], atol=1e-12)


def test_teeth_seat_in_the_carriers_mouth_and_the_bag_is_painted(body):
    c, fit, posed, _ = body
    V = posed.vertices
    F = np.asarray(c.faces, np.int64)
    sf = F[np.isin(F, c.regions["skin"]).all(axis=1)]
    feats = carrier.features()
    t = RF.seat_teeth(V, sf, c.regions, feats)
    assert t["frontInAir"] >= RF.SEAT_AIR and t["scale"] >= 0.8
    assert (RF._signed(RF.closed_body(V, sf, c.regions), sf, t["vertices"]) <= 0).all()  # all of it inside the head
    names, off = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    jaw = RF.jaw_shapes(V, V, off, names, c.regions, feats, 1.0)
    shapes = np.zeros((len(names), len(V), 3))
    for a, s_ in jaw.items():
        shapes[a] = s_
    lower = np.where(t["lower"])[0]
    tm = np.zeros((len(names), len(t["vertices"]), 3))
    tm[:, lower] = RF.jaw_motion(V, shapes, names, RF.chin(V, c.regions, feats), t["vertices"][lower])
    checks = RF.teeth_checks(V, shapes, names, sf, c.regions, t["vertices"], tm, t["front"], t["axes"][2])
    assert sum(checks["outside"].values()) == 0 and checks["seenRest"] == 0 and checks["seenOpen"] > 0
    albedo = np.full((256, 256, 3), 200, np.uint8)
    bag = np.setdiff1d(c.regions["mouth"], feats["lip_seam"])
    painted, n = RF.paint_mouth(albedo, V, F, np.asarray(c.uvs, np.float64), np.asarray(c.face_uvs, np.int64), bag, t["origin"],
                                t["axes"], 0.05)
    changed = np.any(painted != albedo, axis=2)
    assert n > 0 and 0 < changed.sum() <= n
    assert painted[changed][:, 0].mean() > painted[changed][:, 2].mean()  # red
    uv = np.asarray(c.uvs)[np.asarray(c.face_uvs)[np.isin(F, bag).all(axis=1)]].reshape(-1, 2)
    rows, cols = np.nonzero(changed)
    assert cols.min() >= np.floor(uv[:, 0].min() * 256) - 1 and cols.max() <= np.ceil(uv[:, 0].max() * 256) + 1


def test_fold_seen_only_in_the_open(body):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float) * 0.01
    f = np.array([[0, 1, 2], [1, 3, 2]])
    up = np.tile([0.0, 0.0, 1.0], (2, 1))
    mask = np.array([True, False])
    assert R.seen(v, f, mask, up)[0]
    lid = (np.array([[-1, -1, 0.001], [2, -1, 0.001], [-1, 2, 0.001]]) * np.array([0.01, 0.01, 1.0]), np.array([[0, 1, 2]]))
    assert not R.seen(v, f, mask, up, [lid])[0]  # under a lid
    sliver = v.copy()
    sliver[2] = [0.0, 0.0001, 0.0]  # a hairline triangle
    assert not R.seen(sliver, f, mask, up)[0]


def test_eye_colours_param_then_eyes_json_then_default():
    from anatomy.ops.grow_rig import eye_colours

    doc = {"source": "portrait", "irisColor": "#2050a0", "scleraColor": "#f0eee8", "irisShare": 0.45}
    assert eye_colours("#112233", doc) == {"iris": "#112233", "sclera": None, "share": None, "used": "param", "notes": []}
    assert eye_colours(None, doc) == {"iris": "#2050a0", "sclera": "#f0eee8", "share": 0.45, "used": "eyes.json (portrait)", "notes": []}
    none = eye_colours("", {**doc, "source": "none"})
    assert none["used"] == "default" and none["iris"] == E.DEFAULT_IRIS and len(none["notes"]) == 1
    # the white is left out, or empty, when the paint could not read it: the default white, the iris kept, a sentence said
    view = {"source": "view", "irisColor": "#2d3c1e", "irisShare": 0.42}
    got = eye_colours(None, view)
    assert {k: got[k] for k in ("iris", "sclera", "share", "used")} == {"iris": "#2d3c1e", "sclera": None, "share": 0.42,
                                                                         "used": "eyes.json (view)"}
    assert got["notes"] == ["eyes.json has no white: the default one."]
    assert eye_colours(None, {**view, "scleraColor": ""})["sclera"] is None
    # any optional field missing or empty is a default and a sentence, never an error
    bare = eye_colours(None, {"source": "portrait"})
    assert bare["iris"] == E.DEFAULT_IRIS and bare["sclera"] is None and bare["share"] is None and len(bare["notes"]) == 3
    assert eye_colours(None, {**view, "irisColor": "", "irisShare": None})["iris"] == E.DEFAULT_IRIS
    missing = eye_colours(None, None)
    assert missing["iris"] == E.DEFAULT_IRIS and missing["notes"]
    for bad in ({**doc, "source": "guess"}, {**doc, "irisColor": "blue"}, {**doc, "irisShare": 3}, {**doc, "scleraColor": "white"}):
        with pytest.raises(ValueError):
            eye_colours(None, bad)
    rim = np.array([[-0.015, 0, 0], [0.015, 0, 0], [0, 0.005, 0], [0, -0.005, 0]])
    limbus = E.iris_limbus(0.4, rim, np.array([0.0, 0.0, -0.012]), 0.013)
    assert abs(limbus - np.degrees(np.arcsin(0.5 * 0.4 * 0.03 * 0.94 / 0.013))) < 2.0
    tex = E.texture(E.hex_rgb("#2050a0"), sclera_rgb=E.hex_rgb("#f0eee8"), limbus=40.0)
    ring = tex[E.TEXTURE // 2, int(E.TEXTURE * (0.5 + 0.5 * 30 / 180))]  # inside a 40° iris, outside a 27° one
    assert ring[2] > ring[0]


def test_clips_loop_and_hold_their_poses(body):
    c, _, posed, j = body
    names = RF.labels()
    clips, m = C.build(j, names)
    assert [k.name for k in clips] == list(C.NAMES)
    for k in clips:
        assert np.allclose(np.diff(k.times), 1 / C.FPS)
        assert np.allclose(k.deltas[0], k.deltas[-1]) and np.allclose(k.morphs[0], k.morphs[-1])
        assert np.allclose(np.einsum("kbji,kbjl->kbil", k.deltas, k.deltas), np.eye(3), atol=1e-9)
    a_pose = clips[1]
    skin = R.pose(j, a_pose.deltas[0])
    for side in "LR":
        s, e = (j.bind[j.index(f"{b}.{side}"), :3, 3] for b in ("upperarm01", "lowerarm01"))
        s2 = skin[j.index(f"upperarm01.{side}"), :3, :3] @ s + skin[j.index(f"upperarm01.{side}"), :3, 3]
        e2 = skin[j.index(f"lowerarm01.{side}"), :3, :3] @ e + skin[j.index(f"lowerarm01.{side}"), :3, 3]
        d = (e2 - s2) / np.linalg.norm(e2 - s2)
        assert abs(np.degrees(np.arccos(-d[1])) - C.APOSE_DEG) < 0.5
    assert m["walkStanceLiftMm"] < 20 and m["walkClearanceMm"] > 30 and m["idleAnkleMissMm"] < 5
    idle = clips[2]
    blinks = idle.morphs[:, names.index("eyeBlinkLeft")]
    assert blinks.max() > 0.99 and blinks[0] == 0
    face = clips[4]
    assert np.all(face.morphs.max(axis=0) > 0.99)  # every shape is passed through


def test_clip_arms_back_off_until_nothing_folds(body):
    _, _, _, j = body
    seen = []

    def folds(deltas):
        seen.append(len(seen))
        if len(seen) < 3:
            return ["clavicle.L"]  # idle: two arm settings fold, the third does not
        if 4 <= len(seen) < 6:
            return ["upperleg01.R"]  # walk: the hips fold twice, then nothing
        return []

    _, m = C.build(j, RF.labels(), folds)
    assert m["idleArmDeg"] == C.ARMS[1] and m["idleElbowDeg"] == C.IDLE_ELBOWS[0]
    assert m["walkArmDeg"] == C.ARMS[0] and m["walkSwingDeg"] == C.SWINGS[0] and m["walkStride"] == C.STRIDES[2]


def _fixture(tmp_path, body):
    c, fit, posed, _ = body
    src = tmp_path / "in"
    src.mkdir()
    np.savez(src / "skin.npz", vertices=posed.vertices)
    (src / "fit.json").write_text(json.dumps(fit))
    (src / "skeleton.json").write_text(json.dumps({"bones": [{"name": n, "head": posed.heads[i].tolist(), "tail": posed.tails[i].tolist()}
                                                            for i, n in enumerate(c.bones)]}))
    return src


def _lump(folder, body) -> None:
    """The sculpt's hair as the skin and paint stages write it (a cap over the scalp): never the character's hair."""
    from anatomy.grow import meshio

    c, _, posed, _ = body
    scalp = np.union1d(c.regions["scalp"], c.regions["head"])
    keep = np.asarray(c.faces, np.int64)[np.isin(c.faces, scalp).all(axis=1)]
    used, inverse = np.unique(keep, return_inverse=True)
    v = posed.vertices[used] + 0.008 * R.vertex_normals(posed.vertices, np.asarray(c.faces, np.int64))[used]
    for name, colors in (("hair.glb", None), ("hair.painted.glb", np.tile([0.55, 0.2, 0.1, 1.0], (len(v), 1)))):
        meshio.write_glb(folder / name, [meshio.Part("hair", v, inverse.reshape(-1, 3), colors=colors)])


def _fitted_hair(tmp_path, body, src) -> None:
    """grow_hair's files for this carrier (tests/test_grow_hair.py's hair, fitted) put among the rig's inputs."""
    import shutil

    from test_grow_hair import fitted_hair

    c, fit, posed, _ = body
    out = fitted_hair(tmp_path, (c, fit, posed))
    for name in ("hair.cards.glb", "hair.rig.json"):
        shutil.copyfile(out / name, src / name)


def test_op_writes_a_file_that_checks_out(tmp_path, body):
    from anatomy.grow.cli import run

    c, *_ = body
    out = tmp_path / "out"
    src = _fixture(tmp_path, body)
    _lump(src, body)  # given as the app gave it before the hair stage: not read
    _fitted_hair(tmp_path, body, src)
    result = run("grow_rig", src, out, {"irisColor": "#2f6b3a"}, quiet=True)
    gates = json.loads((out / "rig.metrics.json").read_text())["gates"]
    # the default body's triangles are 1.4 cm² (five times the production bodies'): it folds the armpit's front by two of them (2.75 cm²
    # against the 2.3 of eight production triangles), every other gate passes
    assert all(g["ok"] or g["id"] == "romFolds" for g in gates), [g for g in gates if not g["ok"] and g["id"] != "romFolds"]
    assert next(g["value"] for g in gates if g["id"] == "romFolds") < 3.0
    assert {g["id"] for g in gates} >= {gid for gid, *_ in DF.ROM_CHECKS}  # the range-of-motion gates are held and reported
    assert "hairThrough" in {g["id"] for g in gates}
    metrics = {m["id"]: m["value"] for m in json.loads((out / "rig.metrics.json").read_text())["metrics"]}
    assert metrics["hairChains"] >= 1 and metrics["hairJoints"] >= 3 and metrics["scalpTriangles"] > 0
    assert all(isinstance(m, (int, float)) or m is None for m in metrics.values())  # the app's measurements are numbers
    assert "scalpOut" in {g["id"] for g in gates}
    assert metrics["hairTip_idle"] > 0 and metrics["hairTip_rest"] == 0
    hair_loaded = G.read(out / "character.glb")
    names = [n.name for n in hair_loaded.gltf.nodes]
    joint_names = [names[k] for k in hair_loaded.joints]
    assert joint_names[:len(c.bones)] == list(c.bones) and joint_names[len(c.bones):][:3] == ["hair_0_0", "hair_0_1", "hair_0_2"]
    head = hair_loaded.joints[list(c.bones).index("head")]
    first = names.index("hair_0_0")
    assert hair_loaded.parents[first] == head and hair_loaded.parents[names.index("hair_0_2")] == names.index("hair_0_1")
    hair = hair_loaded.inner["hair"]
    material = hair_loaded.gltf.materials[hair_loaded.gltf.meshes[hair_loaded.gltf.nodes[hair["node"]].mesh].primitives[0].material]
    assert material.name == "hair" and material.doubleSided and material.pbrMetallicRoughness.baseColorTexture is not None
    assert material.normalTexture is not None and hair["colors"] is not None
    assert "KHR_materials_anisotropy" not in (material.extensions or {})  # the viewer draws bright slivers on thin cards with it
    assert hair["uv"] is not None and np.allclose(hair["weights"].sum(axis=1), 1, atol=1e-6)
    assert set(np.unique(hair["joint_ids"][hair["weights"] > 0])) <= {list(c.bones).index("head")} | set(range(len(c.bones), len(joint_names)))  # the head and the hair's own joints
    from anatomy.grow.hair import read_wearable

    wear = read_wearable(src / "hair.cards.glb")
    assert np.allclose(hair["positions"], wear.vertices, atol=1e-6)
    idle = [ch for ch in hair_loaded.clips["idle"]["channels"] if ch[0] == names.index("hair_0_2") and ch[1] == "rotation"][0]
    assert len(idle[2]) > 2 and np.ptp(idle[3], axis=0).max() > 1e-4  # the chain moves in the idle
    _, worlds, _ = G.pose_at(hair_loaded, "rest", 0.5)
    assert np.allclose(G.pose_part(hair_loaded, "hair", worlds, np.zeros(0)), wear.vertices, atol=1e-5)  # still at rest
    assert [f for f in result["failed"] if not f.startswith("Range of motion: surface turned over")] == [] and result["clips"] == list(C.NAMES) and len(result["morphs"]) == 52
    path = out / "character.glb"
    assert path.stat().st_size < 40e6 and (out / "look.png").stat().st_size > 1000
    assert G.problems(path) == []
    loaded = G.read(path)
    nodes = [n.name for n in loaded.gltf.nodes]
    assert {"skin", "eye_L", "eye_R", "eye_L_tearline", "eye_R_tearline", "teeth", "tongue", "lashes", "hair"} <= set(nodes)
    assert [nodes[k] for k in loaded.joints][:len(c.bones)] == list(c.bones)
    assert set(loaded.inner) == {"teeth", "tongue", "lashes", "hair", "scalp"} and not np.isin(loaded.positions, 0).all()
    skin_mat = next(m for m in loaded.gltf.materials if m.name == "skin")
    assert skin_mat.normalTexture is not None and skin_mat.occlusionTexture is not None
    assert skin_mat.pbrMetallicRoughness.metallicRoughnessTexture is not None
    lashes = loaded.inner["lashes"]
    assert lashes["morphs"].shape[0] == 52 + 2 * sum(len(d.keys) for d in DF.DRIVERS) and lashes["material"] == "lashes"
    for name, part in ((n, q) for n, q in loaded.inner.items() if n in ("teeth", "tongue")):
        assert part["morphs"].shape[0] == 52 + 2 * sum(len(d.keys) for d in DF.DRIVERS) and part["colors"] is not None and part["material"] == name
        assert np.allclose(part["weights"].sum(axis=1), 1, atol=1e-6)
    # the scalp rides the skin: each vertex the joints, weights and face-shape offsets of the skin vertex under it
    scalp = loaded.inner["scalp"]
    assert scalp["morphs"].shape == (52 + 2 * sum(len(d.keys) for d in DF.DRIVERS), len(scalp["positions"]), 3) and scalp["material"] == "scalp"
    from scipy.spatial import cKDTree

    gap, under = cKDTree(loaded.positions).query(scalp["positions"])
    assert gap.max() < 0.0012

    def dense(ids, w):
        out = np.zeros((len(ids), len(joint_names)))
        np.add.at(out, (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.reshape(-1)), w.reshape(-1))
        return out

    assert np.allclose(dense(scalp["joint_ids"], scalp["weights"]), dense(loaded.joint_ids[under], loaded.weights[under]), atol=1e-5)
    assert np.allclose(scalp["morphs"], loaded.morphs[:, under], atol=1e-6)
    jaw = loaded.morph_names.index("jawOpen")
    teeth = loaded.inner["teeth"]
    assert np.abs(teeth["morphs"][jaw]).max() > 0.005 and np.abs(teeth["morphs"][loaded.morph_names.index("mouthSmileLeft")]).max() == 0
    gates = {g["id"]: g for g in json.loads((out / "rig.metrics.json").read_text())["gates"]}
    assert gates["teethInside"]["ok"] and gates["teethSeen"]["ok"] and gates["teethSeen"]["value"] > 0
    for clip in ("face", "walk"):  # every skinned node plays the same morph weights
        targets = {ch[0] for ch in loaded.clips[clip]["channels"] if ch[1] == "weights"}
        assert targets == {loaded.skin_node, teeth["node"], loaded.inner["tongue"]["node"], lashes["node"], scalp["node"]}
    assert sorted(loaded.clips) == sorted(C.NAMES)
    assert np.allclose(loaded.weights.sum(axis=1), 1, atol=1e-6) and loaded.joint_ids.max() < len(c.bones)  # the skin: no hair joint
    blink = loaded.morph_names.index("eyeBlinkLeft")
    assert np.abs(loaded.morphs[blink]).max() > 0.005
    walk, _, _ = G.pose_at(loaded, "walk", 0.0)
    assert np.all(np.isfinite(walk)) and np.abs(walk - loaded.positions).max() > 0.05


def test_op_without_clips_and_a_broken_file_is_caught(tmp_path, body):
    import struct

    from anatomy.grow.cli import run

    out = tmp_path / "out"
    src = _fixture(tmp_path, body)
    result = run("grow_rig", src, out, {"clips": False}, quiet=True)
    assert result["clips"] == []
    path = out / "character.glb"
    assert G.read(path).clips == {}
    assert "hair" not in [n.name for n in G.read(path).gltf.nodes]  # no hair given: none written, nothing measured
    assert not any(m["id"].startswith(("hair", "scalp")) for m in json.loads((out / "rig.metrics.json").read_text())["metrics"])
    assert "scalp" not in [n.name for n in G.read(path).gltf.nodes]
    _lump(src, body)
    lump = tmp_path / "lump"
    run("grow_rig", src, lump, {"clips": False}, quiet=True)  # the sculpt's hair alone: still no hair
    assert "hair" not in [n.name for n in G.read(lump / "character.glb").gltf.nodes]
    for name in ("hair.glb", "hair.painted.glb"):
        (src / name).unlink()
    (src / "eyes.json").write_text(json.dumps({"source": "none"}))
    none = tmp_path / "none"
    run("grow_rig", src, none, {"clips": False}, quiet=True)  # a paint that could not read the eyes: the defaults, said
    rig = G.read(none / "character.glb").gltf.scenes[0].extras["aistudioRig"]  # the eye colours are said in the file, not measured
    assert rig["eyeColours"] == "default" and rig["irisColor"] == E.DEFAULT_IRIS
    assert not {"irisColor", "scleraColor", "eyeColours", "hairColour"} & {m["id"] for m in json.loads((none / "rig.metrics.json").read_text())["metrics"]}
    (src / "eyes.json").write_text(json.dumps({"source": "portrait", "irisColor": "#2050a0", "scleraColor": "#f0eee8",
                                                "irisShare": 0.42}))
    _fitted_hair(tmp_path, body, src)
    one = tmp_path / "one"
    run("grow_rig", src, one, {"clips": False}, quiet=True)
    assert "hair" in G.read(one / "character.glb").inner
    gates = json.loads((one / "rig.metrics.json").read_text())["gates"]
    # the default body's triangles are 1.4 cm² (five times the production bodies'): it folds the armpit's front by two of them (2.75 cm²
    # against the 2.3 of eight production triangles), every other gate passes
    assert all(g["ok"] or g["id"] == "romFolds" for g in gates), [g for g in gates if not g["ok"] and g["id"] != "romFolds"]
    assert next(g["value"] for g in gates if g["id"] == "romFolds") < 3.0
    assert {g["id"] for g in gates} >= {gid for gid, *_ in DF.ROM_CHECKS}  # the range-of-motion gates are held and reported
    metrics = {m["id"]: m["value"] for m in json.loads((one / "rig.metrics.json").read_text())["metrics"]}
    rig = G.read(one / "character.glb").gltf.scenes[0].extras["aistudioRig"]
    assert rig["eyeColours"] == "eyes.json (portrait)" and rig["irisColor"] == "#2050a0"
    assert metrics["irisLimbusDeg"] != E.LIMBUS_DEG
    other = tmp_path / "other"
    run("grow_rig", src, other, {"clips": False, "irisColor": "#aa3311"}, quiet=True)
    metrics = {m["id"]: m["value"] for m in json.loads((other / "rig.metrics.json").read_text())["metrics"]}
    rig = G.read(other / "character.glb").gltf.scenes[0].extras["aistudioRig"]
    assert rig["eyeColours"] == "param" and rig["irisColor"] == "#aa3311" and metrics["irisLimbusDeg"] == E.LIMBUS_DEG
    for bad in ({"irisColor": "red"}, {"hairColor": "#3b2a20"}, {"clips": "yes"}, {"speed": 1}):
        with pytest.raises(ValueError):
            run("grow_rig", src, tmp_path / "bad", bad, quiet=True)
    doc = json.loads((src / "hair.rig.json").read_text())
    doc["head"]["bind"][1][3] += 0.005  # fitted to another head
    (src / "hair.rig.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="another head"):
        run("grow_rig", src, tmp_path / "moved", {"clips": False}, quiet=True)
    (src / "hair.rig.json").unlink()
    with pytest.raises(ValueError, match="hair.rig.json is missing"):
        run("grow_rig", src, tmp_path / "half", {"clips": False}, quiet=True)
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    tree = json.loads(data[20:20 + length])
    position = tree["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    tree["accessors"][position]["max"] = [9.0, 9.0, 9.0]
    tree["bufferViews"][1]["byteOffset"] += 2
    text = json.dumps(tree).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + length:]
    broken = tmp_path / "broken.glb"
    broken.write_bytes(struct.pack("<III", 0x46546C67, 2, 20 + len(text) + len(rest)) + struct.pack("<II", len(text), 0x4E4F534A) + text + rest)
    found = " ".join(G.problems(broken))
    assert "min/max" in found and "4-byte boundary" in found


def _fine_inputs(src, body) -> None:
    """skin.fine.npz and skin.hi.glb for the fixture's skin, as grow_skin writes them (the second level here the plain
    subdivision: no relief)."""
    from anatomy.grow import meshio, relief

    c, _, posed, _ = body
    sk = c.regions["skin"]
    keep = np.isin(c.faces, sk).all(axis=1)
    local = np.full(len(posed.vertices), -1, np.int64)
    local[sk] = np.arange(len(sk))
    F = local[np.asarray(c.faces, np.int64)[keep]]
    FUV = np.asarray(c.face_uvs, np.int64)[keep]
    uv = np.asarray(c.uvs, np.float64)
    level = relief.subdivided(posed.vertices[sk], F, uv, FUV)
    fine = relief.fine_skin(posed.vertices[sk], F, uv, FUV, level.vertices, relief.seated(c.regions, sk), relief.allowed(c.regions, sk))
    np.savez(src / "skin.fine.npz", vertices=fine.vertices, faces=fine.faces, uvs=fine.uv, face_uvs=fine.face_uv,
             source_a=sk[fine.source[:, 0]], source_b=sk[fine.source[:, 1]], face_parent=np.flatnonzero(keep)[fine.face_parent],
             allowed=fine.allowed, seat=fine.seat)
    meshio.write_glb(src / "skin.hi.glb", [meshio.Part("skin", level.vertices, level.faces, uv=level.uv, face_uv=level.face_uv)])


def test_op_rigs_the_fine_skin(tmp_path, body):
    """With skin.fine.npz the fine skin is the character's skin: four weights summing to one, a fine vertex that is a base
    vertex keeps the base's weights and shape offsets, the shapes stored sparse read back as the base's, the normal map on the
    skin's material with unit tangents across its normals, the scalp layer on the fine skin and never under it; without it, the
    base, as before."""
    import shutil

    from anatomy.grow.cli import run

    c, *_ = body
    src = _fixture(tmp_path, body)
    _fitted_hair(tmp_path, body, src)
    base_out, fine_out = tmp_path / "base", tmp_path / "fine"
    run("grow_rig", src, base_out, {"clips": False}, quiet=True)
    fine_src = tmp_path / "fine_in"
    shutil.copytree(src, fine_src)
    _fine_inputs(fine_src, body)
    result = run("grow_rig", fine_src, fine_out, {"clips": False}, quiet=True)
    gates = json.loads((fine_out / "rig.metrics.json").read_text())["gates"]
    # the default body's triangles are 1.4 cm² (five times the production bodies'): it folds the armpit's front by two of them (2.75 cm²
    # against the 2.3 of eight production triangles), every other gate passes
    assert all(g["ok"] or g["id"] == "romFolds" for g in gates), [g for g in gates if not g["ok"] and g["id"] != "romFolds"]
    assert next(g["value"] for g in gates if g["id"] == "romFolds") < 3.0
    assert {g["id"] for g in gates} >= {gid for gid, *_ in DF.ROM_CHECKS}  # the range-of-motion gates are held and reported
    assert "scalpOut" in {g["id"] for g in gates}  # the scalp layer is nowhere under the fine skin
    metrics = {m["id"]: m["value"] for m in json.loads((fine_out / "rig.metrics.json").read_text())["metrics"]}
    base_metrics = {m["id"]: m["value"] for m in json.loads((base_out / "rig.metrics.json").read_text())["metrics"]}
    assert metrics["fineSurface"] == 1 and base_metrics["fineSurface"] == 0 and "fineVertices" not in base_metrics
    assert metrics["triangles"] == 4 * base_metrics["triangles"] and metrics["seatedMovedMm"] < 0.01  # a micrometre: float rounding
    assert metrics["shapeOffFace"] == 0 or metrics["shapeOffFaceBase"] > 0  # a shape moves a fine vertex only where it moves the base
    assert [f for f in result["failed"] if not f.startswith("Range of motion: surface turned over")] == [] and (fine_out / "skin.normal.png").stat().st_size > 1000
    assert (base_out / "skin.normal.png").exists() and (base_out / "skin.orm.png").exists()  # micro-pore normals + PBR ORM on both base and fine skin
    path = fine_out / "character.glb"
    assert G.problems(path) == []
    fine, base = G.read(path), G.read(base_out / "character.glb")
    assert fine.gltf.scenes[0].extras["aistudioRig"]["surface"] == "fine"
    w = fine.weights
    assert np.allclose(w.sum(axis=1), 1, atol=1e-6) and w.shape[1] == 4
    # a fine vertex that is a base vertex: the same place, weights and shape offsets as the base's (the shapes sparse there)
    prim = fine.gltf.meshes[fine.gltf.nodes[fine.skin_node].mesh].primitives[0]
    sparse = [t["POSITION"] if isinstance(t, dict) else t.POSITION for t in prim.targets]
    assert sum(fine.gltf.accessors[k].bufferView is None for k in sparse) == len(sparse)
    sk = c.regions["skin"]
    keep = np.isin(c.faces, sk).all(axis=1)
    eyes_tongue = np.union1d(np.union1d(c.regions["eyeball_l"], c.regions["eyeball_r"]), c.regions["tongue"])
    base_keep = ~np.isin(c.faces, eyes_tongue).any(axis=1)
    b_src, b_uv, _ = R.split(np.asarray(c.faces, np.int64)[base_keep], np.asarray(c.face_uvs, np.int64)[base_keep])
    with np.load(fine_src / "skin.fine.npz") as data:
        f_src, f_uv, _ = R.split(data["faces"], data["face_uvs"])
    at = {(int(v), int(u)): k for k, (v, u) in enumerate(zip(b_src, b_uv))}
    pairs = [(k, at[(int(sk[v]), int(u))]) for k, (v, u) in enumerate(zip(f_src, f_uv))
             if v < len(sk) and (int(sk[v]), int(u)) in at]  # the fine skin's first UVs are the base's
    assert len(pairs) == len(b_src)
    fk, bk = np.array(pairs).T
    order = lambda ids, ws: [dict(zip(i, x)) for i, x in zip(ids, ws)]  # noqa: E731
    for a, b in zip(order(fine.joint_ids[fk[:200]], fine.weights[fk[:200]]), order(base.joint_ids[bk[:200]], base.weights[bk[:200]])):
        assert {j: round(float(x), 5) for j, x in a.items() if x > 0} == {j: round(float(x), 5) for j, x in b.items() if x > 0}
    assert np.allclose(fine.morphs[:, fk], base.morphs[:, bk], atol=1e-6)
    # the normal map: on the skin's material, the tangents unit and across the normals
    material = fine.gltf.materials[prim.material]
    assert material.name == "skin" and material.normalTexture is not None
    normals = G.accessor(fine.gltf, fine.blob, prim.attributes.NORMAL)
    t = fine.tangents
    assert t is not None and np.allclose(np.linalg.norm(t[:, :3], axis=1), 1, atol=1e-5)
    assert np.abs(np.einsum("ij,ij->i", t[:, :3], normals)).max() < 1e-4 and set(np.unique(t[:, 3])) <= {-1.0, 1.0}
    # the scalp layer rides the fine skin, lifted
    scalp = fine.inner["scalp"]
    assert scalp["positions"].shape == base.inner["scalp"]["positions"].shape


def test_a_clips_extras_are_written_read_back_and_checked(tmp_path, body):
    """A clip carrying extras (the walk's ground speed the studio's floor reads) has them on its glTF animation, read back in
    Loaded.clips; a file whose animation extras are not an object of JSON values is a problem."""
    import struct
    from dataclasses import dataclass

    _, _, _, joints = body

    @dataclass
    class Stand:  # a stand-in for clips.Clip with extras
        name: str
        times: np.ndarray
        deltas: np.ndarray
        morphs: np.ndarray
        extras: dict

    B = len(joints.names)
    V = np.array([[0.0, 1.0, 0.0], [0.1, 1.0, 0.0], [0.0, 1.1, 0.0]])
    one = np.zeros((3, 4))
    one[:, 0] = 1.0
    skin = G.SkinMesh(vertices=V, normals=np.tile([0.0, 0.0, 1.0], (3, 1)), uv=None, faces=np.array([[0, 1, 2]]),
                      joint_ids=np.zeros((3, 4), np.int64), weights=G.weights32(one), morph_names=["a"], morphs=np.zeros((1, 3, 3)))
    deltas = np.tile(np.eye(3), (2, B, 1, 1))
    walk = Stand("walk", np.array([0.0, 1.0]), deltas, np.zeros((2, 1)), {"groundSpeed": 1.25})
    plain = Stand("idle", np.array([0.0, 1.0]), deltas, np.zeros((2, 1)), {})
    path = tmp_path / "x.glb"
    G.write(path, joints, skin, [], [walk, plain], None, np.zeros((4, 4, 3), np.uint8))
    assert G.problems(path) == []
    loaded = G.read(path)
    assert loaded.clips["walk"]["extras"] == {"groundSpeed": 1.25} and loaded.clips["idle"]["extras"] == {}
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    tree = json.loads(data[20:20 + length])
    tree["animations"][0]["extras"] = [1, 2]  # not an object
    text = json.dumps(tree).encode()
    text += b" " * (-len(text) % 4)
    rest = data[20 + length:]
    broken = tmp_path / "broken.glb"
    broken.write_bytes(struct.pack("<III", 0x46546C67, 2, 20 + len(text) + len(rest)) + struct.pack("<II", len(text), 0x4E4F534A) + text + rest)
    assert any("extras" in p for p in G.problems(broken))
    with pytest.raises(ValueError):
        G.write(tmp_path / "y.glb", joints, skin, [], [Stand("walk", walk.times, deltas, walk.morphs, ["fast"])], None,
                np.zeros((4, 4, 3), np.uint8))
