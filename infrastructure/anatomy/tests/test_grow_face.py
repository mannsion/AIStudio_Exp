"""The face against the pictures (anatomy/grow/face.py) and the carrier's face lines (carrier.features), on the fitted default
carrier seen by a synthetic front camera: its own points projected are the picture, so every answer is known."""

import numpy as np
import pytest

from anatomy.gpu import camera as cam
from anatomy.grow import carrier
from anatomy.grow import face as fc
from anatomy.grow import skin as solver


@pytest.fixture(scope="module")
def scene():
    c = carrier.load()
    prior = carrier.pose(carrier.default_fit(1.6, "t")).vertices
    feats = carrier.features()
    nose = prior[int(feats["nose_tip"][0])]
    camera = {"id": "front", "toWorld": cam.look_at(nose + np.array([0.0, 0.0, 1.5]), nose), "fovX": float(np.radians(20.0)),
              "width": 2048, "height": 2048}
    face = {"camera": camera, "alignment": {"dx": 3.0, "dy": -2.0, "scale": 1.01}}
    ctrl = fc.controls(prior)
    pixels = {n: fc.project(face, prior[[v]])[0] for n, v in ctrl.items()}
    return c, prior, feats, face, ctrl, pixels


def test_face_lines_are_where_a_face_has_them(scene):
    c, prior, feats, *_ = scene
    for name in ("lip_line_upper", "lip_line_lower", "lip_border_upper", "lip_border_lower", "brow_R", "brow_L", "nose_base"):
        x = prior[feats[name], 0]
        assert len(x) >= 5 and np.all(np.diff(x) >= -1e-9), name  # ordered across, the subject's right to left
    mid = lambda ids: prior[np.asarray(ids)[np.argmin(np.abs(prior[ids, 0]))], 1]  # noqa: E731
    assert mid(feats["lip_border_upper"]) > mid(feats["lip_line_upper"]) >= mid(feats["lip_line_lower"]) > mid(feats["lip_border_lower"])
    corners = prior[feats["mouth_corners"]]
    for line in ("lip_line_upper", "lip_line_lower"):
        ends = prior[feats[line][[0, -1]]]
        assert np.linalg.norm(ends[0] - corners[np.argmin(corners[:, 0])]) < 0.004
        assert np.linalg.norm(ends[1] - corners[np.argmax(corners[:, 0])]) < 0.004
    bridge = prior[feats["nose_bridge"]]
    assert np.all(np.diff(bridge[:, 1]) < 0) and feats["nose_bridge"][-1] == feats["nose_tip"][0]
    base = prior[feats["nose_base"]]
    assert abs(base[2, 0]) < 0.002 and base[0, 0] < -0.01 and base[4, 0] > 0.01 and base[:, 1].max() < bridge[-1, 1]
    for side in ("L", "R"):
        rim = prior[feats[f"eye_opening_{side}"]]
        brow = prior[feats[f"brow_{side}"]]
        assert brow[:, 1].min() > rim[:, 1].max() and np.ptp(brow[:, 0]) > np.ptp(rim[:, 0])
    assert np.isin(feats["nose_tip"], feats["nose"]).all() and len(feats["nose"]) > 50


def test_rays_undo_the_projection(scene):
    c, prior, feats, face, ctrl, pixels = scene
    P = prior[list(ctrl.values())[:10]]
    back = fc.at_depth(face, fc.project(face, P), P[:, 2])
    np.testing.assert_allclose(back, P, atol=1e-9)


def test_errors_are_nought_on_the_skins_own_points_and_see_a_moved_nose(scene):
    c, prior, feats, face, ctrl, pixels = scene
    faces = solver.skin_faces(c)
    fn = lambda P: fc.project(face, P)  # noqa: E731
    rays = lambda p: fc.rays(face, p)  # noqa: E731
    got = fc.errors(prior, faces, pixels, fn, rays, ctrl)
    assert got["median"] < 1e-6 and got["groups"]["nose"]["worst"] < 1e-6
    moved = prior.copy()
    moved[feats["nose_tip"]] += np.array([0.004, 0.0, 0.0])
    got = fc.errors(moved, faces, pixels, fn, rays, ctrl)
    assert got["groups"]["nose"]["worst"] > 3.0 and got["groups"]["eyes"]["worst"] < 1e-6


def test_the_jaw_is_measured_against_the_heads_outline(scene):
    c, prior, feats, face, ctrl, pixels = scene
    faces = solver.skin_faces(c)
    box = fc.face_box(pixels)
    q, vid = fc.contour(prior, faces, fc.head_ids(c), lambda p: fc.rays(face, p), box)
    assert len(q) > 100
    chin = fc.project(face, prior[[int(feats["chin"][0])]])[0]
    middle = q[np.abs(q[:, 0] - chin[0]) < 0.03 * fc.spacing(pixels)]
    low = middle[np.argmax(middle[:, 1])]  # on the middle line the lowest outline pixel is the chin seen over the neck
    assert np.linalg.norm(low - chin) < 0.2 * fc.spacing(pixels)  # the chin's front-bottom corner is a little above its outline
    vids, d = fc.jaw_pairs(prior, faces, lambda p: fc.rays(face, p), box, q[:5])
    assert np.all(d < 1.0)


def test_portrait_layout_is_registered_and_placed_by_the_view():
    """A portrait that is the view's points turned, scaled and moved, with its mouth drawn higher: its shapes come in, each
    feature placed where the view has it."""
    rng = np.random.default_rng(3)
    front = {n: rng.uniform(900, 1100, 2) for n in fc.NAMES}
    front["right_eye_0"], front["left_eye_3"] = np.array([950.0, 1000.0]), np.array([1050.0, 1000.0])
    a = np.radians(5.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    portrait = {n: 4.0 * R @ p + np.array([30.0, -50.0]) for n, p in front.items()}
    for n in portrait:
        if n.startswith("mouth_"):
            portrait[n] = portrait[n] + np.array([0.0, -40.0])
    out, info = fc.picture_points({"pixels": {k: list(v) for k, v in front.items()},
                                   "portrait": {"points": {k: list(v) for k, v in portrait.items()}}})
    assert info["portrait"] and info["registrationPct"] < 1e-6 and abs(info["scale"] - 0.25) < 1e-9
    for n in fc.NAMES:  # the jaw comes in moved as the mouth is (the view's chin was not given)
        np.testing.assert_allclose(out[n], front[n] + (0.25 * R.T @ np.array([0.0, 40.0]) if n.startswith("jaw_") else 0.0), atol=1e-6)


def test_mirror_names_pair_every_point():
    for n in fc.NAMES:
        m = fc.mirror_name(n)
        assert m in fc.NAMES and fc.mirror_name(m) == n
    assert fc.mirror_name("nose_3") == "nose_3" and fc.mirror_name("jaw_0") == "jaw_16"
    assert fc.mirror_name("right_eye_0") == "left_eye_3" and fc.mirror_name("mouth_outer_1") == "mouth_outer_5"


def test_the_warp_lands_its_targets_and_stays_on_the_head(scene):
    c, prior, feats, face, ctrl, pixels = scene
    targets = {v: prior[v] + np.array([0.0005 * prior[v, 0] / 0.02, 0.0015, 0.001]) for n, v in ctrl.items()
               if n.startswith(("nose_", "right_brow", "left_brow"))}
    warped, info = fc.warp(prior, targets, weight=100.0)
    assert info["used"] == len(targets)
    for v, t in targets.items():
        assert np.linalg.norm(warped[v] - t) < 0.0005
    far = np.unique(np.concatenate([c.regions[r] for r in ("arm_l", "leg_r", "foot_l")]))
    assert np.abs(warped[far] - prior[far]).max() == 0.0
    assert solver.flipped(warped, prior, solver.skin_faces(c)) == 0


def test_the_mouth_is_fitted_as_a_few_numbers(scene):
    """Twelve outer points with a ripple and a wavy inner line come out as a level line and two smooth lips."""
    c, prior, feats, face, ctrl, pixels = scene
    right, left = np.array([900.0, 1300.0]), np.array([1100.0, 1300.0])
    pts = dict(pixels)
    pts["right_eye_0"], pts["left_eye_3"] = np.array([850.0, 1000.0]), np.array([1150.0, 1000.0])
    for k, u in zip(range(12), np.cos(np.linspace(np.pi, -np.pi, 13))[:12]):
        w = 1.0 - u ** 2
        up = k <= 6
        ripple = 3.0 * (-1) ** k
        pts[f"mouth_outer_{k}"] = np.array([1000.0 + 100.0 * u, 1300.0 - (12.0 * w if up else -20.0 * w) + ripple * w])
    for k, u in zip(range(8), np.cos(np.linspace(np.pi, -np.pi, 9))[:8]):
        pts[f"mouth_inner_{k}"] = np.array([1000.0 + 100.0 * u, 1300.0 + 1.5 * (-1) ** k * (1.0 - u ** 2)])
    pts["mouth_outer_0"], pts["mouth_inner_0"], pts["mouth_outer_6"], pts["mouth_inner_4"] = right, right, left, left
    fit = fc.mouth_fit(pts)
    assert fit["bow"] == 0.0  # a wavy line within the noise is level
    assert abs(fit["upper"] - 12.0) < 2.0 and abs(fit["lower"] - 20.0) < 2.0
    np.testing.assert_allclose(fc.mouth_point(fit, np.array([-1.0, 1.0])), [right, left], atol=1e-6)


def test_lips_take_the_pictures_thickness_without_folding(scene):
    c, prior, feats, face, ctrl, pixels = scene
    thin = dict(pixels)
    line = 0.5 * (pixels["mouth_inner_2"] + pixels["mouth_inner_6"])
    for k in range(12):
        n = f"mouth_outer_{k}"
        thin[n] = line + np.array([pixels[n][0] - line[0], 0.5 * (pixels[n][1] - line[1])])
    out, scales = fc.shape_lips(prior, face, thin)
    assert 0.3 <= scales["upper"] < 0.8 and 0.3 <= scales["lower"] < 0.8 and abs(scales["across"] - 1.0) < 0.05
    upper = lambda V: V[ctrl["mouth_outer_3"], 1] - V[ctrl["mouth_inner_2"], 1]  # noqa: E731
    faces = solver.skin_faces(c)
    unfolded, _ = solver.unfold(prior, out, faces, solver.contact_vertices(c))
    assert solver.flipped(unfolded, prior, faces) == 0 and upper(unfolded) < 0.85 * upper(prior)


def _mouth_piece_faces(c):
    piece = fc.mouth_ids(c)
    faces = c.faces.astype(np.int64)
    return piece, faces[np.isin(faces, piece).all(axis=1)]


def test_the_mouth_is_seated_on_the_sculpt_as_one_piece(scene):
    c, prior, feats, face, ctrl, pixels = scene
    # a sculpt of a smaller face: the carrier's, 0.7 the size about the mouth, 6 mm higher and 8 mm farther back, and the
    # picture of its mouth
    back, up, size = 0.008, 0.006, 0.7
    skin = solver.skin_faces(c)
    corners = prior[feats["mouth_corners"]]
    centre = corners.mean(axis=0)
    sculpt = centre + size * (prior - centre) + np.array([0.0, up, -back])
    mold = solver.Mold(sculpt, skin)
    small = dict(pixels)
    for n, v in ctrl.items():
        if n.startswith("mouth_"):
            small[n] = fc.project(face, sculpt[[v]])[0]
    out, scales = fc.shape_lips(prior, face, small, True, mold)
    assert abs(scales["across"] - size) < 0.05 and scales["found"] >= 6
    assert 6.0 < scales["backMm"] < 10.0 and abs(scales["pitchDeg"]) < 4.0
    assert 0.9 < scales["upper"] < 1.1 and 0.9 < scales["lower"] < 1.1
    piece, piece_faces = _mouth_piece_faces(c)
    rest = np.setdiff1d(np.arange(len(prior)), piece)
    assert np.abs(out[rest] - prior[rest]).max() == 0.0, "only the mouth's own vertices move"
    assert solver.flipped(out, prior, piece_faces) == 0, "a similarity turns nothing over"
    placed = out[feats["mouth_corners"]]
    assert abs(np.linalg.norm(placed[0] - placed[1]) / np.linalg.norm(corners[0] - corners[1]) - size) < 0.05
    assert abs(placed[:, 1].mean() - (centre[1] + up)) < 0.002
    # the tongue and the bag came with the lips, in the one similarity
    for region in ("tongue", "mouth"):
        ids = c.regions[region]
        a, b = ids[np.argmin(prior[ids, 2])], ids[np.argmax(prior[ids, 2])]
        assert abs(np.linalg.norm(out[a] - out[b]) / np.linalg.norm(prior[a] - prior[b]) - scales["across"]) < 1e-6


def test_the_warp_carries_the_face_about_a_firm_mouth(scene):
    c, prior, feats, face, ctrl, pixels = scene
    piece, piece_faces = _mouth_piece_faces(c)
    centre = prior[feats["mouth_corners"]].mean(axis=0)
    placed = centre + 0.75 * (prior[piece] - centre) + np.array([0.0, 0.005, -0.004])
    index = np.full(len(prior), -1)
    index[c.regions["skin"]] = 1
    firm = {int(v): t for v, t in zip(piece, placed) if index[v] >= 0}
    brows = {v: prior[v] + np.array([0.0, 0.002, 0.0]) for n, v in ctrl.items() if "_brow_" in n}
    brows.update({v: prior[v] for n, v in ctrl.items() if n.startswith("nose_")})  # the nose keeps its place
    warped, info = fc.warp(prior, brows, firm=firm)
    assert info["used"] == len(brows)
    err = np.array([np.linalg.norm(warped[v] - t) for v, t in firm.items()])
    assert err.max() < 0.001, "the mouth is not bent by the points about it"
    warped[list(firm)] = np.array(list(firm.values()))
    assert solver.flipped(warped, prior, solver.skin_faces(c)) == 0
    nose = int(feats["nose_tip"][0])
    assert np.linalg.norm(warped[nose] - prior[nose]) < 0.002, "the nose does not ride with the mouth"


def test_the_jaws_points_hold_nothing_and_are_left_out_of_the_gated_numbers(scene):
    c, prior, feats, face, ctrl, pixels = scene
    held = [(v, pixels[n], 1.0) for n, v in list(ctrl.items())[:5]]
    assert len(fc.rows(face, held)(prior)) == 5 and fc.rows(face, [])(prior) == []
    faces = solver.skin_faces(c)
    jawed = dict(pixels)
    for k in range(17):  # a jaw traced along hair hanging beside the face: far inside the head's outline
        jawed[f"jaw_{k}"] = pixels["nose_0"] + np.array([float(k - 8) * 4.0, 120.0])
    got = fc.errors(prior, faces, jawed, lambda P: fc.project(face, P), lambda p: fc.rays(face, p), ctrl)
    assert got["median"] < 1e-6 and got["worst"] < 1e-6 and got["groups"]["jaw"]["worst"] > 5.0


def test_the_nose_is_aimed_at_the_molds_tip(scene):
    c, prior, feats, face, ctrl, pixels = scene
    tip = prior[int(feats["nose_tip"][0])] + np.array([0.0, -0.01, 0.015])  # a longer nose, standing farther out
    targets, scales = fc.nose_targets(prior, face, pixels, tip)
    np.testing.assert_allclose(targets[int(feats["nose_tip"][0])], tip, atol=1e-9)
    assert scales["down"] > 1.0 and scales["out"] > 1.0 and abs(scales["across"] - 1.0) < 0.02
    base = int(feats["nose_base"][2])
    np.testing.assert_allclose(targets[base][1:], prior[base][1:], atol=1e-12)  # the base keeps its place over the lip


def test_unfold_takes_back_a_fold(scene):
    c, prior, *_ = scene
    faces = solver.skin_faces(c)
    folded = prior.copy()
    tip = carrier.features()["nose_tip"][0]
    folded[tip] -= np.array([0.0, 0.0, 0.03])  # the nose's tip pushed through the face
    assert solver.flipped(folded, prior, faces) > 0
    out, eased = solver.unfold(prior, folded, faces)
    assert solver.flipped(out, prior, faces) == 0 and eased > 0


def test_unfold_eases_toward_the_surface_it_is_given(scene):
    c, prior, *_ = scene
    faces = solver.skin_faces(c)
    start = prior + np.array([0.0, 0.0, -0.01])  # the solve's own start: the fitted body with the face set back 10 mm
    folded = start.copy()
    tip = carrier.features()["nose_tip"][0]
    folded[tip] -= np.array([0.0, 0.0, 0.03])
    out, eased = solver.unfold(prior, folded, faces, toward=start)
    assert solver.flipped(out, prior, faces) == 0 and eased > 0
    assert np.abs(out - start).max() < 0.03 and np.abs((out - start)[:, :2]).max() < 1e-12
    moved = np.linalg.norm(out - folded, axis=1) > 1e-9
    assert np.all(np.abs(out[moved, 2] - start[moved, 2]) <= np.abs(folded[moved, 2] - start[moved, 2]) + 1e-12)
    assert np.abs(out[~moved] - folded[~moved]).max() == 0.0, "nothing is sent back to the fitted body"


def test_face_trust_is_none_at_the_edges_and_full_on_the_face(scene):
    c, prior, feats, *_ = scene
    w = solver.face_trust(c, prior)
    assert np.all(w[feats["eye_opening_L"]] == 0.0) and np.all(w[feats["lip_line_upper"]] == 0.0)
    lids = np.setdiff1d(c.regions["eye_l"], c.regions["eye_socket_l"])
    from scipy.spatial import cKDTree

    d, _ = cKDTree(prior[feats["eye_opening_L"]]).query(prior[lids])
    assert np.all(w[lids[d > solver.LID_TRUST[1]]] == 1.0)
    assert w[int(feats["chin"][0])] == 1.0


def test_far_targets_are_refused(scene):
    c, prior, feats, face, ctrl, pixels = scene
    near = {v: prior[v] + 0.005 for v in list(ctrl.values())[:8]}
    far, share, worst = fc.far_targets(prior, {**near, 7: prior[7] + np.array([0.0, 0.08, 0.0])}, 0.025)
    assert far == {7} and share == pytest.approx(1 / 9) and worst == pytest.approx(0.08)


def _eye_picture(width: float = 300.0, height: float = 120.0, iris: float = 50.0, socket: float = 0.0):
    """A drawn eye on skin (2048 px): a white almond `width` by `height` about (1000, 1000) with a dark iris, optionally a dark
    socket's shading of radius `socket` about it, and six detector points tracing a human eye about the iris (0.62 of the
    width, 0.6 of the height)."""
    img = np.empty((2048, 2048, 3))
    img[:] = np.array([0.85, 0.66, 0.58])
    yy, xx = np.mgrid[0:2048, 0:2048].astype(np.float64)
    if socket:
        shade = np.hypot(xx - 1000, (yy - 1000) * 2.4) < socket
        img[shade] = np.array([0.3, 0.24, 0.22])
    almond = ((xx - 1000) / (0.5 * width)) ** 2 + ((yy - 1000) / (0.5 * height)) ** 2 < 1.0
    img[almond] = np.array([0.92, 0.92, 0.9])
    img[np.hypot(xx - 1000, yy - 1000) < iris] = np.array([0.15, 0.1, 0.08])
    w, h = 0.35 * width, 0.3 * height
    pts = {"right_eye_0": (1000 - w, 1000), "right_eye_1": (1000 - w / 3, 1000 - h), "right_eye_2": (1000 + w / 3, 1000 - h),
           "right_eye_3": (1000 + w, 1000), "right_eye_4": (1000 + w / 3, 1000 + h), "right_eye_5": (1000 - w / 3, 1000 + h)}
    return img, {k: np.array(v, np.float64) for k, v in pts.items()}


def test_the_eyes_opening_is_measured_on_the_picture_not_taken_from_the_detector():
    img, pts = _eye_picture()
    got, info = fc.eye_opening(img, pts, "right")
    width = got["right_eye_3"][0] - got["right_eye_0"][0]
    assert abs(width - 300.0) < 12.0, f"the opening is {width:.0f} px across, not the drawn 300"
    height = 0.5 * ((got["right_eye_5"] - got["right_eye_1"])[1] + (got["right_eye_4"] - got["right_eye_2"])[1])
    assert 0.8 * 120.0 * np.sqrt(1 - (1 / 3) ** 2) < height < 1.05 * 120.0
    assert info["width"] > 1.35 and got["right_eye_0"][0] < got["right_eye_1"][0] < got["right_eye_2"][0] < got["right_eye_3"][0]
    assert fc.eye_opening(img, {}, "right") == (None, {})


def test_a_dark_socket_about_the_eye_is_not_the_eye():
    img, pts = _eye_picture(width=200.0, height=60.0, iris=25.0, socket=150.0)
    got, info = fc.eye_opening(img, pts, "right")
    assert got is not None
    assert got["right_eye_3"][0] - got["right_eye_0"][0] < 230.0, "the socket's shading was taken for the eye"
    assert info["dark"] < fc.OPEN_DARK[0]


def test_the_measured_opening_is_placed_where_the_view_has_the_eye(scene):
    c, prior, feats, face, ctrl, pixels = scene
    portrait = {k: 2.0 * v for k, v in pixels.items()}
    names = [f"left_eye_{k}" for k in range(6)]
    middle = np.mean([portrait[n] for n in names], axis=0)
    opening = {n: (middle + 1.3 * (portrait[n] - middle) + np.array([4.0, 0.0])).tolist() for n in names}
    got, info = fc.picture_points({**face, "pixels": pixels, "portrait": {"points": portrait, "opening": opening}})
    assert info["portrait"]
    placed = np.mean([got[n] for n in names], axis=0)
    shift = np.mean([pixels[n] for n in names], axis=0)
    assert np.linalg.norm(placed - shift - np.array([2.0, 0.0])) < 0.5, "placed by the detector's eye, its own offset kept"
    span = np.linalg.norm(got["left_eye_3"] - got["left_eye_0"]) / np.linalg.norm(pixels["left_eye_3"] - pixels["left_eye_0"])
    assert abs(span - 1.3) < 0.02
    np.testing.assert_allclose(got["right_eye_0"], pixels["right_eye_0"], atol=1e-6)


def _larger_eyes(face, prior, pixels, factor):
    out = dict(pixels)
    for label in ("left", "right"):
        names = [f"{label}_eye_{k}" for k in range(6)]
        middle = np.mean([pixels[n] for n in names], axis=0)
        for n in names:
            out[n] = middle + factor * (pixels[n] - middle)
    return out


def test_an_eye_is_seated_in_a_larger_opening_as_one_piece(scene):
    c, prior, feats, face, ctrl, pixels = scene
    big = _larger_eyes(face, prior, pixels, 1.4)
    out, (ids, share), firm, info = fc.seat_eyes(prior, face, big, None)
    rest = np.setdiff1d(np.arange(len(prior)), ids)
    assert np.abs(out[rest] - prior[rest]).max() == 0.0, "only the eyes' own vertices move"
    for side in ("L", "R"):
        rim = feats[f"eye_opening_{side}"]
        assert abs(np.ptp(out[rim, 0]) / np.ptp(prior[rim, 0]) - 1.4) < 0.08
        assert abs(info[side]["ball"] - 1.4) < 0.15 and abs(info[side]["turnDeg"]) < 1.0
    assert np.isin(np.concatenate([feats["eye_opening_L"], feats["eye_opening_R"]]), firm).all()
    assert np.all(share[np.isin(ids, firm)] > 0.98) and share.min() >= 0.0
    # the warp carries the face about the seated eyes; what is held then turns nothing over about them
    warped, _ = fc.warp(prior, {}, firm={int(v): out[v] for v in firm})
    warped[ids] = warped[ids] + share[:, None] * (out[ids] - warped[ids])
    faces = solver.skin_faces(c)
    assert solver.folds_about(warped, prior, faces, solver.seen_faces(c, faces), ids, solver.contact_vertices(c)) == 0
    assert min(fc.eyes_seen(warped, faces).values()) > 0.5


def test_an_eye_seated_part_of_the_way_keeps_the_carriers_size_at_none(scene):
    c, prior, feats, face, ctrl, pixels = scene
    big = _larger_eyes(face, prior, pixels, 1.4)
    out, *_ , info = fc.seat_eyes(prior, face, big, None, reach=0.0)
    assert all(abs(e["across"] - 1.0) < 1e-9 and abs(e["up"] - 1.0) < 1e-9 for e in info.values())
    rim = feats["eye_opening_L"]
    assert abs(np.ptp(out[rim, 0]) - np.ptp(prior[rim, 0])) < 1e-4


def test_both_eyes_take_one_depth_onto_the_sculpts_socket(scene):
    c, prior, feats, face, ctrl, pixels = scene
    skin = solver.skin_faces(c)
    sculpt = prior.copy()
    sculpt[:, 2] -= 0.004 + 0.004 * (prior[:, 0] > 0)  # the sculpt 4 mm behind the carrier on one side, 8 on the other
    mold = solver.Mold(sculpt, skin)
    _, _, _, info = fc.seat_eyes(prior, face, pixels, mold, symmetric=True)
    assert abs(info["L"]["depthMm"] - info["R"]["depthMm"]) < 1e-9 and -9.0 < info["L"]["depthMm"] < -3.0
    _, _, _, apart = fc.seat_eyes(prior, face, pixels, mold, symmetric=False)
    assert apart["L"]["depthMm"] < apart["R"]["depthMm"] - 2.0


def test_the_sculpts_eye_is_the_picture_opening(scene):
    c, prior, feats, face, ctrl, pixels = scene
    mold = solver.Mold(prior, solver.skin_faces(c))
    eye = fc.eye_faces(face, pixels, mold, prior)
    centres = mold.V[mold.F].mean(axis=1)
    seen = fc.project(face, centres)
    P = np.array([pixels[f"left_eye_{k}"] for k in range(6)])
    middle = P.mean(axis=0)
    half = np.array([0.5 * np.ptp(P[:, 0]), 0.5 * np.ptp(P[:, 1])])
    inner = np.linalg.norm((seen - middle) / half, axis=1) < 0.4  # well inside the opening, seen from the front
    near = np.linalg.norm(centres - prior[feats["eye_opening_L"]].mean(axis=0), axis=1) < fc.EYE_NEAR
    assert (inner & near).sum() >= 4 and eye[inner & near].all()
    below = np.isin(mold.F, c.regions["face"]).all(axis=1) & (centres[:, 1] < prior[int(feats["nose_tip"][0]), 1])
    assert not eye[below].any()


def test_eyes_closed_by_their_lids_are_not_seen(scene):
    c, prior, feats, *_ = scene
    faces = solver.skin_faces(c)
    assert min(fc.eyes_seen(prior, faces).values()) > 0.5
    # skin met in front of the left eye, as Zed's lids met before the ball: a sheet 2 mm in front of its rim
    rim = prior[feats["eye_opening_L"]]
    middle = rim.mean(axis=0)
    sheet = middle + np.array([[-0.03, -0.02, 0.002], [0.03, -0.02, 0.002], [0.0, 0.03, 0.002]])
    closed = np.concatenate([prior, sheet])
    got = fc.eyes_seen(closed, np.concatenate([faces, [[len(prior), len(prior) + 1, len(prior) + 2]]]))
    assert got["L"] < 0.1 and got["R"] > 0.5


def test_the_lower_lids_shelf_is_its_band_facing_up(scene):
    c, prior, feats, *_ = scene
    faces = solver.skin_faces(c)
    own = fc.lid_shelf(prior, faces)
    assert 0.0 <= own["L"] < 0.002 and abs(own["L"] - own["R"]) < 2e-4
    shelved = prior.copy()
    rim = feats["eye_opening_L"]
    lower = rim[prior[rim, 1] < prior[rim, 1].mean()]
    lids = np.setdiff1d(c.regions["eye_l"], c.regions["eye_socket_l"])
    from scipy.spatial import cKDTree

    d, _ = cKDTree(prior[lower]).query(prior[lids])
    below = lids[(d < 0.004) & (prior[lids, 1] < prior[rim, 1].mean())]
    shelved[below, 1] = prior[lower, 1].min() - 0.0005 + 0.15 * (prior[below, 1] - prior[lower, 1].min())  # a flat ledge
    assert fc.lid_shelf(shelved, faces)["L"] > own["L"] + 0.0001


def test_the_head_is_measured_against_the_sculpt_both_ways_per_part(scene):
    c, prior, feats, *_ = scene
    faces = solver.skin_faces(c)
    mold = solver.Mold(prior, faces)
    mold.ridge[:] = 0.0
    same = fc.surface_fit(prior, faces, mold, prior)
    assert set(fc.FIT_PARTS) <= set(same) and max(r["worst"] for r in same.values()) < 0.02
    # the sculpt's nose 6 mm farther out than the skin's (a hooked nose the skin lacks): the nose fails, nothing else does
    nose = np.asarray(feats["nose"], np.int64)
    out = prior.copy()
    out[nose, 2] += 0.006
    mold = solver.Mold(out, faces)
    mold.ridge[:] = 0.0
    got = fc.surface_fit(prior, faces, mold, prior)
    assert got["nose"]["skinIn"] > 0.2 and got["nose"]["moldIn"] > 0.2
    assert max(got[k]["worst"] for k in ("cheeks", "jaw", "outline")) < 0.05
    # ... and with the sculpt's nose taken as hair, nothing of it is measured
    mold.hair[np.isin(mold.F, nose).any(axis=1)] = True
    hidden = fc.surface_fit(prior, faces, mold, prior)
    assert "nose" not in hidden or hidden["nose"]["worst"] < 0.1


def test_a_hanging_nose_carries_the_noses_underside_down(scene):
    import trimesh

    c, prior, feats, *_ = scene
    skin = solver.skin_faces(c)
    tip = prior[int(feats["nose_tip"][0])]
    base = prior[int(feats["nose_base"][2])]
    assert fc.nose_hook(prior, solver.Mold(prior, skin), tip) == ({}, {}), "the carrier's own nose does not hang"
    # a goblin's bulb: a ball hanging in front of the lip, its bottom 15 mm under the nose's base
    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.012)
    centre = np.array([0.0, base[1] - 0.003, tip[2] + 0.004])
    V = np.concatenate([prior, np.asarray(ball.vertices) + centre])
    F = np.concatenate([skin, np.asarray(ball.faces) + len(prior)])
    target, info = fc.nose_hook(prior, solver.Mold(V, F), tip)
    assert len(target) == 1 and 10.0 < info["dropMm"] < 16.0
    (v, point), = target.items()
    assert v in set(np.asarray(feats["nose"]).tolist()) and abs(prior[v, 0]) < 0.0015
    assert abs(point[1] - (centre[1] - 0.012)) < 0.003 and point[2] > base[2]
