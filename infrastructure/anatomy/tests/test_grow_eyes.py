"""The rig's eyes (anatomy/grow/eyes.py, docs/grow.md Rig): the texture holds only what belongs to the ball (a black pupil, no
highlight painted in, the iris's colour where the paint read it, its dark edge), the globe is the eye's surface and closed, the
lids' shade darkens toward the lids and is clear in the opening's middle, and the opening the eye is seen through; on the default
carrier."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("anny")

from anatomy.grow import carrier, eyes as E, rig_face as RF  # noqa: E402

GAZE = np.array([0.0, 0.0, 1.0])


@pytest.fixture(scope="module")
def body():
    c = carrier.load()
    V = carrier.pose(carrier.default_fit(pose="t")).vertices
    F = np.asarray(c.faces, np.int64)
    skin_faces = F[np.isin(F, c.regions["skin"]).all(axis=1)]
    eye = E.place("l", V, V, F, c.regions["eye_l"], c.regions["skin"], c.regions["eyeball_l"])
    return c, V, F, skin_faces, eye


def _polar(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Each texel's angle from the gaze (degrees) and about it, as `texture` lays the eye out."""
    j, i = np.meshgrid(np.arange(size), np.arange(size))
    dx, dy = 2 * ((j + 0.5) / size - 0.5), 2 * (1.0 - (i + 0.5) / size - 0.5)
    return np.degrees(np.minimum(np.hypot(dx, dy), 1.0) * np.pi), np.arctan2(dy, dx)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return np.asarray(rgb, np.float64) @ np.array([0.2126, 0.7152, 0.0722])


def test_texture_pupil_is_black_and_no_highlight_is_painted():
    iris, white, limbus = E.hex_rgb("#6b4423"), E.hex_rgb("#e8e4dc"), 30.0
    tex = E.texture(iris, sclera_rgb=white, limbus=limbus)
    theta, _ = _polar(E.TEXTURE)
    pupil = theta < E.pupil_deg(limbus) - 0.5
    assert pupil.sum() > 100 and tex[pupil].max() <= 5  # black, not a grey disc
    s = E.iris_radial(theta, limbus)
    inside = theta < limbus - 0.6
    # a highlight is the viewer's light on the smooth eye, never paint: nothing in the iris or pupil is lighter than the iris's
    # brightest fibre may be, nor as light as the white
    assert _luma(tex[inside]).max() <= 1.6 * 255 * _luma(iris) and _luma(tex[inside]).max() < 0.5 * 255 * _luma(white)
    ring = (s >= E.IRIS_RING[0]) & (s <= E.IRIS_RING[1])
    assert np.abs(np.median(tex[ring], axis=0) - 255 * iris).max() <= 4  # the paint's colour where the paint read it
    edge = (s >= 0.93) & (s <= 0.99) & inside
    assert np.median(_luma(tex[edge])) < 0.6 * np.median(_luma(tex[ring]))  # the dark limbal ring
    assert np.abs(tex[(theta > 45) & (theta < 55)].astype(float) - 255 * white).max() <= 2  # the white as given, nothing baked on it


def test_pupil_is_its_share_of_the_iris_seen_from_the_front():
    for limbus in (16.0, 27.0, 40.0):
        assert np.sin(np.radians(E.pupil_deg(limbus))) / np.sin(np.radians(limbus)) == pytest.approx(E.PUPIL_SHARE)


def test_globe_is_the_eyes_surface_closed_and_outward():
    r, bulge, limbus = 0.012, 0.0012, 30.0
    v, f, uv = E.globe(r, bulge, limbus=limbus)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert np.all(np.einsum("ij,ij->i", n, v[f].mean(axis=1)) > 0)
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    assert len(v) - len(np.unique(edges, axis=0)) + len(f) == 2
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)  # every edge between two triangles: closed
    theta = np.arccos(np.clip(v[:, 2] / np.linalg.norm(v, axis=1), -1, 1))
    assert np.allclose(np.linalg.norm(v, axis=1), E.radius_at(theta, r, bulge, limbus), atol=1e-12)
    assert np.linalg.norm(v, axis=1).max() == pytest.approx(r + bulge) and uv.min() >= 0 and uv.max() <= 1


def test_lids_shade_darkens_toward_the_lids_and_leaves_the_middle_clear(body):
    c, V, F, skin_faces, eye = body
    v, f, rgba, info = E.shade(eye, V, skin_faces)
    alpha = rgba[:, 3]
    assert np.all(rgba[:, :3] == 0) and alpha.min() >= 0 and alpha.max() <= E.SHADE_UPPER + 1e-9
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert np.all(np.einsum("ij,ij->i", n, v[f].mean(axis=1)) > 0)  # wound outward
    theta = np.arccos(np.clip(v[:, 2] / np.linalg.norm(v, axis=1), -1, 1))
    assert np.allclose(np.linalg.norm(v, axis=1), E.radius_at(theta, eye.radius, eye.bulge, eye.limbus) + E.SHADE_GAP, atol=1e-12)
    assert eye.rest_clearance > E.SHADE_GAP  # under the open lids
    assert 0 < info["open"] < 0.5 and info["depthDeg"] > 5
    assert alpha[0] < 0.02  # the gaze's point, the opening's middle: clear
    phi = np.arctan2(v[:, 1], v[:, 0])
    for sense in (1.0, -1.0):  # straight up to the upper lid, straight down to the lower
        line = np.where(np.isclose(phi, sense * np.pi / 2, atol=1e-6) & (theta < np.radians(60)))[0]
        line = np.concatenate([[0], line[np.argsort(theta[line])]])
        a = alpha[line]
        assert np.all(np.diff(a) >= -5e-3)  # darker toward the lid, never lighter (half a percent: the smoothing at the pole)
        assert a[-1] > 0.6 * (E.SHADE_UPPER if sense > 0 else E.SHADE_LOWER)
    up = alpha[np.isclose(phi, np.pi / 2, atol=1e-6) & (theta < np.radians(60))].max()
    down = alpha[np.isclose(phi, -np.pi / 2, atol=1e-6) & (theta < np.radians(60))].max()
    assert up > down  # the upper lid shades more than the lower


def test_eye_seen_through_open_lids_and_not_through_closed_ones(body):
    c, V, F, skin_faces, eye = body
    margin = carrier.features()["eye_opening_L"]
    open_share = E.seen_share(eye, V, skin_faces, V[margin])
    assert open_share > 0.6
    names, off = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    cleared, _ = E.clear(off[names.index("eyeBlinkLeft")][None], V, eye)
    shut = V + cleared[0]
    assert E.seen_share(eye, shut, skin_faces, shut[margin]) < 0.2  # lids across the eye: a real fault the gate fails


# ---------------------------------------------------------------- the iris read from a picture, and drawn from the reading

def synthetic_eye(size=480, centre=(250.0, 235.0), radius=60.0, glow=0.3):
    """A picture of an eye: skin, a lens-shaped opening with the white, an iris (rings from a dark pupil through a light body to a
    dark limbal edge, its lower half lighter by `glow`), a catch light, and a lid that covers the iris's top. Returns (rgb, the
    opening's six points the vision service would give, the ring colours at the bin centres)."""
    from anatomy.grow import paint_eyes as pe

    yy, xx = np.mgrid[:size, :size].astype(np.float64) + 0.5
    img = np.empty((size, size, 3))
    img[:] = [0.85, 0.66, 0.55]
    corners = np.array([[70.0, 240.0], [430.0, 240.0]])
    top = lambda x: 240.0 - 100.0 * np.sin(np.pi * (x - 70.0) / 360.0)     # noqa: E731  the opening's upper edge (the lid)
    bottom = lambda x: 240.0 + 70.0 * np.sin(np.pi * (x - 70.0) / 360.0)   # noqa: E731
    opening = (xx > 70) & (xx < 430) & (yy > top(np.clip(xx, 70, 430))) & (yy < bottom(np.clip(xx, 70, 430)))
    img[opening] = [0.92, 0.9, 0.9]
    s = np.hypot(xx - centre[0], yy - centre[1]) / radius
    centres = (np.arange(pe.IRIS_BINS) + 0.5) / pe.IRIS_BINS
    rings = np.array([[0.02, 0.02, 0.02] if c < 0.4 else ([0.55, 0.35, 0.2] if c < 0.85 else [0.25, 0.15, 0.08]) for c in centres])
    for k in range(3):
        colour = np.interp(np.clip(s, 0, 1), centres, rings[:, k])
        lit = 1.0 + glow * np.clip((yy - centre[1]) / radius, 0, 1) * (s > 0.45)       # the lower half lighter
        img[..., k] = np.where(opening & (s < 1.0), np.clip(colour * lit, 0, 1), img[..., k])
    img[opening & (np.hypot(xx - (centre[0] + 18), yy - (centre[1] - 20)) < 7)] = 1.0  # the catch light
    lid = opening & (yy < top(np.clip(xx, 70, 430)) + 14)                          # the lid's shade over the iris's top
    img[lid] = [0.1, 0.07, 0.06]
    points = np.array([corners[0], [180.0, top(180.0) + 14], [320.0, top(320.0) + 14], corners[1], [320.0, bottom(320.0)], [180.0, bottom(180.0)]])
    return img.astype(np.float32), points, rings


def test_the_iris_circle_is_found_on_the_limbal_edge():
    from anatomy.grow import paint_eyes as pe

    rgb, points, _ = synthetic_eye()
    centre, radius = pe.find_iris(rgb, points, float(np.linalg.norm(points[3] - points[0])))
    assert np.linalg.norm(centre - [250.0, 235.0]) < 2.0 and abs(radius - 60.0) < 2.5


def test_the_iris_is_read_ring_by_ring_without_the_catch_light():
    from anatomy.grow import paint as P, paint_eyes as pe

    rgb, points, rings = synthetic_eye()
    found = pe.iris_rings(rgb, np.array([250.0, 235.0]), 60.0)
    assert found is not None and found["profile"].shape == (pe.IRIS_BINS, 3)
    # the rings are what was drawn (the lower half lighter makes the median a little lighter than the body ring)
    body = slice(int(0.5 * pe.IRIS_BINS), int(0.8 * pe.IRIS_BINS))
    assert float(P.delta_e(found["profile"][body].mean(axis=0), rings[body].mean(axis=0))) < 12.0
    assert found["profile"][0].max() < 0.1 and found["profile"].max() < 0.8          # the pupil is dark; the catch light is not a ring
    assert abs(found["pupil"] - 0.4) < 0.1
    assert found["glow"] > 0.1                                                         # the lower half is lighter
    flat, _, _ = synthetic_eye(glow=0.0)
    assert pe.iris_rings(flat, np.array([250.0, 235.0]), 60.0)["glow"] < 0.5 * found["glow"]


def test_measure_reports_the_circle_the_rings_and_a_clean_white():
    from anatomy.grow import paint_eyes as pe

    rgb, points, _ = synthetic_eye()
    out = pe.measure(rgb, [(points, (points[0], points[3]))], "portrait")
    width = float(np.linalg.norm(points[3] - points[0]))
    assert abs(out["irisShare"] - 120.0 / width) < 0.02
    assert len(out["irisProfile"]) == pe.IRIS_BINS and 0.0 <= out["irisGlow"] <= 1.0 and 0.1 <= out["pupilShare"] <= 0.8
    white = E.hex_rgb(out["scleraColor"])
    assert _luma(white) >= pe.WHITE_LEVEL - 0.02 and np.ptp(white) < 0.1


def test_texture_from_a_profile_is_that_pattern_with_the_pupil_and_the_bottom_lighter():
    ring = np.array([[0.02, 0.02, 0.02]] * 4 + [[0.55, 0.35, 0.2]] * 5 + [[0.25, 0.15, 0.08]] * 3)
    tex = E.texture(E.hex_rgb("#8c5933"), size=256, limbus=30.0, profile=ring, glow=0.5, pupil=0.4).astype(np.float64) / 255.0
    theta, phi = _polar(256)
    s = E.iris_radial(theta, 30.0)
    body = (s > 0.55) & (s < 0.7)
    up, down = body & (np.sin(phi) > 0.7), body & (np.sin(phi) < -0.7)
    assert _luma(tex[down]).mean() > 1.3 * _luma(tex[up]).mean()                     # the bottom lighter than the top
    assert np.abs(tex[body].mean(axis=0) - [0.55, 0.35, 0.2]).max() < 0.1            # the body ring's colour
    assert tex[s < 0.3].max() < 0.1                                                  # the pupil black
    limbal = (s > 0.9) & (s < 0.97)
    assert _luma(tex[limbal]).mean() < 0.6 * _luma(tex[body]).mean()                 # the dark edge from the profile
    assert tex[theta > 60].mean() > 0.7                                              # the white beyond the limbus


def test_eyes_json_reads_the_pattern_and_refuses_a_bad_one():
    import sys

    from anatomy.ops import grow_rig

    ring = ["#050505", "#050505", "#0a0a0a", "#8c5933", "#8c5933", "#40260f"]
    doc = {"source": "portrait", "irisColor": "#8c5933", "irisShare": 0.45, "irisProfile": ring, "irisGlow": 0.4, "pupilShare": 0.4}
    out = grow_rig.eye_colours(None, doc)
    assert len(out["profile"]) == 6 and out["glow"] == 0.4 and out["pupil"] == 0.4
    plain = grow_rig.eye_colours(None, {"source": "portrait", "irisColor": "#8c5933"})
    assert "profile" not in plain and "glow" not in plain
    with pytest.raises(ValueError, match="irisProfile"):
        grow_rig.eye_colours(None, {**doc, "irisProfile": ["#050505"]})
    with pytest.raises(ValueError, match="irisGlow"):
        grow_rig.eye_colours(None, {**doc, "irisGlow": 3.0})


# ---------------------------------------------------------------- the iris seated in its opening, the white tucked under the lids

def toy_eye(limbus=10.0, radius=0.012, plate=0.0175, hole=0.006):
    """A sphere eye at the origin looking along +Z and a flat lid plate in front of it (z = 0.0175, 5.5 mm off the sphere) with a round opening of radius 6
    mm: the plate's triangles are a fan of rings around the hole (the lid walls the white must tuck under)."""
    eye = E.Eye(side="l", centre=np.zeros(3), radius=radius, bulge=0.0, sink=0.0, shrink=1.0, seat=0.0, rest_clearance=0.001,
                reference=np.zeros(3), rim=np.arange(0), lids=np.arange(0), limbus=limbus)
    rings, turns = np.array([hole, 2 * hole, 0.03]), np.linspace(0.0, 2 * np.pi, 48, endpoint=False)
    v = np.concatenate([np.stack([r * np.cos(turns), r * np.sin(turns), np.full(48, plate)], axis=1) for r in rings])
    f = []
    for k in range(2):
        a, b = np.arange(48) + 48 * k, np.arange(48) + 48 * (k + 1)
        f += [np.stack([a, b, np.roll(b, -1)], axis=1), np.stack([a, np.roll(b, -1), np.roll(a, -1)], axis=1)]
    o = {"x": np.array([-0.006, 0.0, 0.006]), "xl": np.array([-0.006, 0.0, 0.006]), "upper": np.array([[-0.006, 0.0, 0.0175], [0.0, 0.0025, 0.0175], [0.006, 0.0, 0.0175]]),
         "lower": np.array([[-0.006, 0.0, 0.0175], [0.0, -0.0025, 0.0175], [0.006, 0.0, 0.0175]])}
    return eye, v, np.concatenate(f), o


def test_opening_coordinates_are_the_portraits_seat_carried(body):
    c, V, F, skin_faces, eye = body
    from anatomy.grow import carrier

    o = E.opening(V, carrier.features()["eye_opening_L"])
    assert np.all(np.diff(o["x"]) >= 0) and np.all(np.diff(o["xl"]) >= 0) and o["x"].size == E.OPENING_SAMPLES + 2
    for u, v in ((0.5, 0.5), (0.3, 0.2), (0.7, 0.8)):
        p = E.opening_point(o, u, v)
        got = E.opening_coords(o, p)
        assert abs(got[0] - u) < 1e-6 and abs(got[1] - v) < 1e-6 and got[2] > 0.003
    assert abs(E.opening_point(o, 0.0, 0.5)[0] - o["x"][0]) < 1e-9 and abs(E.opening_point(o, 1.0, 0.5)[0] - o["x"][-1]) < 1e-9
    # lower in the opening is lower down
    assert E.opening_point(o, 0.5, 0.9)[1] < E.opening_point(o, 0.5, 0.1)[1]


def test_iris_axis_turns_toward_the_seat_and_is_held(body):
    c, V, F, skin_faces, eye = body
    from anatomy.grow import carrier

    o = E.opening(V, carrier.features()["eye_opening_L"])
    mid = E.iris_axis(eye, o, (0.5, 0.5))
    low = E.iris_axis(eye, o, (0.5, 0.9))
    high_x = E.iris_axis(eye, o, (0.9, 0.5))
    assert abs(np.linalg.norm(mid) - 1.0) < 1e-9 and low[1] < mid[1] - 0.02 and high_x[0] > mid[0] + 0.02
    far = E.iris_axis(eye, o, (4.0, 0.5))                                         # an absurd seat is held within AXIS_MAX
    assert np.hypot(far[0], far[1]) <= E.AXIS_MAX + 1e-9


def test_texture_seats_the_iris_about_its_axis():
    iris, limbus = E.hex_rgb("#8c5933"), 30.0
    axis = np.array([0.3, -0.1, np.sqrt(1 - 0.1)])
    axis /= np.linalg.norm(axis)
    size = 512
    tex = E.texture(iris, size=size, limbus=limbus, axis=axis).astype(np.float64) / 255.0

    def at(direction):
        d = np.asarray(direction, np.float64) / np.linalg.norm(direction)
        theta, phi = np.arccos(d[2]), np.arctan2(d[1], d[0])
        u, v = 0.5 + 0.5 * theta / np.pi * np.cos(phi), 0.5 + 0.5 * theta / np.pi * np.sin(phi)
        return tex[int((1.0 - v) * size), int(u * size)]

    assert _luma(at(axis)) < 0.05                                                    # the pupil is where the axis is
    pole = at([0.0, 0.0, 1.0])                                                       # the gaze is on the iris, off the pupil
    assert _luma(pole) > 0.05 and abs(pole[0] - iris[0]) < 0.35
    behind = np.array([-0.3, 0.1, -1.0])
    assert tex[int((1.0 - 0.5) * size), int(0.99 * size)].min() > 0.5                # the back is white, whatever the axis
    straight = E.texture(iris, size=size, limbus=limbus, axis=np.array([0.0, 0.0, 1.0]))
    assert np.array_equal(straight, E.texture(iris, size=size, limbus=limbus))      # no turn, no change


def test_lift_tucks_the_white_toward_the_margin_and_leaves_the_iris():
    eye, v, f, o = toy_eye(limbus=10.0)
    lift = E.lift_map(eye, v, f, o)
    th = lambda d: int(round(d / E.LIFT_STEP_DEG))  # noqa: E731
    corner = th(float(np.degrees(np.arctan2(0.006, 0.0175))))                         # the corner's direction from the eye's centre
    assert lift[th(0.0)].max() < 1e-4                                                  # on the iris (and through the opening's middle): nothing
    assert 0.0005 < float(lift[corner, 0]) <= E.LIFT_REACH and 0.0005 < float(lift[corner, 60])   # out at both corners (turns 0 and 180°)
    assert lift.max() <= E.LIFT_REACH + 1e-9 and float(lift[th(95.0)].max()) < 1e-9
    assert np.abs(np.diff(lift, axis=0)).max() < 0.0025 and np.abs(np.diff(lift, axis=1)).max() < 0.0025   # smooth both ways
    # an iris seated toward a corner takes no lift where it is
    corner_dir = np.array([np.sin(np.radians(corner)), 0.0, np.cos(np.radians(corner))])
    free = E.lift_map(eye, v, f, o, corner_dir)
    assert free[corner, 0] < 1e-4 < lift[corner, 0]
    # lifted vertices only move outward, and a wall nearer than the margin holds the white under it
    g, gf, _ = E.globe(eye.radius, eye.bulge, limbus=eye.limbus)
    up = E.lifted(g, lift)
    assert (np.linalg.norm(up, axis=1) >= np.linalg.norm(g, axis=1) - 1e-12).all() and np.linalg.norm(up - g, axis=1).max() > 0.0005
    _, near, nf, _ = toy_eye(limbus=10.0, plate=0.013, hole=0.003)                     # a wall 1.8 mm off the sphere across the corner's rays
    held = E.lift_map(eye, near, nf, o)
    assert held[corner, 0] < 0.5 * lift[corner, 0] and held.max() <= lift.max() + 1e-9


def test_look_through_measures_the_seat_the_white_and_the_corners():
    eye, v, f, o = toy_eye(limbus=10.0)
    g, gf, _ = E.globe(eye.radius, eye.bulge, limbus=eye.limbus)
    seen = E.look_through(eye, E.lifted(g, E.lift_map(eye, v, f, o)), gf, v, f, o, np.array([0.0, 0.0, 1.0]))
    assert abs(seen["iris"][0] - 0.5) < 0.02 and abs(seen["iris"][1] - 0.5) < 0.03
    # the iris (radius 2.1 mm) in an opening 5 mm high: a little white over it and under it, the same
    assert 0.04 < seen["white"][0] < 0.14 and abs(seen["white"][0] - seen["white"][1]) < 0.06 and seen["covered"] < 0.1
    assert seen["eyeShare"] > 0.95
    lift = E.lift_map(eye, v, f, o)
    plain, tucked = E.corner_gaps(eye, o), E.corner_gaps(eye, o, lift)
    assert min(plain) > 0.005 and max(tucked) < min(plain) - 0.0015                  # the white comes out toward the corner
    # turned toward the lower lid, the iris sits lower and the white is over it
    low = np.array([0.0, -np.sin(np.radians(8.0)), np.cos(np.radians(8.0))])
    turned = E.look_through(eye, E.lifted(g, None), gf, v, f, o, low)
    assert turned["iris"][1] > seen["iris"][1] + 0.1 and turned["white"][0] > seen["white"][0] + 0.05


# ---------------------------------------------------------------- the opening's shape, the blink, the conjunctiva

def bell(n, peak):
    return peak * np.sin(np.pi * np.linspace(E.OPENING_SHAPE_FROM, 1.0 - E.OPENING_SHAPE_FROM, n))


def test_the_portraits_margins_are_put_on_the_rim_and_the_skin_about_it_follows(body):
    c, V, F, skin_faces, eye = body
    from anatomy.grow import carrier

    rim = carrier.features()["eye_opening_L"]
    h0, w0 = E.opening_height(V, rim)
    out, info = E.shape_opening(V, skin_faces, c.regions["skin"], rim, bell(9, 0.22), bell(9, 0.16))
    h1, w1 = E.opening_height(out, rim)
    assert abs(w1 - w0) < 1e-9 and info["turned"] == 0 and info["share"] > 0
    assert abs(h1 / w1 - 0.38) < abs(h0 / w0 - 0.38) + 1e-9                                       # the height over the width goes toward the portrait's
    sides = E.margin_sides(V, rim)
    mid = len(sides["upper"]) // 2
    low_mid = sides["lower"][len(sides["lower"]) // 2]
    assert out[sides["upper"][mid], 1] >= V[sides["upper"][mid], 1] and out[low_mid, 1] <= V[low_mid, 1] + 2e-4
    assert np.abs(out[list(sides["corners"])] - V[list(sides["corners"])]).max() == 0.0           # the corners stay
    far = np.linalg.norm(V[:, None, :] - V[rim][None], axis=2).min(axis=1) > E.SHAPE_REACH
    assert np.abs(out - V)[far].max() == 0.0                                                      # nothing beyond the reach moves
    assert info["moved"] < 0.012


def test_a_move_that_would_turn_triangles_over_is_held_back(body):
    c, V, F, skin_faces, eye = body
    from anatomy.grow import carrier

    out, info = E.shape_opening(V, skin_faces, c.regions["skin"], carrier.features()["eye_opening_R"], bell(9, 0.9), bell(9, 0.9))
    assert info["turned"] == 0 and info["share"] < 1.0                                         # never a triangle turned over


def test_a_blink_that_stops_short_is_carried_to_the_middle_line(body):
    c, V, F, skin_faces, eye = body
    from anatomy.grow import carrier

    rim = carrier.features()["eye_opening_L"]
    sides = E.margin_sides(V, rim)
    h0, _ = E.opening_height(V, rim)
    shape = np.zeros_like(V)
    shape[sides["upper"], 1] -= 0.3 * h0                                                          # the upper margin comes a third of the way down
    shape[sides["lower"], 1] += 0.1 * h0
    assert E.blink_closure(V, shape, rim)[1] > 0.4 * h0
    fixed = E.close_blink(V, shape, c.regions["skin"], rim)
    assert E.blink_closure(V, fixed, rim)[1] < 0.15 * h0 and E.blink_closure(V, fixed, rim)[0] == h0
    assert np.abs(fixed[~np.isin(np.arange(len(V)), c.regions["skin"])]).max() == 0.0
    # a blink that already closes (both margins to the middle) is left as it is
    mid = np.zeros_like(V)
    o = E.opening(V, rim)
    for key, ids in (("upper", sides["upper"]), ("lower", sides["lower"])):
        want = 0.5 * (np.interp(V[ids, 0], o["x"], o["upper"][:, 1]) + np.interp(V[ids, 0], o["xl"], o["lower"][:, 1]))
        mid[ids, 1] = want - V[ids, 1]
    assert np.abs(E.close_blink(V, mid, c.regions["skin"], rim) - mid).max() < 1e-3


def test_the_conjunctiva_fills_where_the_white_is_lifted_and_takes_the_portraits_pink():
    eye, v, f, o = toy_eye(limbus=10.0)
    g, gf, _ = E.globe(eye.radius, eye.bulge, limbus=eye.limbus)
    lift = E.lift_map(eye, v, f, o)
    white, pink = np.array([0.9, 0.88, 0.86]), np.array([0.7, 0.3, 0.3])
    corner = np.array([-0.006, 0.0, 0.0175])
    verts, faces, colours, opacity = E.socket_part(eye, g, gf, lift, white, corner, pink)
    assert faces.max() < len(verts) and colours.shape == (len(verts), 3) and colours.min() >= 0.0 and colours.max() <= 1.0
    assert opacity.min() == 0.0 and opacity.max() == 1.0                                            # no edge: from none to full
    assert (np.linalg.norm(verts, axis=1) > eye.radius).all()                                      # over the globe
    assert len(verts) < 0.6 * len(g)                                                              # a part of it, never the whole globe
    d = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    toward = d @ ((corner - eye.centre) / np.linalg.norm(corner - eye.centre))
    near, far = colours[toward > np.cos(np.radians(4))], colours[toward < np.cos(np.radians(30))]
    assert len(near) and np.linalg.norm(near.mean(axis=0) - pink) < np.linalg.norm(far.mean(axis=0) - pink)   # the caruncle at the corner
    assert E.socket_part(eye, g, gf, np.zeros_like(lift), white, corner, pink) is None


def test_the_paint_reads_the_openings_margins_and_the_caruncle_from_the_picture():
    from anatomy.grow import paint_eyes as pe

    rgb, points, _ = synthetic_eye()
    read = pe.measure_eye(rgb, points, (points[0], points[3]))
    up, low = read["shape"]
    assert len(up) == len(low) == pe.OPENING_SHAPE_POINTS and min(up) > 0.0 and min(low) > 0.0
    assert up[4] > up[0] and low[4] > low[0] and max(up) > max(low) - 0.05                        # an arch, highest in the middle
    assert read["caruncle"] is not None and read["caruncle"].shape == (3,)
    out = pe.measure(rgb, [(points, (points[0], points[3])), (points + np.array([0.0, 1.0]), (points[0], points[3]))], "portrait")
    assert set(out["openingShape"]) == {"R", "L"} and len(out["openingShape"]["R"]["up"]) == pe.OPENING_SHAPE_POINTS and out["caruncle"].startswith("#")


def test_eyes_json_reads_the_opening_shape_and_the_caruncle():
    from anatomy.ops import grow_rig

    shape = {"R": {"up": [0.1, 0.2, 0.1], "low": [0.1, 0.15, 0.1]}, "L": {"up": [0.1, 0.2, 0.1], "low": [0.1, 0.15, 0.1]}}
    doc = {"source": "portrait", "irisColor": "#8c5933", "openingShape": shape, "caruncle": "#b88269", "irisCovered": 0.24}
    out = grow_rig.eye_colours(None, doc)
    assert len(out["shape"]["R"][0]) == 3 and out["shape"]["L"][1][1] == 0.15 and np.allclose(out["caruncle"], E.hex_rgb("#b88269"))
    with pytest.raises(ValueError, match="openingShape"):
        grow_rig.eye_colours(None, {**doc, "openingShape": {"R": {"up": [0.1], "low": [0.1]}, "L": shape["L"]}})


def test_brows_mesh_builds_two_layers_with_tangents_and_tearline_is_clear_glass(body):
    c, V, F, skin_faces, eye = body
    names = ["browDownLeft", "browInnerUp"]
    carried = np.zeros((2, len(V), 3), np.float64)
    carried[1, :, 1] = 0.002
    brows = E.brows_mesh(V, F, carried, names, c.weights, c.regions, carrier.features())
    assert brows is not None and brows.name == "brows" and brows.material == "brows"
    assert brows.tangents is not None and brows.tangents.shape == (len(brows.vertices), 4)
    assert brows.morphs.shape == (2, len(brows.vertices), 3) and np.allclose(brows.morphs[1, :, 1], 0.002, atol=1e-5)
    assert brows.surface is not None and brows.surface.base.shape == (192, 512, 4)
    assert brows.surface.normal.shape == (192, 512, 3) and brows.surface.mask
    # Tearline is pure dark clear glass specular meniscus, never opaque chalky white tape
    tl = E.tearline_part(eye, V, carrier.features()["eye_opening_L"])
    assert tl is not None
    _, _, rgba = tl
    assert float(rgba[:, :3].max()) < 0.15 and float(rgba[:, 3].max()) <= 0.35
