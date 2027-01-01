"""The rig's mouth on the default carrier (docs/grow.md, Rig; anatomy/grow/rig_face.py): the lips sealed at rest, the tongue
seated low behind the lower teeth, the inside's shadow baked into the inner parts' colours, and the teeth still closed rows of
real sizes."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("anny")

from anatomy.grow import carrier, rig_face as RF  # noqa: E402


@pytest.fixture(scope="module")
def mouth():
    c = carrier.load()
    V = carrier.pose(carrier.default_fit(pose="t")).vertices
    F = np.asarray(c.faces, np.int64)
    sf = F[np.isin(F, c.regions["skin"]).all(axis=1)]
    feats = carrier.features()
    names, off = RF.actions(carrier.model().base_mesh_vertex_indices.numpy())
    return c, V, F, sf, feats, names, off


def _jaw(V, off, names, c, feats):
    """The jaw shapes on V (the carrier's own mouth) as the rig makes them; every other shape none."""
    shapes = np.zeros((len(names), len(V), 3))
    for a, s_ in RF.jaw_shapes(V, V, off, names, c.regions, feats, 1.0).items():
        shapes[a] = s_
    return shapes


def test_parted_lips_are_sealed_and_nothing_folds(mouth):
    c, V, F, _, feats, *_ = mouth
    gap, mid, _, width = RF.lip_gap(V, feats)
    middle = np.abs(mid[:, 0]) < (0.5 - RF.SEAL_CORNER) * width
    assert np.median(gap[middle]) > 0.001  # the carrier's own rest mouth is parted
    out, info = RF.seal_lips(V, F, feats)
    after, mid2, _, _ = RF.lip_gap(out, feats)
    assert after[np.abs(mid2[:, 0]) < (0.5 - RF.SEAL_CORNER) * width].max() < 0.0003  # the lines meet
    assert info["sealed"] == 1.0 and info["turned"] == 0 and int(RF.turned(V, out - V, F).sum()) == 0
    assert info["moved"] <= 0.5 * info["gapMax"] + 1e-9  # each lip goes half way, no further
    # the move is local: nothing beyond SEAL_REACH of the width from the lines moves, the tongue and the eyes never
    line = np.r_[feats["lip_line_upper"], feats["lip_line_lower"]]
    far = np.linalg.norm(V - V[line].mean(axis=0), axis=1) > 1.5 * width
    assert np.abs(out[far] - V[far]).max() == 0.0
    assert np.abs(out[c.regions["tongue"]] - V[c.regions["tongue"]]).max() == 0.0


def test_no_tooth_shows_between_sealed_lips(mouth):
    c, V, F, sf, feats, *_ = mouth
    for skin, shown in ((V, True), (RF.seal_lips(V, F, feats)[0], False)):
        teeth = RF.seat_teeth(skin, sf, c.regions, feats)
        seen = RF.teeth_in_view(skin, sf, teeth["vertices"], teeth["faces"], teeth["origin"], teeth["axes"],
                                teeth["widthMm"] / 1000)
        assert (seen > 0) == shown  # the parted mouth shows a line of teeth; sealed, none from the front or three quarters


def test_a_mouth_made_open_is_left_open(mouth):
    c, V, F, _, feats, names, off = mouth
    opened = V + _jaw(V, off, names, c, feats)[names.index("jawOpen")]
    gap, _, _, width = RF.lip_gap(opened, feats)
    assert np.median(gap) > RF.SEAL_OPEN * width
    out, info = RF.seal_lips(opened, F, feats)
    assert info["moved"] < 1e-6 and np.allclose(out, opened)


def test_the_tongue_lies_low_behind_the_lower_teeth(mouth):
    c, V, _, sf, feats, names, off = mouth
    teeth = RF.seat_teeth(V, sf, c.regions, feats)
    width = teeth["widthMm"] / 1000
    tv, ts = RF.seat_tongue(V, V, off, c.regions, feats, 1.0, teeth)
    as_designed, _ = RF.seat_tongue(V, V, off, c.regions, feats, 1.0)
    local = (tv - teeth["origin"]) @ teeth["axes"].T
    t = (teeth["vertices"] - teeth["origin"]) @ teeth["axes"].T
    incisors = teeth["lower"] & ~teeth["gum"] & teeth["front"] & (np.abs(t[:, 0]) < 0.12 * width)
    assert local[:, 1].max() <= t[incisors, 1].max() - RF.TONGUE_BELOW * width + 1e-9  # under the lower incisors' edge
    assert local[:, 2].max() <= t[incisors, 2].min() - RF.TONGUE_BEHIND * width + 1e-9  # behind them
    designed = (as_designed - teeth["origin"]) @ teeth["axes"].T
    assert local[:, 1].min() == pytest.approx(designed[:, 1].min(), abs=1e-9)  # its floor held: no deeper into the head
    assert (RF._signed(RF.closed_body(V, sf, c.regions), sf, tv) <= 0).all()
    # with the jaw open its tip stays under the incisors' edge, its root stays with the head, the upper teeth show
    shapes = _jaw(V, off, names, c, feats)
    chin = RF.chin(V, c.regions, feats)
    lower = np.where(teeth["lower"])[0]
    tm = np.zeros((len(names), len(teeth["vertices"]), 3))
    tm[:, lower] = RF.jaw_motion(V, shapes, names, chin, teeth["vertices"][lower])
    ride = RF.tongue_motion(V, shapes, names, chin, tv, teeth["origin"], teeth["axes"])
    a = names.index("jawOpen")
    root = int(np.argmin(local[:, 2]))
    tip = int(np.argmax(local[:, 2]))
    assert np.linalg.norm(ride[a, root]) < 1e-9 < np.linalg.norm(ride[a, tip])
    whole = RF.jaw_motion(V, shapes, names, chin, tv)
    assert np.allclose(ride[a, tip], whole[a, tip])  # the tip rides the jaw as the teeth do
    checks = RF.mouth_checks(V, shapes, names, sf, teeth, tm, tv, ride)
    assert checks["tongueUnder"] >= 0 and checks["upperSeen"] > 0 and checks["lowerSeen"] > 0
    # ridden whole and as designed (the old seat), the tongue rose over the lower teeth: the check fails it
    bad = RF.mouth_checks(V, shapes, names, sf, teeth, tm, as_designed, RF.jaw_motion(V, shapes, names, chin, as_designed))
    assert bad["tongueUnder"] < 0


def test_openness_is_less_deeper_in_a_cavity():
    # a box 20 mm wide, 40 mm deep, open at its top (+z); points on its floor's middle and up its wall, facing in
    s, d = 0.01, 0.04
    corners = np.array([[x, y, z] for z in (0.0, d) for y in (-s, s) for x in (-s, s)])
    quads = [(0, 1, 3, 2), (0, 4, 5, 1), (1, 5, 7, 3), (3, 7, 6, 2), (2, 6, 4, 0)]  # floor and four walls, no lid
    faces = np.array([t for a, b, c_, e in quads for t in ((a, b, c_), (a, c_, e))])
    pts = np.array([[0.0, 0.0, 1e-4], [0.0, -s + 1e-4, 0.01], [0.0, -s + 1e-4, 0.03], [0.0, 0.0, d + 0.01]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    o = RF.openness(pts, normals, [(corners, faces)])
    assert o[3] == 1.0  # above the box: all sky
    assert o[0] < 0.1 and o[1] < o[2] < 0.5  # the floor sees a sliver, a wall more the nearer the opening


def test_the_inside_is_shaded_darker_the_deeper(mouth):
    c, V, F, sf, feats, names, off = mouth
    V, _ = RF.seal_lips(V, F, feats)
    teeth = RF.seat_teeth(V, sf, c.regions, feats)
    tv, ts = RF.seat_tongue(V, V, off, c.regions, feats, 1.0, teeth)
    shapes = _jaw(V, off, names, c, feats)
    chin = RF.chin(V, c.regions, feats)
    lower = np.where(teeth["lower"])[0]
    tm = np.zeros((len(names), len(teeth["vertices"]), 3))
    tm[:, lower] = RF.jaw_motion(V, shapes, names, chin, teeth["vertices"][lower])
    ride = RF.tongue_motion(V, shapes, names, chin, tv, teeth["origin"], teeth["axes"])
    ids = c.regions["tongue"]
    remap = np.full(len(V), -1, np.int64)
    remap[ids] = np.arange(len(ids))
    tf = remap[F[np.isin(F, ids).all(axis=1)]]
    base = RF.tongue_colours(tv, np.arange(len(ids)), teeth["origin"], teeth["axes"], teeth["widthMm"] / 1000)
    t_rgb, g_rgb, info = RF.shade_mouth(V, shapes, names, sf, c.regions, teeth, tm, tv, tf, ride, base)
    assert info["openMolars"] < info["openFront"]
    local = (teeth["vertices"] - teeth["origin"]) @ teeth["axes"].T
    crowns = ~teeth["gum"]
    front = crowns & teeth["front"] & ~teeth["lower"]
    molars = crowns & ~teeth["front"] & (local[:, 2] < np.quantile(local[crowns, 2], 0.1))
    edge = front & (local[:, 1] < local[front, 1].min() + 0.002)  # the upper front teeth's biting edge, in the opening
    assert t_rgb[edge].mean() > 1.5 * t_rgb[molars].mean()  # a tooth at the lips is lighter than a molar
    assert (t_rgb <= teeth["colors"] + 1e-9).all() and (g_rgb <= base + 1e-9).all()  # shade only darkens
    depth = -(tv - teeth["origin"]) @ teeth["axes"][2]
    near, deep = depth < np.quantile(depth, 0.2), depth > np.quantile(depth, 0.8)
    assert g_rgb[near].mean() > g_rgb[deep].mean()  # the tongue's back darker than its tip


def test_teeth_are_closed_ivory_rows_of_real_sizes(mouth):
    t = RF.build_teeth(RF.REAL_MOUTH_M)
    v, f = t["vertices"], t["faces"]
    edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    assert (count == 2).all()  # every crown and gum a closed surface
    up, lo = v[~t["lower"] & ~t["gum"]], v[t["lower"] & ~t["gum"]]
    assert 0.045 < np.ptp(up[:, 0]) < 0.07 and 0.035 < np.ptp(up[:, 2]) < 0.05  # an adult upper arch
    assert 0.045 < np.ptp(lo[:, 0]) < 0.075
    assert up[:, 2].max() > lo[:, 2].max() and up[:, 1].min() < lo[:, 1].max()  # overjet and overbite
    crowns = t["colors"][~t["gum"]]
    assert crowns.max() < 0.95 and (crowns[:, 0] > crowns[:, 2]).all()  # ivory, never paper white
    # each crown darker at its sides than its middle, and at its neck than its body
    middle = RF.tooth_colours(np.zeros(1), np.full(1, 0.5), False)
    assert (RF.tooth_colours(np.ones(1), np.full(1, 0.5), False) < middle).all()
    assert RF.tooth_colours(np.zeros(1), np.ones(1), False).sum() < middle.sum()
    gums = t["colors"][t["gum"]]
    assert t["gum"].sum() > 0 and (gums[:, 0] > gums[:, 1]).all() and np.allclose(gums.mean(axis=0), RF.GUM_RGB, atol=0.14)
