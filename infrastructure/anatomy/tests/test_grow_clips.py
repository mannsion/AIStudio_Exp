"""The rig's test clips on the default carrier (docs/grow.md, Rig; anatomy/grow/clips.py): the walk's feet against the moving floor,
its loop, the idle's planted feet, the relaxed hands and a gait scaled to the leg, measured from the clips' own poses."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("anny")

from anatomy.grow import carrier, clips as C, rig as R, rig_face as RF  # noqa: E402


@pytest.fixture(scope="module")
def body():
    c = carrier.load()
    posed = carrier.pose(carrier.default_fit(pose="t"))
    j = R.joints(c.bones, c.parents, posed.matrices)
    ids, w = R.top_weights(c.weights)
    return j, (posed.vertices, ids, w)


@pytest.fixture(scope="module")
def built(body):
    j, skin = body
    clips, m = C.build(j, RF.labels(), skin=skin)
    return {k.name: k for k in clips}, m


def _sole_heights(j, skin, clip, side):
    """Per key, the lowest skin point of a foot over the floor (the bind's lowest sole point) and those points."""
    v, ids, w = skin
    b = C._Body(j)
    feet, floor = C._feet(b, skin)
    f = feet[side]
    pts = np.stack([R.lbs(f.points, f.ids, f.weights, s) for s in C.posed(j, clip)])
    return pts[..., 1].min(axis=1) - floor, pts, floor


def test_every_clip_loops_and_moves_its_root(built):
    clips, _ = built
    assert list(clips) == list(C.NAMES)
    for clip in clips.values():
        assert np.allclose(np.diff(clip.times), 1 / C.FPS)
        assert np.allclose(clip.deltas[0], clip.deltas[-1]) and np.allclose(clip.morphs[0], clip.morphs[-1])
        assert np.allclose(clip.root()[0], clip.root()[-1])
        assert np.allclose(np.einsum("kbji,kbjl->kbil", clip.deltas, clip.deltas), np.eye(3), atol=1e-9)
    walk = clips["walk"]
    assert np.ptp(walk.root()[:, 1]) > 0.02 and np.ptp(walk.root()[:, 0]) > 0.02  # the pelvis rises and falls and sways
    assert walk.extras["groundSpeed"] > 0.5


def test_the_loops_close_in_pose_and_speed(body, built):
    j, _ = body
    clips, m = built
    for name in ("idle", "walk", "head-turn"):
        assert C._seam(C._heads(j, clips[name])) <= 1.5, name
    # a walk cut at half its cycle and closed on its first key jumps there: the measure fails it
    walk = clips["walk"]
    h = (len(walk.times) - 1) // 2
    cut = C.Clip("cut", walk.times[:h + 1], np.concatenate([walk.deltas[:h], walk.deltas[:1]]), walk.morphs[:h + 1],
                 np.concatenate([walk.root()[:h], walk.root()[:1]]))
    assert C._seam(C._heads(j, cut)) > 1.5


def test_walk_stance_foot_is_still_against_the_moving_floor(body, built):
    j, skin = body
    clips, m = built
    walk = clips["walk"]
    speed = walk.extras["groundSpeed"]
    heads = C._heads(j, walk)
    n = len(walk.times) - 1
    for side, lead in (("L", 0.0), ("R", 0.5)):
        ankle = heads[:, j.index(f"foot.{side}")]
        flat = [k for k in range(n) if C.FLAT + 0.02 <= ((k / n + lead) % 1.0) <= C.HEEL_OFF - 0.02]
        assert len(flat) >= 4
        for a, b in zip(flat[:-1], flat[1:]):
            if b == a + 1:  # foot flat: the ankle moves with the floor, at its speed, and nowhere else
                step = ankle[b] - ankle[a]
                assert abs(step[2] + speed / C.FPS) < 2e-4 and abs(step[1]) < 2e-4 and abs(step[0]) < 2e-4
        y, pts, floor = _sole_heights(j, skin, walk, side)
        stance = [k for k in range(n) if ((k / n + lead) % 1.0) < C.STANCE]
        assert np.abs(y[stance]).max() < 0.003  # on the floor all through its stance: not over it, not through it
    assert m["walkSlipMm"] <= 4.0 and m["walkStanceLiftMm"] <= 2.0 and m["walkSinkMm"] <= 4.0


def test_walk_never_has_both_feet_off_the_floor_and_lifts_the_swing_foot(body, built):
    j, skin = body
    clips, m = built
    walk = clips["walk"]
    yl, _, _ = _sole_heights(j, skin, walk, "L")
    yr, _, _ = _sole_heights(j, skin, walk, "R")
    assert np.all(np.minimum(yl, yr) < C.CONTACT_M)
    assert m["walkAirFrames"] == 0
    assert max(yl.max(), yr.max()) > 0.04  # a swing foot leaves the floor
    assert m["walkToeClearMm"] >= 5.0 and m["walkKneeMaxDeg"] <= 65.0 and m["walkSwingPeakLeg"] <= 0.16


def test_idle_feet_stay_planted_and_the_body_moves(body, built):
    j, skin = body
    clips, m = built
    idle = clips["idle"]
    heads = C._heads(j, idle)
    for side in "LR":
        ankle = heads[:, j.index(f"foot.{side}")]
        assert np.linalg.norm(ankle - ankle[0], axis=1).max() < 5e-4
        y, pts, _ = _sole_heights(j, skin, idle, side)
        on = y[0] < C.CONTACT_M
        assert np.linalg.norm(pts - pts[0], axis=2)[:, pts[0, :, 1].argsort()[:20]].max() < 0.001
        assert on
    assert m["idleMotionMm"] >= 40.0 and m["idleFootDriftMm"] <= 1.0
    head = heads[:, j.index("head")]
    assert np.ptp(head[:, 0]) > 0.01  # the head moves about over the weight shift and the looks
    blinks = idle.morphs[:, RF.labels().index("eyeBlinkLeft")]
    assert blinks.max() > 0.99 and blinks[0] == 0
    starts = np.where((blinks[1:] > 0) & (blinks[:-1] == 0))[0]
    assert len(starts) >= 4 and len(set(np.round(np.diff(starts) / C.FPS, 1))) > 2  # blinks at uneven times


def test_hands_are_relaxed_and_curled_in_the_moving_clips(body, built):
    j, _ = body
    clips, m = built
    angle = lambda d: np.degrees(np.arccos(np.clip((np.trace(d, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))  # noqa: E731
    for name in ("idle", "walk", "head-turn", "face"):
        for side in "LR":
            pip = [angle(clips[name].deltas[:, j.index(f"finger{f}-2.{side}")]).min() for f in (2, 3, 4, 5)]
            assert min(pip) > 15.0, (name, side, pip)
            assert pip[3] > pip[0]  # more toward the little finger
    for name in ("rest", "a-pose"):
        assert np.allclose(angle(clips[name].deltas[:, j.index("finger3-2.L")]), 0.0, atol=1e-6)
    assert m["fingerOutOfRange"] == 0 and m["fingerCurlDeg"] > 15.0


def test_a_body_with_legs_half_as_long_takes_shorter_quicker_steps(body, built):
    j, skin = body
    _, m = built
    half = R.Joints(j.names, j.parents, j.bind.copy())
    half.bind[:, :3, 3] *= 0.5
    v, ids, w = skin
    _, h = C.build(half, RF.labels(), skin=(0.5 * v, ids, w))
    step, step_half = m["walkSpeed"] / m["walkCadence"], h["walkSpeed"] / h["walkCadence"]
    assert abs(h["walkLegM"] - 0.5 * m["walkLegM"]) < 1e-9
    assert step_half < 0.6 * step and h["walkCadence"] > 1.3 * m["walkCadence"]
    assert abs(h["walkCadenceLeg"] - m["walkCadenceLeg"]) < 0.03  # the same walk for its size
    assert h["walkSlipMm"] <= 4.0 and h["walkAirFrames"] == 0


def test_the_gate_backs_the_head_turn_off_while_the_neck_folds(body):
    j, _ = body
    calls = []

    def folds(deltas):
        calls.append(len(deltas))
        return ["neck02"] if len(calls) in (3, 4) else []  # idle passes, walk passes, the head-turn folds twice

    _, m = C.build(j, RF.labels(), folds)
    assert m["headTurnRange"] == C.HEAD_RANGES[2] and m["idleArmDeg"] == C.ARMS[0] and m["walkStride"] == C.STRIDES[0]


# ---------------------------------------------------------------------------------------------------------------- hair

def _hair_rig(chains=1, links=4, step=0.05, gap=0.03):
    """A small rig for the carried hair: root, spine01 (the clavicles' parent), the clavicles, the head (joint at 1.6 m, the clavicles
    at 1.45 m), an `arm` joint (pivot at x = 0.14, 1.6 m up, where a sphere of skin hangs from it at 1.35 m) and `chains` chains of `links` links
    hanging from the head (the first at x = 0, 1 mm over `gap` apart), with a card down both sides of every link joining the chains
    that are neighbours. Returns the joints, the chains, the cards, the skin (a sphere weighing on `arm`) and a clip of `keys` keys."""
    import trimesh
    from anatomy.grow import hair as H

    names = ["root", "spine01", "clavicle.L", "clavicle.R", "head", "arm"]
    parents = [-1, 0, 1, 1, 1, 0]
    where = [(0, 1.0, 0), (0, 1.4, 0), (0.05, 1.45, 0), (-0.05, 1.45, 0), (0, 1.6, 0), (0.14, 1.6, 0)]
    members, built = [], []
    for c in range(chains):
        J = np.array([[c * gap, 1.55 - step * k, 0.0] for k in range(links + 1)])
        built.append(H.Chain(joints=J, stiffness=4.0, unit=1.0, drag=0.4, gravity=(0.0, 0.0, 0.0), hit=0.0))
        members.append(list(range(len(names), len(names) + links)))
        for k in range(links):
            names.append(f"h{c}_{k}")
            parents.append(4 if k == 0 else len(names) - 2)
            where.append(tuple(J[k]))
    bind = np.tile(np.eye(4), (len(names), 1, 1))
    bind[:, :3, 3] = np.array(where)
    j = R.Joints(tuple(names), np.array(parents), bind)
    h = C.HairChains(joints=members, chains=built, sphere_joints=np.zeros(0, np.int64), centres=np.zeros((0, 3)), radii=np.zeros(0),
                     head=4)

    class Cards:
        pass

    rings = [(c, k) for c in range(chains) for k in range(links + 1)]
    Cards.vertices = np.array([[c * gap + s * 0.012, 1.55 - step * k, 0.0] for c, k in rings for s in (-1, 1)])
    Cards.joint_ids = np.array([[members[c][min(k, links - 1)]] for c, k in rings for _ in (0, 1)])
    Cards.weights = np.ones((len(Cards.vertices), 1))
    quad = lambda c, k: [(2 * (c * (links + 1) + k) + i) for i in (0, 1, 2, 3)]
    faces = []
    for c in range(chains):
        for k in range(links):
            a, b, d, e = quad(c, k)
            faces += [[a, b, d], [b, e, d]]
    for c in range(chains - 1):  # a card between each pair of neighbouring chains
        for k in range(links):
            a = 2 * (c * (links + 1) + k) + 1
            b = 2 * ((c + 1) * (links + 1) + k)
            faces += [[a, b, a + 2], [b, b + 2, a + 2]]
    Cards.faces = np.array(faces)
    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    skin = (np.asarray(ball.vertices) + [0.14, 1.35, 0.0], np.asarray(ball.faces), np.full((len(ball.vertices), 1), 5),
            np.ones((len(ball.vertices), 1)))
    return j, h, Cards, skin


def _clip(j, keys=31, head_yaw=0.0, arm=0.0):
    """Keys that loop: the head turned by `head_yaw` radians about the vertical and back (a half sine), the `arm` joint turned by
    `arm` radians about z the same way."""
    s = np.sin(np.pi * np.arange(keys) / (keys - 1))
    deltas = np.tile(np.eye(3), (keys, len(j.names), 1, 1))
    for joint, axis, angle in ((4, "y", head_yaw), (5, "z", arm)):
        a = angle * s
        c, sn, z, o = np.cos(a), np.sin(a), 0 * a, 1 + 0 * a
        m = {"y": [c, z, sn, z, o, z, -sn, z, c], "z": [c, -sn, z, sn, c, z, z, z, o]}[axis]
        deltas[:, joint] = np.stack(m, axis=1).reshape(-1, 3, 3)
    return C.Clip("turn", np.arange(keys) / C.FPS, deltas, np.zeros((keys, 0)))


def test_hair_at_rest_is_a_fixed_point():
    j, h, cards, skin = _hair_rig(chains=2)
    held = _clip(j)
    held = C.Clip("held", held.times, np.tile(np.eye(3), (len(held.times), len(j.names), 1, 1)), held.morphs)
    baked, m = C.hair([held], j, h, cards=cards, skin=skin)
    assert m["held"]["tipMm"] < 1e-6 and m["held"]["targetMm"] < 1e-6 and m["held"]["pushMm"] == 0.0
    assert np.allclose(baked[0].deltas, held.deltas, atol=1e-9)


def test_hair_lying_on_the_back_stays_there_while_the_head_turns():
    j, h, cards, skin = _hair_rig(links=6)
    clip = _clip(j, head_yaw=np.radians(45.0))
    p = C._prepare(j, h, cards, skin)
    q = C._carried_targets(p, C.posed(j, clip), h.head)
    peak = len(q) // 2
    assert np.allclose(q[peak, 0, 0], p.joints[0, 0])  # the root is on the axis the head turns about ...
    top, low = 1, p.joints.shape[1] - 1  # ... a joint just below it turns with the head, one below the shoulder line not at all
    assert np.linalg.norm(q[peak, 0, top] - p.joints[0, top]) < 0.01 and np.allclose(q[peak, 0, low], p.joints[0, low])
    wide = C._prepare(*_hair_rig(links=6, gap=0.0)[:3], skin)
    wide.joints[0, 0, 0] = 0.05  # a root off the axis moves with the head, and its low joints do not
    moved = C._carried_targets(wide, C.posed(j, clip), h.head)
    assert np.linalg.norm(moved[peak, 0, 0] - wide.joints[0, 0]) > 0.02 and np.allclose(moved[peak, 0, low], wide.joints[0, low])


def test_a_link_keeps_its_length_whatever_it_is_asked():
    j, h, cards, skin = _hair_rig(chains=2, links=6)
    p = C._prepare(j, h, cards, skin)
    target = p.joints + np.random.default_rng(3).normal(0, 0.05, p.joints.shape)
    pts, dirs = C._rebuild(p, target)
    assert np.allclose(np.linalg.norm(np.diff(pts, axis=1), axis=2), p.length, atol=1e-12)
    assert np.allclose(pts[:, 0], target[:, 0])


def test_a_strand_against_a_moving_shoulder_is_pushed_out_and_not_through():
    pytest.importorskip("open3d")
    from anatomy.grow import hair as H

    j, h, cards, skin = _hair_rig(links=5)
    clip = _clip(j, arm=-0.36)  # the sphere swings in against the strand (10 mm into its cards) and back
    baked, m = C.hair([clip], j, h, cards=cards, skin=skin)
    sm = C.posed(j, baked[0])
    worst = 0.0
    for k in range(len(clip.times)):
        skin_v = R.lbs(skin[0], skin[2], skin[3], sm[k])
        hair_v = R.lbs(cards.vertices, cards.joint_ids, cards.weights, sm[k])
        worst = min(worst, float(H.Solid(skin_v, skin[1]).signed(hair_v).min()))
    assert worst > -0.005  # nothing is 5 mm in at any key (the carried strand is 10 mm in)
    assert m["turn"]["pushMm"] > 2.0 and m["turn"]["pushedShare"] > 0.0  # and it was the push that did it
    peak = len(clip.times) // 2
    assert R.lbs(np.array([[0.0, 1.35, 0.0]]), np.array([[h.joints[0][4]]]), np.ones((1, 1)), sm[peak])[0, 0] < -0.003  # out, away from the sphere


def test_hair_loops_close_and_neighbours_stay_within_the_stretch_limit():
    j, h, cards, skin = _hair_rig(chains=3, links=5)
    clip = _clip(j, head_yaw=np.radians(15.0))  # a turn of the head only: the cards between the chains are not asked to stretch
    baked, m = C.hair([clip], j, h, cards=cards, skin=skin)
    assert m["turn"]["loopDeg"] < 2.0
    d = baked[0].deltas
    assert np.allclose(d[0], d[-1], atol=1e-6)
    assert np.allclose(np.einsum("kbji,kbjl->kbil", d, d), np.eye(3), atol=1e-9)
    assert m["turn"]["stretch"] <= 1.25
    p = C._prepare(j, h, cards, skin)
    q = C._carried_targets(p, C.posed(j, clip), h.head)
    lag = C._lagged(p, q, 1.0 / C.FPS)
    assert np.allclose(lag[0], lag[-1]) and np.abs(lag - q).max() > 0.0  # the lag loops and is a lag


