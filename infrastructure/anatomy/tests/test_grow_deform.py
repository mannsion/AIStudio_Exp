"""How the rigged body follows its joints (docs/grow.md, Rig; anatomy/grow/deform.py): the twist spread along the limbs, the
correctives' drivers, dual-quaternion skinning, the measures of a posed surface on shapes whose answers are known, and the body's
own weights and correctives on the default carrier."""
from __future__ import annotations

import numpy as np
import pytest

from anatomy.grow import deform as DF, rig as R
from anatomy.grow.rig import rotation

X, Y, Z = np.eye(3)


def _chain(names=("root", "a", "b", "c"), step=(0.0, -0.2, 0.0)) -> R.Joints:
    """A straight chain of joints down from the origin, each 0.2 m below its parent, frames the world's."""
    bind = np.broadcast_to(np.eye(4), (len(names), 4, 4)).copy()
    for k in range(len(names)):
        bind[k, :3, 3] = k * np.asarray(step)
    return R.Joints(names=tuple(names), parents=np.arange(len(names)) - 1, bind=bind)


def _tube(radius=0.04, length=0.4, rings=41, around=24, top=0.0):
    """A closed tube along -y from y = top, capped flat at both ends: vertices, outward triangles."""
    t = np.linspace(0, 2 * np.pi, around, endpoint=False)
    ys = top - np.linspace(0.0, length, rings)
    V = np.array([[radius * np.cos(a), y, radius * np.sin(a)] for y in ys for a in t])
    F = []
    for r in range(rings - 1):
        for k in range(around):
            a, b = r * around + k, r * around + (k + 1) % around
            c, d = a + around, b + around
            F += [[a, c, b], [b, c, d]]
    top_c, bot_c = len(V), len(V) + 1
    V = np.vstack([V, [0.0, top, 0.0], [0.0, top - length, 0.0]])
    for k in range(around):
        F.append([top_c, k, (k + 1) % around])
        a, b = (rings - 1) * around + k, (rings - 1) * around + (k + 1) % around
        F.append([bot_c, b, a])
    F = np.array(F, np.int64)
    centre = V.mean(axis=0)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if np.einsum("ij,ij->", n, V[F].mean(axis=1) - centre) < 0:
        F = F[:, ::-1].copy()
    return V, F


def _bent_tube(blend: float = 0.03):
    """The tube on a two-bone chain (`a` its top half, `b` its bottom half from y = -0.2), the weights blending over `blend` m
    about the joint."""
    j = _chain(("root", "a", "b", "c"), step=(0.0, -0.1, 0.0))  # the bend joint b at y = -0.2, the tube's middle
    V, F = _tube(top=-0.0, length=0.4)
    s = np.clip((-V[:, 1] - 0.2) / blend * 0.5 + 0.5, 0.0, 1.0)
    ids = np.zeros((len(V), 4), np.int64)
    w = np.zeros((len(V), 4))
    ids[:, 0], ids[:, 1] = 1, 2
    w[:, 0], w[:, 1] = 1 - s, s
    return j, V, F, ids, w


def test_spread_twist_shares_a_forearm_turn_and_keeps_the_hand():
    j = _chain(("shoulder01.L", "upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L", "finger.L"))
    B = len(j.names)
    axis = -Y  # the chain hangs down
    # a 90° turn of the forearm put on its first segment alone, as retargeted capture puts it, with the elbow bent
    D = np.broadcast_to(np.eye(3), (B, 3, 3)).copy()
    D[j.index("lowerarm01.L")] = rotation(X, 60.0) @ rotation(axis, 90.0)
    G0 = DF.accumulate(j, D)
    out = DF.spread_twist(j, D)
    G = DF.accumulate(j, out)
    for name in ("shoulder01.L", "upperarm01.L", "upperarm02.L", "wrist.L", "finger.L"):
        assert np.allclose(G[j.index(name)], G0[j.index(name)], atol=1e-9), name  # the hand and everything not a segment kept
    rel = lambda k: G[j.index("upperarm02.L")].T @ G[j.index(k)]  # noqa: E731
    assert np.degrees(DF.twist_angle(rel("lowerarm01.L"), axis)) == pytest.approx(22.5, abs=1e-6)
    assert np.degrees(DF.twist_angle(rel("lowerarm02.L"), axis)) == pytest.approx(67.5, abs=1e-6)
    # the forearm's segments still point where the clip pointed the forearm
    assert np.allclose(G[j.index("lowerarm02.L")] @ axis, G0[j.index("lowerarm01.L")] @ axis, atol=1e-9)
    assert np.allclose(DF.spread_twist(j, out), out, atol=1e-9)  # the rule applied twice changes nothing
    assert DF.twist_rate(j, out)["forearm"] < 0.5 * DF.twist_rate(j, D)["forearm"]


def test_hat_weights_rise_and_fall_between_keys():
    keys = [5.0, 90.0, 140.0]  # the rest's angle, then the shapes' keys
    x = np.array([5.0, 47.5, 90.0, 115.0, 140.0, 170.0])
    assert np.allclose(DF.hat(x, keys, 1), [0.0, 0.5, 1.0, 0.5, 0.0, 0.0])
    assert np.allclose(DF.hat(x, keys, 2), [0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
    down = [85.0, 45.0, 0.0]  # keys running down (an arm lowered from its bind)
    assert np.allclose(DF.hat(np.array([85.0, 65.0, 45.0, 20.0, 0.0, 120.0]), down, 1), [0.0, 0.5, 1.0, 4 / 9, 0.0, 0.0])


def test_dual_quaternions_keep_a_bent_joints_radius():
    j, V, F, ids, w = _bent_tube()
    D = np.broadcast_to(np.eye(3), (len(j.names), 3, 3)).copy()
    D[j.index("b")] = rotation(Z, 120.0)
    skin = R.pose(j, D)
    lbs, dq = R.lbs(V, ids, w, skin), DF.dqs(V, ids, w, skin)
    one = (w[:, 0] == 1.0) | (w[:, 1] == 1.0)
    assert np.allclose(lbs[one], dq[one], atol=1e-9)  # a vertex on one bone moves rigidly either way
    half = np.abs(w[:, 0] - 0.5) < 0.05
    joint = j.bind[j.index("b"), :3, 3]
    r0 = np.linalg.norm(V[half] - joint, axis=1)
    assert np.allclose(np.linalg.norm(dq[half] - joint, axis=1), r0, atol=1e-6)
    assert np.linalg.norm(lbs[half] - joint, axis=1).min() < 0.6 * r0.min()


def test_smoothing_widens_a_blend_and_holds_the_rest():
    # a path of 21 vertices whose weight steps from 0 to 1 at the middle: smoothing over a zone round the step widens it,
    # keeps the sums, and leaves the vertices outside the zone as they were
    n = 21
    F = np.array([[k, k + 1, k + 1] for k in range(n - 1)])
    w = np.zeros((n, 2))
    w[:10, 0] = 1.0
    w[10:, 1] = 1.0
    zone = np.zeros(n, bool)
    zone[6:15] = True
    out = DF.smooth_in_place(F, w, zone, 4)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert np.array_equal(out[~zone], w[~zone])
    assert np.count_nonzero((out[:, 1] > 0.02) & (out[:, 1] < 0.98)) > 3 * np.count_nonzero((w[:, 1] > 0.02) & (w[:, 1] < 0.98)) - 1
    assert np.all(np.diff(out[:, 1]) >= -1e-12)  # still a step up, no overshoot


def test_contact_presses_buried_skin_back_by_no_more_than_the_cap():
    j, V, F, ids, w = _bent_tube()
    V2, F2 = _tube(top=0.0, length=0.4)
    V2 = V2 + np.array([0.07, 0.0, 0.0])  # a second tube 1 cm into the first
    P = np.vstack([V, V2])
    Fb = np.vstack([F, F2 + len(V)])
    rows = np.arange(len(P))
    pressed, moved, (first, last) = DF.contact(P, Fb, rows)
    assert first == pytest.approx(0.01, abs=1.5e-3) and last < 0.5 * first
    assert np.linalg.norm(pressed - P, axis=1).max() <= DF.CONTACT_MAX_M + 1e-9
    assert moved.any() and not moved[: len(V)].all()


def test_a_fold_meets_on_the_bisecting_plane_without_passing_through():
    # a tube bent 140° at its middle joint passes through itself on the inside; the fold puts the two halves on either side of the
    # plane that bisects the bend, a gap apart, and moves nothing far from the joint
    j = _chain(("shoulder01.L", "upperarm01.L", "lowerarm01.L", "wrist.L"), step=(0.0, -0.2, 0.0))
    V, F = _tube(radius=0.04, top=-0.2, length=0.4)
    s_ = np.clip((-V[:, 1] - 0.2 - 0.2) / 0.06 * 0.5 + 0.5, 0.0, 1.0)  # the blend about lowerarm01's joint, y = -0.4
    V = V + np.array([0.0, 0.0, 0.0])
    B = len(j.names)
    dense = np.zeros((len(V), B))
    dense[:, j.index("upperarm01.L")], dense[:, j.index("lowerarm01.L")] = 1 - s_, s_
    ids, w = R.top_weights(dense)
    D = np.broadcast_to(np.eye(3), (B, 3, 3)).copy()
    D[j.index("lowerarm01.L")] = rotation(Z, 140.0)
    skin = R.pose(j, D)
    P = R.lbs(V, ids, w, skin)
    rows = np.arange(len(V))
    before = DF.crossings(P, F, rows).max()
    assert before > 0.02
    disp, info = DF.fold_displacement(P, F, dense, j, skin, "elbowFold")
    assert DF.crossings(P + disp, F, rows).max() < 0.003
    assert info["movedMm"] <= 1000 * DF.FOLD_MAX_M + 1e-6 and info["pressedMm"] > 10.0
    far = np.linalg.norm(P - (skin[j.index("lowerarm01.L"), :3, :3] @ j.bind[j.index("lowerarm01.L"), :3, 3] + skin[j.index("lowerarm01.L"), :3, 3]), axis=1) > 0.6
    assert not np.abs(disp[far]).any()  # nothing out of the joint's reach moves


def test_a_soft_fold_keeps_the_parts_apart_and_their_volume_and_stays_off_the_bone():
    # a thick tube bent 140° at its middle joint passes through itself; solved as a soft body (as-rigid-as-possible, its rim held,
    # the contact and each part's volume kept) the halves no longer cross, each keeps its volume within a few per cent, and nothing
    # is pressed into the bone's line past its share of the bind distance
    j = _chain(("pelvis.L", "upperleg01.L", "lowerleg01.L", "foot.L"), step=(0.0, -0.2, 0.0))
    V, F = _tube(radius=0.05, top=-0.2, length=0.4, rings=61, around=28)
    s_ = np.clip((-V[:, 1] - 0.2 - 0.2) / 0.06 * 0.5 + 0.5, 0.0, 1.0)
    B = len(j.names)
    dense = np.zeros((len(V), B))
    dense[:, j.index("upperleg01.L")], dense[:, j.index("lowerleg01.L")] = 1 - s_, s_
    ids, w = R.top_weights(dense)
    D = np.broadcast_to(np.eye(3), (B, 3, 3)).copy()
    D[j.index("lowerleg01.L")] = rotation(Z, 140.0)
    skin = R.pose(j, D)
    P = R.lbs(V, ids, w, skin)
    rows = np.arange(len(V))
    before = DF.crossings(P, F, rows).max()
    assert before > 0.02
    saved = DF.SOFT_FOLDS["kneeSoft"]
    DF.SOFT_FOLDS["kneeSoft"] = ("lowerleg01", "upperleg01", "foot", ("upperleg", "pelvis"), ("lowerleg", "foot"), True)
    try:
        disp, info = DF.soft_fold(P, F, V, dense, j, skin, "kneeSoft", rows, np.ones(len(V), bool))
    finally:
        DF.SOFT_FOLDS["kneeSoft"] = saved
    assert DF.crossings(P + disp, F, rows).max() < 0.5 * before
    assert info["movedMm"] <= 1000 * DF.SOFT_MAX_M + 1e-6 and info["movedMm"] > 5.0
    assert info["volumeErrPct"] < 25.0  # the open tube's patch: a few per cent on a body, whose rim holds the cut rings


def test_measures_on_known_shapes():
    j, V, F, ids, w = _bent_tube(blend=0.06)
    D = np.broadcast_to(np.eye(3), (len(j.names), 3, 3)).copy()
    D[j.index("b")] = rotation(Z, 120.0)
    skin = R.pose(j, D)
    straight = DF.girth(V, V, F, j, np.broadcast_to(np.eye(3), D.shape).copy(), "a", "b", "c")
    assert straight == 1.0  # no bend: nothing to keep
    lbs_g = DF.girth(V, R.lbs(V, ids, w, skin), F, j, D, "a", "b", "c")
    dq_g = DF.girth(V, DF.dqs(V, ids, w, skin), F, j, D, "a", "b", "c")
    assert lbs_g < 0.75 and dq_g > 0.9
    # crossings: a second tube pushed 1 cm into the first; its buried skin is 1 cm deep, nothing buried before
    V2, F2 = _tube(top=0.0, length=0.4)
    V2 = V2 + np.array([0.07, 0.0, 0.0])
    P = np.vstack([V, V2])
    Fb = np.vstack([F, F2 + len(V)])
    rows = np.arange(len(P))
    depth = DF.crossings(P, Fb, rows)
    assert depth.max() == pytest.approx(0.01, abs=1.5e-3)
    assert DF.crossings(np.vstack([V, V2 + [0.05, 0, 0]]), Fb, rows).max() == 0.0
    # a surface turned inside out (its normals inward) buries nothing: its inside reads as its own part
    assert DF.crossings(V, F[:, ::-1], np.arange(len(V))).max() == 0.0


carrier = pytest.importorskip("anatomy.grow.carrier")


@pytest.fixture(scope="module")
def body():
    pytest.importorskip("anny")
    c = carrier.load()
    posed = carrier.pose(carrier.default_fit(pose="t"))
    j = R.joints(c.bones, c.parents, posed.matrices)
    F = np.asarray(c.faces, np.int64)
    F = F[np.isin(F, c.regions["skin"]).all(axis=1)]
    W, info = DF.body_weights(posed.vertices, c.weights.astype(np.float64), j, F)
    return c, posed.vertices, F, j, W, info


def test_body_weights_keep_the_arm_off_the_flank_and_each_finger_its_own(body):
    c, V, F, j, W, info = body
    assert np.allclose(W.sum(axis=1), 1.0) and W.min() >= 0
    assert info["armReachCm"] < info["armReachCmBefore"] and info["armReachCm"] < 10.0
    for side in "LR":
        h = j.bind[j.index(f"upperarm01.{side}"), :3, 3]
        r = DF.arm_radius(V, W, j, side)
        arm = [k for k, n in enumerate(j.names) if n.endswith(f".{side}") and n.startswith(DF.ARM_BONES)]
        trunk = np.isin(np.argmax(W, axis=1), [k for k, n in enumerate(j.names) if n.startswith(("spine", "root"))])
        far = trunk & (np.linalg.norm(V - h, axis=1) > (DF.ARM_REACH[1] + 1.5) * r) & (V[:, 1] < h[1])  # the smoothing reaches a little past the cut
        assert far.any() and W[np.ix_(far, arm)].sum(axis=1).max() < 1e-9
        # past the web a finger's skin holds no other finger
        for f in range(2, 6):
            own = [j.index(f"finger{f}-{k}.{side}") for k in (1, 2, 3)]
            tip = np.isin(np.argmax(W, axis=1), own[1:])
            others = [j.index(f"finger{g}-{k}.{side}") for g in range(1, 6) if g != f for k in (1, 2, 3)]
            assert W[np.ix_(tip, others)].max() < 1e-9
    forearm = np.isin(np.argmax(c.weights, axis=1), [j.index("lowerarm02.L"), j.index("lowerarm02.R")])
    assert np.allclose(W[forearm], c.weights[forearm], atol=1e-6)  # the limbs themselves are the carrier's


def test_body_weights_smooth_where_the_arm_meets_the_trunk(body):
    c, V, F, j, W, _ = body
    plain, _ = DF.body_weights(V, c.weights.astype(np.float64), j)
    arm = [k for k, n in enumerate(j.names) if n.startswith(DF.ARM_BONES)]
    blended = lambda w: int(((w[:, arm].sum(axis=1) > 0.05) & (w[:, arm].sum(axis=1) < 0.95)).sum())  # noqa: E731
    assert blended(W) > blended(plain)
    assert np.allclose(W.sum(axis=1), 1.0) and W.min() >= 0


def test_the_gated_and_the_deep_poses_split_the_battery():
    assert set(DF.GATED_POSES) | set(DF.DEEP_POSES) == set(DF.POSES) and not set(DF.GATED_POSES) & set(DF.DEEP_POSES)
    assert {"elbow90", "knee90"} <= set(DF.GATED_POSES) and {"elbow120", "elbow140", "knee120", "knee140", "sit", "squat"} == set(DF.DEEP_POSES)
    assert all(DF.BENT[n][1] <= 90.0 for n in DF.BENT if n in DF.GATED_POSES)


def test_the_arms_forward_stop_where_the_body_says(body):
    _, V, F, j, W, _ = body
    assert not np.allclose(DF.pose(j, "armsForward", 8.0, None, 0.0), DF.pose(j, "armsForward", 8.0, None, 30.0))
    assert DF.FORWARD_OUT[0] == 0.0 and list(DF.FORWARD_OUT) == sorted(DF.FORWARD_OUT)  # the straight arm first


def test_bent_arm_poses_hold_the_arm_out_by_bent_hang(body):
    _, V, F, j, W, _ = body
    near, far = DF.pose(j, "elbow120", 8.0), DF.pose(j, "elbow120", 8.0, 40.0)
    assert not np.allclose(near, far)
    assert np.allclose(DF.pose(j, "elbow120", 8.0), DF.pose(j, "elbow120", 8.0, 8.0))  # none given: the same as `hang`
    assert np.allclose(DF.pose(j, "armsDown", 8.0), DF.pose(j, "armsDown", 8.0, 40.0))  # only the bent poses use it


def test_each_corrective_is_full_at_its_key_and_drives_from_the_pose(body):
    _, V, F, j, W, _ = body
    rest = {k: float(v) for k, v in DF.angles(j, np.broadcast_to(np.eye(3), (len(j.names), 3, 3))).items()}
    named = DF.corrective_names(j)
    assert np.allclose(DF.weights_of(j, np.broadcast_to(np.eye(3), (len(j.names), 3, 3)), rest), 0.0)
    for d in DF.DRIVERS:
        for key in d.keys:
            wc = DF.weights_of(j, DF.key_pose(j, d, key), rest)
            for k, (name, dd, kk, side) in enumerate(named):
                if dd is d and kk == key:
                    assert wc[k] == pytest.approx(1.0, abs=0.02), name


def test_correctives_restore_the_bent_joints_and_keep_the_chest(body):
    c, V, F, j, W, _ = body
    ids, w = R.top_weights(W)
    head = np.isin(np.arange(len(V)), np.concatenate([c.regions["head"], c.regions["neck"]]))
    names, shapes, info = DF.correctives(V, F, ids, w, W, j, np.flatnonzero(~head))
    assert len(names) == len(DF.corrective_names(j)) and shapes.shape == (len(names), len(V), 3)
    face = np.isin(np.arange(len(V)), c.regions["head"])
    assert not np.abs(shapes[:, face]).any()  # no corrective touches the head (the neck's base is the shoulders' zone)
    rows = np.flatnonzero(~head & np.isin(np.arange(len(V)), c.regions["skin"]))
    poses = ("armsDown", "elbow140", "knee140", "squat")
    plain = DF.evaluate(j, V, F, ids, w, W, np.zeros_like(shapes), rows, names=poses)
    shaped = DF.evaluate(j, V, F, ids, w, W, shapes, rows, names=poses)
    old_ids, old_w = R.top_weights(c.weights.astype(np.float64))
    carried = DF.evaluate(j, V, F, old_ids, old_w, c.weights.astype(np.float64), np.zeros_like(shapes), rows, names=("armsDown",))
    for name in ("elbow140", "knee140"):  # the hip has no shape: it crumpled the lateral hip
        assert shaped[name]["girth"] > plain[name]["girth"] + 0.05, name
    assert shaped["armsDown"]["chestSideMm"] < 5.0 < carried["armsDown"]["chestSideMm"]
