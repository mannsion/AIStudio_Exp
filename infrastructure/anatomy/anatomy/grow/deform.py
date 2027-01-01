"""How the rigged body follows its joints (docs/grow.md, Rig): weights that belong to this body, the twist carried along the
limbs, and corrective shapes driven by the joints' angles; and the measures of how the surface holds its form in a pose. All of
it stays plain glTF: joints, four weights a vertex, morph targets whose weights the clips key, so any viewer plays it.

Weights (`body_weights`): the carrier's dense weights, corrected where they are plainly wrong for this body.
- The arm on the trunk: the carrier lets the upper arm hold the chest's side and the flank down to 11 to 18 cm under the shoulder
  joint (up to 36 %), so a lowered arm drags the ribs with it and turns the armpit over. A vertex keeps arm weight only within ARM_REACH of this body's own upper-arm radius from the
  shoulder joint, fading to none (smoothly), outside the arm's own tube (ARM_TUBE, where the armpit's crease and the shoulder's
  top are); what the arm gives up goes to the trunk bones the vertex already has.
- The fingers: a finger's skin past its web is held by its own finger's bones only (the carrier gives 254 finger vertices a side
  5 to 42 % of the next finger, so a fist drags each finger into its neighbour); the weight on another finger's bones goes to
  the bone of this finger that holds the vertex most, fading in over WEB of the proximal phalanx.
- The blend where the arm meets the trunk is smoothed over the surface (SHOULDER_SMOOTH passes over the vertices that blend arm
  and trunk, widened by SHOULDER_RINGS): a lowered arm turns the skin there by 80° or more, and a blend that changes within a
  centimetre folds the armpit's back whatever else is done (the fold seen from outside fell from 7 cm² to none on the goblin
  and the alien).
Then the weights are cut to four (rig.top_weights).

Twist (`spread_twist`): the segment bones the carrier has carry a limb's twist along it. For each chain of TWIST_CHAINS, per
frame: τ = the twist of the chain's end relative to the chain's parent about the chain's bind axis (swing-twist), and each
segment is set to the parent's rotation times the chain's swing times a twist of share × τ, the end's own rotation kept, so the
hand and the foot are where the clip put them. This is the rule any animation source applies (`TWIST_RULE`, in the file's extras).

Correctives (`correctives`, `weights_of`): what linear blending loses at the shoulder, elbow, knee and (not yet) hip, put back by morph
targets. Each shape is full at one key of its joint's angle (`DRIVERS`: elbow and knee bend, the arm's
elevation and its reach forward), falling to nothing at the neighbouring keys (a hat: the weight any runtime computes from the
joint's angle, stated in the file's extras as `CORRECTIVE_RULE`; the elbow's and knee's shapes are given 0.3 of the dual-quaternion correction: full strength left a shard under the elbow and a
pointed kneecap). A shape is made offline on this body: the key pose skinned with
the shapes made before it, against the same pose skinned by dual quaternions (`dqs`: each vertex moved by its joints' rigid
motions blended as one rigid motion, so a vertex between two turned bones turns about the joint and keeps its distance from it,
where linear blending pulls it in: the flat elbow cap, the knee's), the difference smoothed over the joint's
zone (`smooth_in`: it fades to nothing at the zone's edge and dual quaternions' own bulges are eased), taken back through each
vertex's blended map to the bind pose (glTF applies the targets before the skinning), split between the sides by each side's
share of the vertex's weight, and stored sparse. Where skin meets skin at a key (the hanging arm on the flank, the
thigh on the belly, a fist's fingers; the elbow and the knee press nothing: their presses folded and shed shards) the surface is pressed back (`contact`: each buried vertex half way
to the surface it passed through, the push spread over its neighbours, never past CONTACT_MAX_M, only near the shape's own
joint, never on a finger or a toe except for the fist's own shape). The moves are capped (DQS_MAX_M toward the dual quaternions'
place, BIND_MAX_M at the bind for the elbow's shapes) because a few vertices carried 6 to 10 cm folded the gluteal cleft and the
inner elbow. (A surface relaxed as-rigid-as-possible was tried first and buckles: a bent
joint's inner side has more surface than room, and the free band shifted 4 to 6 cm off the bones.)

Measures (`measure`): of a posed surface, the folds (rig.turned_over) and how deep it goes through itself (`crossings`); of a bent
joint, the limb's cross-section against its rest (`girth`); of a lowered arm, how far the chest's side moved with it (`chest_side`);
of a twist, how fast it turns along the limb (`twist_rate`). POSES are the range a person moves in that every body is held to.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anatomy.grow import rig as R
from anatomy.grow.rig import Joints, rotation

X, Y, Z = np.eye(3)

# ---------------------------------------------------------------------------------------------------------------- weights

ARM_BONES = ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist", "finger", "metacarpal")
TRUNK_BONES = ("root", "spine", "clavicle", "shoulder01", "pelvis", "neck")
# a trunk vertex keeps the arm's weight within ARM_REACH[0] × the upper arm's radius of the shoulder joint and none past ARM_REACH[1]
# (the armpit's hollow is about one radius under the joint; the carrier reached 2.5 to 4 radii down the flank)
ARM_REACH = (1.0, 2.0)
# the arm's own tube, where the reach does not apply: within ARM_TUBE radii of the arm's axis (fading out to the second), from
# ARM_TUBE_T radii before the shoulder joint along it (fading in to the second): the armpit's crease and the shoulder's top
ARM_TUBE = (1.3, 1.8)
ARM_TUBE_T = (-0.3, 0.2)
ARM_NEAR = (0.3, 0.5)  # of the upper arm's length along it: the reach applies up to the first, not past the second
SHOULDER_SMOOTH = 5  # passes smoothing the weights where the arm meets the trunk
SHOULDER_RINGS = 2   # rings about the vertices that blend arm and trunk that the smoothing may widen into
WEB = (0.3, 0.6)  # of the proximal phalanx: a finger's skin is its own from here (none before WEB[0], all after WEB[1])


def _smooth(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """0 at a, 1 at b, smooth between (a > b allowed)."""
    s = np.clip((np.asarray(x, np.float64) - a) / (b - a), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def arm_radius(V: np.ndarray, dense: np.ndarray, j: Joints, side: str) -> float:
    """The upper arm's radius (metres): the median distance from the bone's axis of the skin the upper arm holds most, over the
    middle of its length."""
    h, e = j.bind[j.index(f"upperarm01.{side}"), :3, 3], j.bind[j.index(f"lowerarm01.{side}"), :3, 3]
    length = float(np.linalg.norm(e - h))
    a = (e - h) / length
    held = np.isin(np.argmax(dense, axis=1), [j.index(f"upperarm01.{side}"), j.index(f"upperarm02.{side}")])
    t = (V[held] - h) @ a
    mid = (t > 0.3 * length) & (t < 0.7 * length)
    if not mid.any():
        raise ValueError(f"No skin is held by the {side} upper arm.")
    radial = (V[held][mid] - h) - np.outer(t[mid], a)
    return float(np.median(np.linalg.norm(radial, axis=1)))


def body_weights(V: np.ndarray, dense: np.ndarray, j: Joints, F: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float]]:
    """This body's dense weights (N, B) from the carrier's (module docstring, Weights) and what changed: `armMoved` the most arm
    weight a trunk vertex gave up, `armReachCm` how far below the shoulder joint a trunk vertex still holds 5 % of the arm, before
    and after, `fingerMoved` the most weight a finger vertex took back from another finger. With the surface's triangles `F` the
    weights where the arm meets the trunk are smoothed over it (SHOULDER_SMOOTH): a lowered arm turns the skin there by 80° or
    more, and a blend that changes within a centimetre folds the armpit's back."""
    W = np.array(dense, np.float64, copy=True)
    names = j.names
    info: dict[str, float] = {"armMoved": 0.0, "fingerMoved": 0.0, "armReachCmBefore": 0.0, "armReachCm": 0.0}
    for side in "LR":
        arm = np.array([n.endswith(f".{side}") and n.startswith(ARM_BONES) for n in names])
        trunk = np.array([n.startswith(TRUNK_BONES) for n in names])
        r = arm_radius(V, dense, j, side)
        h, e = j.bind[j.index(f"upperarm01.{side}"), :3, 3], j.bind[j.index(f"lowerarm01.{side}"), :3, 3]
        a = (e - h) / np.linalg.norm(e - h)
        t = (V - h) @ a
        d = np.linalg.norm(V - h, axis=1)
        radial = np.linalg.norm((V - h) - np.outer(t, a), axis=1)
        tube = _smooth(radial, ARM_TUBE[1] * r, ARM_TUBE[0] * r) * _smooth(t, ARM_TUBE_T[0] * r, ARM_TUBE_T[1] * r)
        length = float(np.linalg.norm(e - h))
        near = _smooth(t, ARM_NEAR[1] * length, ARM_NEAR[0] * length)  # the elbow and below are the arm's own whatever their place
        keep = 1.0 - near * (1.0 - tube) * _smooth(d, ARM_REACH[0] * r, ARM_REACH[1] * r)
        on_arm = W[:, arm].sum(axis=1)
        trunk_w = W[:, trunk].sum(axis=1)
        below = h[1] - V[:, 1]
        held = (on_arm > 0.05) & np.isin(np.argmax(W, axis=1), np.flatnonzero(trunk))
        info["armReachCmBefore"] = max(info["armReachCmBefore"], 100 * float(below[held].max()) if held.any() else 0.0)
        cut = on_arm * (1.0 - keep)
        rows = np.flatnonzero(cut > 1e-9)
        if len(rows):
            W[np.ix_(rows, np.flatnonzero(arm))] *= keep[rows, None]
            give = cut[rows]
            has = trunk_w[rows] > 1e-9
            spread = np.where(has[:, None], W[np.ix_(rows, np.flatnonzero(trunk))] / np.maximum(trunk_w[rows, None], 1e-12), 0.0)
            spread[~has, list(np.flatnonzero(trunk)).index(j.index("spine01"))] = 1.0
            W[np.ix_(rows, np.flatnonzero(trunk))] += give[:, None] * spread
            info["armMoved"] = max(info["armMoved"], float(give.max()))
        on_arm = W[:, arm].sum(axis=1)
        held = (on_arm > 0.05) & np.isin(np.argmax(W, axis=1), np.flatnonzero(trunk))
        info["armReachCm"] = max(info["armReachCm"], 100 * float(below[held].max()) if held.any() else 0.0)
        # fingers: past the web, a finger's skin is its own
        owner = np.argmax(W, axis=1)
        for f in range(1, 6):
            mine = [f"finger{f}-{k}.{side}" for k in (1, 2, 3)]
            if not all(n in names for n in mine[:2]):
                continue
            ids = [j.index(n) for n in mine if n in names]
            rows = np.flatnonzero(np.isin(owner, ids))
            if not len(rows):
                continue
            base, nxt = j.bind[ids[0], :3, 3], j.bind[ids[1], :3, 3]
            phalanx = float(np.linalg.norm(nxt - base))
            along = (V[rows] - base) @ ((nxt - base) / phalanx) / phalanx
            own = _smooth(along, WEB[0], WEB[1])
            for g in range(1, 6):
                if g == f:
                    continue
                for k in (1, 2, 3):
                    other = f"finger{g}-{k}.{side}"
                    if other not in names:
                        continue
                    o = j.index(other)
                    moved = W[rows, o] * own
                    W[rows, o] -= moved
                    W[rows, owner[rows]] += moved  # to the bone of this finger that holds the vertex most
                    if len(moved):
                        info["fingerMoved"] = max(info["fingerMoved"], float(moved.max()))
    if F is not None and SHOULDER_SMOOTH:
        arms = np.array([n.startswith(ARM_BONES) for n in names])
        on_arm = W[:, arms].sum(axis=1)
        blend = (on_arm > 0.02) & (on_arm < 0.98) & (W[:, [k for k, n in enumerate(names) if n.startswith(TRUNK_BONES)]].sum(axis=1) > 0.02)
        zone = _rings(F, blend, SHOULDER_RINGS)
        W = smooth_in_place(F, W, zone, SHOULDER_SMOOTH)
    W /= W.sum(axis=1, keepdims=True)
    return W, info


def smooth_in_place(F: np.ndarray, values: np.ndarray, zone: np.ndarray, iters: int) -> np.ndarray:
    """Values (N, K) smoothed over the zone's vertices (each step half way to its neighbours' mean), the rest held as they are."""
    import scipy.sparse as sp

    n = len(values)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    x = np.array(values, np.float64, copy=True)
    for _ in range(iters):
        x[zone] = 0.5 * x[zone] + 0.5 * ((A @ x) / deg[:, None])[zone]
    return x


# ---------------------------------------------------------------------------------------------------------------- twist

# (parent, segments, end, shares): the end's twist about the chain's axis (the first segment's head to the end's, at the bind)
# relative to the parent, given to each segment by its share; a share of 1 on the end itself leaves it as the clip has it. The
# forearm's turn happens along it (the radius about the ulna), little at the elbow, all at the wrist: its two segments, each
# holding about a half of its length, take a quarter and three quarters; the humerus and the femur turn as one bone inside their
# flesh, the skin at the shoulder and the hip following half.
TWIST_CHAINS = (
    ("shoulder01", ("upperarm01",), "upperarm02", (0.5,)),
    ("upperarm02", ("lowerarm01", "lowerarm02"), "wrist", (0.25, 0.75)),
    ("pelvis", ("upperleg01",), "upperleg02", (0.5,)),
    ("upperleg02", ("lowerleg01", "lowerleg02"), "foot", (0.25, 0.75)),
)
TWIST_RULE = ("Per frame and chain (parent, segments, end, shares): tau = the twist of the end's rotation relative to the parent's "
              "about the chain's bind axis (swing-twist, the first segment's head to the end's head); each segment's world rotation = "
              "parent's × the swing of the first segment (relative to the parent, its twist about the axis removed) × a turn of "
              "share × tau about the axis; the end keeps its own rotation.")


def _axis_angle(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rotations (..., 3, 3) about a fixed unit axis by angles in radians (...)."""
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    t = np.asarray(angle, np.float64)[..., None, None]
    return np.eye(3) + np.sin(t) * k + (1.0 - np.cos(t)) * (k @ k)


def twist_angle(m: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """The twist (radians, (-pi, pi]) of rotations (..., 3, 3) about a unit axis (swing-twist decomposition)."""
    q = R.quaternions(m)
    return 2.0 * np.arctan2(q[..., :3] @ axis, q[..., 3])


def accumulate(j: Joints, deltas: np.ndarray) -> np.ndarray:
    """World-axis accumulated rotations G (..., B, 3, 3) of per-joint deltas: G_j = G_parent D_j."""
    G = np.empty_like(deltas)
    for b, p in enumerate(j.parents):
        G[..., b, :, :] = deltas[..., b, :, :] if p < 0 else G[..., p, :, :] @ deltas[..., b, :, :]
    return G


def to_deltas(j: Joints, G: np.ndarray) -> np.ndarray:
    """Per-joint deltas of accumulated rotations: D_j = G_parent^T G_j."""
    D = np.empty_like(G)
    for b, p in enumerate(j.parents):
        D[..., b, :, :] = G[..., b, :, :] if p < 0 else np.swapaxes(G[..., p, :, :], -1, -2) @ G[..., b, :, :]
    return D


def _chains(j: Joints):
    for side in "LR":
        for parent, segs, end, shares in TWIST_CHAINS:
            names = [f"{parent}.{side}" if f"{parent}.{side}" in j.names else parent] + [f"{s}.{side}" for s in segs] + [f"{end}.{side}"]
            if not all(n in j.names for n in names):
                continue
            p, *s, e = (j.index(n) for n in names)
            axis = j.bind[e, :3, 3] - j.bind[s[0], :3, 3]
            yield side, p, s, e, axis / np.linalg.norm(axis), shares


def spread_twist(j: Joints, deltas: np.ndarray) -> np.ndarray:
    """Deltas (..., B, 3, 3) with every chain's twist spread over its segments (TWIST_RULE); every other joint's world rotation,
    the chains' ends included, unchanged."""
    G = accumulate(j, np.asarray(deltas, np.float64))
    for _, p, segs, e, axis, shares in _chains(j):
        gp = G[..., p, :, :]
        tau = twist_angle(np.swapaxes(gp, -1, -2) @ G[..., e, :, :], axis)
        first = np.swapaxes(gp, -1, -2) @ G[..., segs[0], :, :]
        swing = first @ _axis_angle(axis, -twist_angle(first, axis))
        for s, share in zip(segs, shares):
            G[..., s, :, :] = gp @ swing @ _axis_angle(axis, share * tau)
    return to_deltas(j, G)


def twist_rate(j: Joints, deltas: np.ndarray) -> dict[str, float]:
    """Per chain kind (`forearm`, `upperArm`, `thigh`, `shin`), the fastest a twist turns along the limb in a pose (°/cm, the
    worst frame and side): each segment's twist relative to the chain's parent placed at its span's middle (the parent's at 0
    at the first segment's head; the end's at the middle of its span when it is a segment of the limb, the upper arm's and the
    thigh's second, else at its head), the largest step between neighbours over the distance between them."""
    G = accumulate(j, np.asarray(deltas, np.float64).reshape((-1,) + np.shape(deltas)[-3:]))
    kinds = {"upperarm01": "upperArm", "lowerarm01": "forearm", "upperleg01": "thigh", "lowerleg01": "shin"}
    span_end = {"upperarm02": "lowerarm01", "upperleg02": "lowerleg01"}  # an end that is a segment of the limb holds a span
    out: dict[str, float] = {}
    heads = j.bind[:, :3, 3]
    for _, p, segs, e, axis, _ in _chains(j):
        gp = G[:, p]
        places, turns = [float(heads[segs[0]] @ axis)], [np.zeros(len(G))]
        bounds = [heads[s] @ axis for s in segs] + [heads[e] @ axis]
        for k, s in enumerate(segs):
            places.append(0.5 * float(bounds[k] + bounds[k + 1]))
            turns.append(twist_angle(np.swapaxes(gp, -1, -2) @ G[:, s], axis))
        base_name, side = j.names[e].split(".")
        nxt = f"{span_end[base_name]}.{side}" if base_name in span_end else None
        places.append(0.5 * float(bounds[-1] + heads[j.index(nxt)] @ axis) if nxt in j.names else float(bounds[-1]))
        turns.append(twist_angle(np.swapaxes(gp, -1, -2) @ G[:, e], axis))
        rate = 0.0
        for k in range(len(places) - 1):
            step = np.abs((turns[k + 1] - turns[k] + np.pi) % (2 * np.pi) - np.pi)
            rate = max(rate, float(np.degrees(step).max()) / max(100 * abs(places[k + 1] - places[k]), 1e-6))
        name = kinds[j.names[segs[0]].split(".")[0]]
        out[name] = max(out.get(name, 0.0), rate)
    return out


# ---------------------------------------------------------------------------------------------------------------- correctives


@dataclass(frozen=True)
class Driver:
    """A joint angle a shape is driven by: `kind` (`elbow`, `knee`: the bend between the two bones; `hip`: the thigh's flexion
    forward in the pelvis's frame; `armDown`, `armUp`: the upper arm's elevation from hanging in the chest's frame; `armForward`:
    its angle in front of the chest's side plane; `fist`: the fingers' mean bend), the keys (degrees) a shape is full at, and
    where the first rises from: the rest's angle, or `start` (the fist's shape is nothing in a relaxed hand)."""
    kind: str
    keys: tuple[float, ...]
    start: float | None = None


# the shapes, made in this order (each on the pose with those before it applied): bends first, the shoulder after (no hip shape: it crumpled the lateral hip in a squat).
# Keys lie closer where skin starts to meet skin (the hanging arm on the flank, the calf on the thigh, the thigh on the belly): a
# shape holds the contact pressed at its own angle, and between two keys the shapes blend linearly, so a press made at one angle
# shows at the next only as much as the two are alike
DRIVERS = (
    Driver("elbow", (70.0, 110.0, 145.0)),
    Driver("knee", (70.0, 110.0, 145.0)),
    Driver("elbowFold", (70.0, 90.0, 105.0, 120.0, 140.0, 150.0), start=50.0),  # the forearm against the upper arm
    Driver("kneeSoft", (100.0, 120.0, 140.0), start=60.0),  # the calf against the thigh
    Driver("hipSoft", (90.0, 125.0), start=50.0),           # the whole body sitting and squatting: belly, thigh, buttock, calf
    Driver("armDown", (45.0, 25.0, 8.0)),
    Driver("armUp", (170.0,)),
    Driver("armForward", (90.0,)),
    Driver("fist", (185.0,), start=120.0),  # a relaxed hand bends its fingers 35 to 60°, a fist 185°
)
CORRECTIVE_RULE = ("A shape named corr_<kind><key>_<side> is full when its joint's angle (degrees) is at its key and falls linearly "
                   "to nothing at the neighbouring keys of its kind (keysDeg: the first is where the first shape rises from, the "
                   "rest's angle or a start; past the last key it stays full). Angles from the posed bones' directions (head to the next joint's head) in world axes: elbow = "
                   "the angle between upperarm01 and lowerarm01; knee = between upperleg01 and lowerleg01; hip = the thigh's "
                   "(upperleg01's) direction in the root joint's frame, atan2(forward, down); armDown and armUp = the upper arm's "
                   "(upperarm01's) direction in spine01's frame, its angle from straight down; armForward = its angle in front of the "
                   "chest's side plane, asin(forward); fist = the mean over fingers 2 to 5 of the bend at the knuckle (the metacarpal's "
                   "direction, wrist to finger<f>-1, against finger<f>-1's) plus the bend at the middle joint (finger<f>-1's against "
                   "finger<f>-2's).")
CORR_PREFIX = "corr_"
CORR_ZERO_M = 1e-4  # a corrective's offset under a tenth of a millimetre is none (stored sparse)


def corrective_names(j: Joints) -> list[tuple[str, Driver, float, str]]:
    """(name, driver, key, side) of every corrective a rig with these joints gets."""
    out = []
    for d in DRIVERS:
        for key in d.keys:
            for side in "LR":
                out.append((f"{CORR_PREFIX}{d.kind}{key:g}_{side}", d, key, side))
    return out


def _dir(j: Joints, G: np.ndarray, a: str, b: str) -> np.ndarray:
    """The posed direction (..., 3) of the bone from joint a's head to joint b's head."""
    ia, ib = j.index(a), j.index(b)
    v = j.bind[ib, :3, 3] - j.bind[ia, :3, 3]
    return G[..., ia, :, :] @ (v / np.linalg.norm(v))


def angles(j: Joints, deltas: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """Each driver's angle (degrees, per frame of deltas (..., B, 3, 3)) by (kind, side) (CORRECTIVE_RULE)."""
    G = accumulate(j, np.asarray(deltas, np.float64))
    out = {}

    def between(u, v):
        return np.degrees(np.arccos(np.clip(np.einsum("...i,...i->...", u, v), -1.0, 1.0)))

    for s in "LR":
        out[("elbow", s)] = between(_dir(j, G, f"upperarm01.{s}", f"lowerarm01.{s}"), _dir(j, G, f"lowerarm01.{s}", f"wrist.{s}"))
        out[("knee", s)] = between(_dir(j, G, f"upperleg01.{s}", f"lowerleg01.{s}"), _dir(j, G, f"lowerleg01.{s}", f"foot.{s}"))
        out[("elbowFold", s)], out[("kneeSoft", s)] = out[("elbow", s)], out[("knee", s)]
        thigh = np.einsum("...ji,...j->...i", G[..., j.index("root"), :, :], _dir(j, G, f"upperleg01.{s}", f"lowerleg01.{s}"))
        out[("hip", s)] = out[("hipSoft", s)] = np.degrees(np.arctan2(thigh[..., 2], -thigh[..., 1]))
        arm = np.einsum("...ji,...j->...i", G[..., j.index("spine01"), :, :], _dir(j, G, f"upperarm01.{s}", f"lowerarm01.{s}"))
        out[("armDown", s)] = out[("armUp", s)] = np.degrees(np.arccos(np.clip(-arm[..., 1], -1.0, 1.0)))
        out[("armForward", s)] = np.degrees(np.arcsin(np.clip(arm[..., 2], -1.0, 1.0)))
        curls = []
        for f in range(2, 6):
            chain = [f"wrist.{s}"] + [f"finger{f}-{k}.{s}" for k in (1, 2, 3)]
            if not all(n in j.names for n in chain):
                continue
            d = [_dir(j, G, a, b) for a, b in zip(chain[:-1], chain[1:])]
            curls.append(between(d[0], d[1]) + between(d[1], d[2]))
        out[("fist", s)] = np.mean(curls, axis=0) if curls else np.zeros(np.shape(G)[:-3])
    return out


def hat(x: np.ndarray, keys: list[float], k: int) -> np.ndarray:
    """The weight of the shape at keys[k] (keys[0] the rest's, no shape) at angles x: 1 at its key, falling linearly to 0 at
    its neighbours, held at 1 past the last key; keys run up or down."""
    x = np.asarray(x, np.float64)
    sign = 1.0 if keys[-1] >= keys[0] else -1.0
    ks = [sign * v for v in keys]
    x = sign * x
    lo = ks[k - 1]
    up = np.clip((x - lo) / max(ks[k] - lo, 1e-9), 0.0, 1.0)
    if k + 1 < len(ks):
        down = np.clip((ks[k + 1] - x) / max(ks[k + 1] - ks[k], 1e-9), 0.0, 1.0)
        return np.where(x <= ks[k], up, down)
    return up


def weights_of(j: Joints, deltas: np.ndarray, rest: dict[tuple[str, str], float] | None = None) -> np.ndarray:
    """The correctives' weights (..., C) in corrective_names' order at poses given as deltas (..., B, 3, 3); `rest` the drivers'
    angles at the bind pose (`angles` of the identity, when None)."""
    a = angles(j, np.asarray(deltas, np.float64))
    if rest is None:
        rest = {k: float(v) for k, v in angles(j, np.broadcast_to(np.eye(3), (len(j.names), 3, 3))).items()}
    cols = []
    for _, d, key, side in corrective_names(j):
        keys = [rest[(d.kind, side)] if d.start is None else d.start] + list(d.keys)
        cols.append(hat(a[(d.kind, side)], keys, keys.index(key)))
    return np.stack(cols, axis=-1)


def key_pose(j: Joints, d: Driver, key: float) -> np.ndarray:
    """The world-axis deltas (B, 3, 3) of the pose a shape is made in: both sides at the key, every other joint at the bind (the
    arms moved as the clips move them: clips._Body.arm)."""
    from anatomy.grow import clips as C

    b = C._Body(j)
    g: dict[int, np.ndarray] = {}
    for side in "LR":
        s = -1.0 if side == "L" else 1.0
        if d.kind == "elbowFold":  # as the clips and a standing character bend it: the arm hanging, the forearm turned in
            b.arm(g, side, b.arm_deg(side) - max(FOLD_ARM_OUT_DEG, 10.0), swing_deg=10.0, elbow_deg=key, twist=1.0)
        elif d.kind == "elbow":
            g[j.index(f"lowerarm01.{side}")] = rotation(Y, s * key)
        elif d.kind in ("knee", "kneeSoft"):
            g[j.index(f"lowerleg01.{side}")] = rotation(X, key)
        elif d.kind in ("armDown", "armUp"):
            b.arm(g, side, b.arm_deg(side) - key)
        elif d.kind == "armForward":
            b.arm(g, side, b.arm_deg(side), swing_deg=key)
        elif d.kind == "fist":
            _fist(b, g, side)
        elif d.kind == "hipSoft":  # sitting (hip 90, knee 90) and squatting (hip 125, knee 140), as the poses of the battery have them
            g[j.index(f"upperleg01.{side}")] = rotation(X, -key)
            g[j.index(f"lowerleg01.{side}")] = rotation(X, max(0.0, key - 110.0))
            g[j.index(f"foot.{side}")] = np.eye(3)
        elif d.kind == "hip":
            g[j.index(f"upperleg01.{side}")] = rotation(X, -key)
            g[j.index(f"lowerleg01.{side}")] = rotation(X, -key) @ rotation(X, 90.0)  # the knee at a right angle (seated)
        else:
            raise ValueError(f"No key pose for {d.kind}.")
    from anatomy.grow.clips import deltas as to_d

    out = to_d(j, [g])[0]
    return spread_twist(j, out) if d.kind == "elbowFold" else out


# the most a shape moves a vertex at the bind pose, by kind (metres): a map nearly collapsed by the blend (the inside of a bent elbow, the
# front of the armpit with the arm forward) multiplies a small move, and past these the skin there folds. The hip's shapes carry the
# thigh's skin 8 to 10 cm at a squat and need it.
BIND_MAX_M = {"elbow": 0.05, "armForward": 0.02, "armUp": 0.02, "elbowFold": 0.15, "kneeSoft": 0.15, "hipSoft": 0.15}
# a bend's shape given this share of the dual-quaternion correction: full, the kneecap comes to a point and the elbow's tip grows a shard
CORR_SOFT = {"elbow": 0.3, "knee": 0.3}  # (full strength restored girth to 0.8 but left a shard; 0.3 keeps 0.66 to 0.75)
DQS_SMOOTH = {}  # passes of smoothing of the dual-quaternion correction, by kind (SMOOTH_ITERS when not given)
DQS_MAX_M = 0.025      # the most a vertex is moved toward its dual-quaternion place (the gluteal cleft, between two turned thighs, is
#                        carried 6 to 9 cm by it and folds; a vertex gets the rest from the contact)
SMOOTH_ITERS = 6  # passes of the difference's smoothing over the joint's zone (each a step half way to its neighbours' mean)
ZONE_RINGS = 3     # rings of the joint's zone about the vertices that blend the turned bones and the still ones
BLEND = (0.02, 0.98)  # a vertex blends the turned bones and the still ones when its turned share lies between these


def _rings(F: np.ndarray, mask: np.ndarray, rings: int) -> np.ndarray:
    m = mask.copy()
    for _ in range(rings):
        m[F[m[F].any(axis=1)].ravel()] = True
    return m


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quaternion products (..., 4), x, y, z, w."""
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate([aw * bv + bw * av + np.cross(av, bv), aw * bw - np.sum(av * bv, axis=-1, keepdims=True)], axis=-1)


def dqs(V: np.ndarray, ids: np.ndarray, w: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """Dual-quaternion skinning (Kavan et al. 2007) of vertices (N, 3) with sparse influences and skinning matrices (B, 4, 4):
    each vertex moved by the blend of its joints' rigid motions as a rigid motion (each joint's quaternion on the near side of
    its first joint's), so a vertex half way between two turned bones turns half way about the joint and keeps its distance
    from it, where linear blending pulls it in toward the joint."""
    qr = R.quaternions(skin[:, :3, :3])
    t = np.concatenate([skin[:, :3, 3], np.zeros((len(skin), 1))], axis=1)
    qd = 0.5 * _qmul(t, qr)
    r, d = qr[ids], qd[ids]  # (N, K, 4)
    sign = np.where(np.sum(r * r[:, :1], axis=-1, keepdims=True) < 0, -1.0, 1.0)
    br = np.einsum("nk,nkc->nc", w, sign * r)
    bd = np.einsum("nk,nkc->nc", w, sign * d)
    norm = np.linalg.norm(br, axis=1, keepdims=True)
    br, bd = br / norm, bd / norm
    conj = br * np.array([-1.0, -1.0, -1.0, 1.0])
    trans = 2.0 * _qmul(bd, conj)[:, :3]
    v4 = np.concatenate([V, np.zeros((len(V), 1))], axis=1)
    return _qmul(_qmul(br, v4), conj)[:, :3] + trans


def smooth_in(F: np.ndarray, values: np.ndarray, zone: np.ndarray, iters: int = SMOOTH_ITERS) -> np.ndarray:
    """Values (N, 3) smoothed over the zone's vertices (each step half way to its neighbours' mean), zero outside it, so they
    fade to nothing at its edge."""
    import scipy.sparse as sp

    n = len(values)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.maximum(np.asarray(A.sum(axis=1)).ravel(), 1.0)
    x = np.where(zone[:, None], values, 0.0)
    for _ in range(iters):
        x = np.where(zone[:, None], 0.5 * x + 0.5 * (A @ x) / deg[:, None], 0.0)
    return x


# a shape presses skin only near its own joint (bind distance from the joint's head, metres): the key pose of the elbow at 145° from
# a straight arm brings the hand to the shoulder, which the shape must not answer by moving the shoulder whenever the elbow bends
CONTACT_REACH_M = {"elbow": 0.0, "knee": 0.0, "armDown": 0.3, "armUp": 0.3, "armForward": 0.12, "fist": 0.2}
CONTACT_JOINT = {"elbow": "lowerarm01", "knee": "lowerleg01", "armDown": "upperarm01", "armUp": "upperarm01", "armForward": "upperarm01", "fist": "wrist"}
THIN_BONES = ("finger", "metacarpal", "toe")  # the skin they hold is no flesh to press: the contact pass leaves it alone
CONTACT_MAX_M = 0.04   # the most any vertex is pressed back (flesh gives a few centimetres; more is a ridge that folds)
CONTACT_PASSES = 12    # rounds of meeting buried skin half way (six leave the arms 10 to 20 mm into the flank at 8°: the clips then hang them 25 to 30°)
CONTACT_SPREAD = 6     # smoothing passes spreading each round's push over its neighbours (flesh pressed in bulges about it)
RIBS_GIVE = 0.1        # of a crossing, what the chest's skin takes (thin over the ribs); the arm's soft side the rest


def contact(P: np.ndarray, F: np.ndarray, rows: np.ndarray, give: np.ndarray | None = None
            ) -> tuple[np.ndarray, np.ndarray, tuple[float, float]]:
    """Skin that went into skin, pressed back: each round, every buried vertex of `rows` (`crossings`) moves back along its
    inward normal by its share of its depth (`give` per vertex, a half when not given: the two sides meet half way, as two
    pressed bodies of flesh do), the push spread over its neighbours; the posed surface, the vertices moved, and the deepest
    crossing before and after."""
    P = np.array(P, np.float64, copy=True)
    P0 = P.copy()
    moved = np.zeros(len(P), bool)
    first = last = 0.0
    for k in range(CONTACT_PASSES):
        depth = crossings(P, F, rows)
        last = float(depth.max(initial=0.0))
        if k == 0:
            first = last
        buried = rows[depth > 0]
        if not len(buried):
            break
        n = R.vertex_normals(P, F)
        push = np.zeros_like(P)
        share = 0.5 if give is None else give[buried, None]
        push[buried] = -share * depth[depth > 0, None] * n[buried]
        reach = _rings(F, np.isin(np.arange(len(P)), buried), CONTACT_SPREAD)
        P += smooth_in(F, push, reach, CONTACT_SPREAD)  # the buried vertex too: a vertex sent the whole way beside neighbours left behind folds over
        gone = P - P0
        size = np.linalg.norm(gone, axis=1)
        over = size > CONTACT_MAX_M
        P[over] = P0[over] + gone[over] * (CONTACT_MAX_M / size[over])[:, None]
        moved |= reach
    else:
        last = float(crossings(P, F, rows).max(initial=0.0))
    return P, moved, (first, last)


# the deep folds: (joint, end of the parent side, end of the child side, bones of the parent side, bones of the child side). The two sides
# of a fold meet on the plane through the joint that bisects the angle between its two limbs: the parent side's skin on the inner half
# of the joint is held on its side of the plane and the child side's on the other, a gap between (FOLD_GAP_M)
# (the elbow only: the same rule on the knee and the hip met the crossings and left the thigh and the calf pressed into slabs with a
# slit between them, the belly's edge ragged, so those are not made)
FOLDS = {
    "elbowFold": ("lowerarm01", "upperarm01", "wrist", ("upperarm01", "upperarm02"), ("lowerarm", "wrist", "finger", "metacarpal")),
}
FOLD_SHIFT = {"elbowFold": 0.6}  # of what each station of a limb lies past the plane, how much of the limb's skin is carried bodily away (the rest is pressed flat)
FOLD_GAP_M = 0.003      # each side is held this far off the bisecting plane: the two meet 6 mm apart, as flesh pressed flat does
FOLD_REACH = 1.3        # of the limb's length from the joint: the fold's skin is looked at within this
FOLD_SIDE = 0.35        # a vertex belongs to a side of the fold when its bones hold at least this of it, and more than the other side's
FOLD_ARM_OUT_DEG = 20.0  # the arm's angle from hanging in the elbow's key pose
FOLD_APEX = 0.0        # of the limb's length: the apex, behind the joint's head, is part of the fold
FOLD_FINISH_CONTACT = False  # the contact pass after a fold, on what the fold left buried
FOLD_PASSES = 12        # rounds of putting the residual on the plane, each spread widely over the surface
FOLD_FINISH = 6         # and rounds after them that spread little, to keep the plane within a millimetre or two
FOLD_RINGS = 12         # rings round the vertices put on the plane that the spreading fades out over
FOLD_SPREAD = 20        # smoothing passes of each round's move
FOLD_MAX_M = 0.12       # the most any vertex is moved by a fold
FOLD_BULGE = 0.0        # a limb pressed flat by a share of its thickness is made wider by this much of the share (1: its volume kept)


def fold_displacement(P: np.ndarray, F: np.ndarray, dense: np.ndarray, j: Joints, skin: np.ndarray, kind: str
                      ) -> tuple[np.ndarray, dict[str, float]]:
    """How the skin of the deep fold `kind` (FOLDS) is moved so that its two sides meet on the bisecting plane without passing
    through each other: for each side of the body, the plane through the joint's posed head with the normal along the parent limb
    less the child limb; the vertices held at least half by the parent side's bones that lie on the inner half (along the sum of the
    two limbs) within FOLD_REACH limb lengths, and are less than FOLD_GAP_M from the plane on its parent side or past it, are moved
    along the normal onto it, those of the child side the other way; each round's move is spread over the surface (smoothly, fading
    to nothing FOLD_RINGS out) and the rounds repeat on the moved skin until the plane is kept; the vertices pressed flat then give
    a share of their move sideways, along the bend's axis away from the middle of the contact (the flesh has to go somewhere). The
    displacements (N, 3) and `movedMm` the largest, `pressedMm` the deepest a vertex was past the plane."""
    joint, a_end, b_end, a_bones, b_bones = FOLDS[kind]
    names = j.names
    wa = dense[:, [k for k, n in enumerate(names) if n.startswith(a_bones)]].sum(axis=1)
    wb = dense[:, [k for k, n in enumerate(names) if n.startswith(b_bones)]].sum(axis=1)
    in_a, in_b = (wa >= FOLD_SIDE) & (wa > wb), (wb >= FOLD_SIDE) & (wb > wa)  # the side that holds a vertex more, when it holds it at all
    total = np.zeros_like(P)
    pressed = 0.0
    for side in "LR":
        if f"{joint}.{side}" not in names and joint not in names:  # a rig without this side's joint (a test chain)
            continue

        def head(name):
            k = j.index(f"{name}.{side}" if f"{name}.{side}" in names else name)
            return skin[k, :3, :3] @ j.bind[k, :3, 3] + skin[k, :3, 3]
        hp, ha, hb = head(joint), head(a_end), head(b_end)
        a, b = (ha - hp), (hb - hp)
        reach = FOLD_REACH * float(np.linalg.norm(a))
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        if float(a @ b) < -0.97:  # a straight limb has no fold
            continue
        n = (a - b) / np.linalg.norm(a - b)
        m = (a + b) / np.linalg.norm(a + b)
        axis = np.cross(a, b)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        cur = P + total
        shift_share = FOLD_SHIFT[kind]
        if shift_share > 0:  # first, each limb's skin is carried as a whole away from the fold, by a share of what its stations lie past the plane
            rel = cur - hp
            s_ = rel @ n
            region = ((rel @ m) > 0) & (np.linalg.norm(rel, axis=1) < reach)
            shift = np.zeros(len(P))
            for group, limb, sign in ((in_a, a, 1.0), (in_b, b, -1.0)):
                need = np.where(group & region, np.maximum(0.0, FOLD_GAP_M - sign * s_), 0.0)
                along = rel @ limb
                edges = np.linspace(-0.1 * reach / FOLD_REACH, reach, 25)
                bins = np.clip(np.digitize(along, edges) - 1, 0, 23)
                station = np.zeros(24)
                np.maximum.at(station, bins, need)
                for _k in range(3):
                    station = np.convolve(np.pad(station, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
                mids = 0.5 * (edges[:-1] + edges[1:])
                near = group & (np.linalg.norm(rel, axis=1) < reach)
                shift += np.where(near, sign * shift_share * np.interp(along, mids, station), 0.0)
            step = smooth_in(F, shift[:, None] * n[None, :], _rings(F, shift != 0, FOLD_RINGS), FOLD_SPREAD)
            cur = cur + step
            total += step
        for rnd in range(FOLD_PASSES + FOLD_FINISH):
            rel = cur - hp
            region = ((rel @ m) > -FOLD_APEX * reach / FOLD_REACH) & (np.linalg.norm(rel, axis=1) < reach)
            s_ = rel @ n
            push = np.where(in_a & region & (s_ < FOLD_GAP_M), FOLD_GAP_M - s_, 0.0) + np.where(in_b & region & (s_ > -FOLD_GAP_M), -FOLD_GAP_M - s_, 0.0)
            if np.abs(push).max() < 5e-4:
                break
            pressed = max(pressed, float(np.abs(push).max()))
            rings, spread = (FOLD_RINGS, FOLD_SPREAD) if rnd < FOLD_PASSES else (2, 2)  # then a few rounds that keep the plane closely
            zone = _rings(F, push != 0, rings)
            step = smooth_in(F, push[:, None] * n[None, :], zone, spread)
            step[push != 0] = (push[:, None] * n[None, :])[push != 0] * 0.5 + 0.5 * step[push != 0]  # the vertex itself most of the way
            cur = cur + step
            total += step
        # the flesh pressed out of the contact goes sideways: a limb pressed flat by a share of its thickness is wider by that share,
        # about its own centre line (the bend's axis through the joint)
        pushed = np.abs(total @ n)
        rel = cur - hp
        for group, limb in ((in_a, a), (in_b, b)):
            along = rel @ limb
            radial = np.linalg.norm(rel - np.outer(along, limb), axis=1)
            mid = group & (along > 0.2 * reach / FOLD_REACH) & (along < 0.8 * reach / FOLD_REACH)
            thickness = 2.0 * float(np.median(radial[mid])) if mid.any() else 0.1
            share = np.clip(FOLD_BULGE * pushed / thickness, 0.0, 0.5) * group
            wide = (share * (rel @ axis))[:, None] * axis[None, :]
            total += smooth_in(F, wide, _rings(F, share > 0, FOLD_RINGS), FOLD_SPREAD)
    size = np.linalg.norm(total, axis=1)
    over = size > FOLD_MAX_M
    total[over] *= (FOLD_MAX_M / size[over])[:, None]
    return total, {"movedMm": 1000 * float(np.linalg.norm(total, axis=1).max()), "pressedMm": 1000 * pressed}



# the deep folds of the knee and of the whole body (sit, squat) are solved as a small soft-body problem on the skin about the joint:
# (joint, end of the parent side, end of the child side, bones of the parent side, bones of the child side, whether the parent side
# has a limb bone to keep clear of)
SOFT_FOLDS = {
    "kneeSoft": ("lowerleg01", "upperleg01", "foot", ("upperleg", "pelvis", "root"), ("lowerleg", "foot", "toe"), True),
    "hipSoft": ("upperleg01", "spine01", "lowerleg01", ("spine", "root", "pelvis"), ("upperleg",), False),
}
SOFT_REACH = {"kneeSoft": 1.3, "hipSoft": 1.7}  # of the longer limb from the joint: the skin the solve may move (its rim is pinned)
SOFT_ITERS = 30      # rounds of local rotations, contact, volume and the global solve
SOFT_PIN = 60.0      # weight pinning the patch's rim to the skinned surface (smoothly falling to SOFT_BASE inside, from 0.55 of the reach)
SOFT_BASE = 0.02     # the weight holding every patch vertex to the skinned surface
SOFT_CONTACT = (4.0, 300.0)  # the weight on putting buried skin back, ramped over the rounds
SOFT_VOLUME = 6.0    # the weight on a vertex taking the volume the contact pressed out
SOFT_BONE = 0.45     # of its distance from its bone at the bind, how close to the bone's line a limb's skin may be pressed
SOFT_GAP_M = 0.006   # the gap between the two parts
SOFT_MAX_M = 0.12    # the most any vertex is moved


def _vertex_areas(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    area = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    out = np.zeros(len(P))
    for k in range(3):
        np.add.at(out, F[:, k], area / 3.0)
    return out


def _part_volume(X: np.ndarray, F: np.ndarray, tris: np.ndarray, apex: np.ndarray) -> float:
    """The enclosed volume's share of the triangles `tris` (rows of F) about the apex per vertex (N, 3): the sum of their tetrahedra."""
    a, b, c = (X[F[tris, k]] - apex[F[tris, k]] for k in range(3))
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0)


def soft_fold(P: np.ndarray, F: np.ndarray, V: np.ndarray, dense: np.ndarray, j: Joints, skin: np.ndarray, kind: str,
              rows: np.ndarray, body: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """The skin about a deep fold solved as a soft body (module docstring): the posed skin P (N, 3) inside the reach of the joint
    (`kind` in SOFT_FOLDS, both sides) has its vertices as the unknowns; the energy is as-rigid-as-possible against P (the surface
    keeps its form), a hold on the rim (SOFT_PIN, falling smoothly inward), the contact (the vertices of `rows` buried in the other
    part are put back, the weight ramped up over SOFT_ITERS rounds) and the volume of each part about its joint (the part's bind
    volume: what the contact presses out is taken by the vertices away from it, along their normals, so it comes out at the
    sides); a part's skin never goes closer to its bone's line than SOFT_BONE of its bind distance. Returns the displacements
    (N, 3) and `volumeErrPct` the largest change of a part's volume from its bind, `movedMm`, `crossMm` the deepest left."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    joint, a_end, b_end, a_bones, b_bones, a_has_bone = SOFT_FOLDS[kind]
    names = j.names
    wa = dense[:, [k for k, n in enumerate(names) if n.startswith(a_bones)]].sum(axis=1)
    wb = dense[:, [k for k, n in enumerate(names) if n.startswith(b_bones)]].sum(axis=1)
    in_a, in_b = (wa >= FOLD_SIDE) & (wa > wb), (wb >= FOLD_SIDE) & (wb > wa)
    sides = []
    for side in "LR":
        if f"{joint}.{side}" not in names and joint not in names:  # a rig without this side's joint (a test chain)
            continue
        k = lambda name: j.index(f"{name}.{side}" if f"{name}.{side}" in names else name)
        ja, jb, jj = k(a_end), k(b_end), k(joint)
        pos = lambda q: skin[q, :3, :3] @ j.bind[q, :3, 3] + skin[q, :3, 3]
        sides.append({"hp": pos(jj), "ha": pos(ja), "hb": pos(jb), "bp": j.bind[jj, :3, 3], "ba": j.bind[ja, :3, 3], "bb": j.bind[jb, :3, 3]})
    scale = max(max(float(np.linalg.norm(s_["ha"] - s_["hp"])), float(np.linalg.norm(s_["hb"] - s_["hp"]))) for s_ in sides)
    reach = SOFT_REACH[kind] * scale
    dist = np.stack([np.linalg.norm(P - s_["hp"], axis=1) for s_ in sides])
    nearest = np.argmin(dist, axis=0)
    r = dist.min(axis=0) / reach
    member = (r < 1.0) & body
    idx = np.flatnonzero(member)
    if len(idx) < 30:
        return np.zeros_like(P), {"volumeErrPct": 0.0, "movedMm": 0.0, "crossMm": 0.0}
    local = -np.ones(len(P), np.int64)
    local[idx] = np.arange(len(idx))
    pf = np.flatnonzero(member[F].all(axis=1))
    Fl = local[F[pf]]
    n = len(idx)
    e = np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    ei, ej = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]  # directed edges
    Lap = sp.coo_matrix((np.ones(len(ei)), (ei, ej)), shape=(n, n)).tocsr()
    Lap = sp.diags(np.asarray(Lap.sum(axis=1)).ravel()) - Lap
    p0 = P[idx]
    E0 = p0[ei] - p0[ej]
    t = np.clip((r[idx] - 0.55) / 0.45, 0.0, 1.0)
    w_pin = SOFT_PIN * t * t * (3 - 2 * t) + SOFT_BASE
    rim_free = 1.0 - t * t * (3 - 2 * t)  # how free a vertex is to take volume
    # the parts' bind volumes about their joints, and the triangles they own
    apex_bind = np.zeros_like(P)
    apex_pose = np.zeros_like(P)
    for q, s_ in enumerate(sides):
        apex_bind[nearest == q], apex_pose[nearest == q] = s_["bp"], s_["hp"]
    parts = {}
    for name, grp in (("a", in_a), ("b", in_b)):
        tris = pf[grp[F[pf]].all(axis=1)]
        if len(tris):
            parts[name] = (tris, _part_volume(V, F, tris, apex_bind))
    # bones: the limb axes and the bind distances from them
    clamp = []
    for name, grp, has in (("a", in_a, a_has_bone), ("b", in_b, True)):
        if not has:
            continue
        for q, s_ in enumerate(sides):
            sel = np.flatnonzero(grp & member & (nearest == q))
            if not len(sel):
                continue
            end_p, end_b = (s_["ha"], s_["ba"]) if name == "a" else (s_["hb"], s_["bb"])
            ax_p, ax_b = end_p - s_["hp"], end_b - s_["bp"]
            lp, lb = float(np.linalg.norm(ax_p)), float(np.linalg.norm(ax_b))
            ax_p, ax_b = ax_p / lp, ax_b / lb
            relb = V[sel] - s_["bp"]
            rho0 = np.linalg.norm(relb - np.outer(relb @ ax_b, ax_b), axis=1)
            clamp.append((local[sel], s_["hp"], ax_p, lp, SOFT_BONE * rho0))
    X = p0.copy()
    buried_prev = np.zeros(n)
    rows_l = rows[local[rows] >= 0] if len(rows) else rows
    vnorm = R.vertex_normals(P, F)
    crossed = 0.0
    for it in range(SOFT_ITERS):
        # local step: each vertex's best rotation of its rest neighbourhood onto the current one
        ev = X[ei] - X[ej]
        S = np.zeros((n, 3, 3))
        np.add.at(S, ei, np.einsum("ei,ej->eij", E0, ev))
        U, _, Vt = np.linalg.svd(S)
        Rm = np.einsum("nji,nkj->nik", Vt, U)  # V U^T
        neg = np.linalg.det(Rm) < 0
        if neg.any():
            Vt[neg, 2, :] *= -1
            Rm = np.einsum("nji,nkj->nik", Vt, U)
        rhs = np.zeros((n, 3))
        np.add.at(rhs, ei, np.einsum("eij,ej->ei", 0.5 * (Rm[ei] + Rm[ej]), E0))
        # contact: the buried vertices of the patch are put back into their own part by their share of the depth (and the gap)
        Xf = P.copy()
        Xf[idx] = X
        depth = crossings(Xf, F, rows_l)
        nrm = R.vertex_normals(Xf, F)
        w_c = np.zeros(n)
        target = X.copy()
        hit = depth > 0
        if hit.any():
            lv = local[rows_l[hit]]
            target[lv] = X[lv] - (0.5 * depth[hit] + SOFT_GAP_M)[:, None] * nrm[rows_l[hit]]
            w_c[lv] = SOFT_CONTACT[0] + (SOFT_CONTACT[1] - SOFT_CONTACT[0]) * it / max(SOFT_ITERS - 1, 1)
        crossed = float(depth.max(initial=0.0))
        # volume: what each part has lost of its bind volume is given back by the free vertices away from the contact, along the normals
        buried = np.zeros(n)
        if hit.any():
            buried[lv] = 1.0
            for _ in range(6):
                buried = np.maximum(buried, (sp.diags(1.0 / np.maximum(np.diff(Lap.indptr), 1)) @ (-(Lap - sp.diags(Lap.diagonal())) @ buried)))
        w_v = np.zeros(n)
        areas = _vertex_areas(Xf, F)
        for name, (tris, v0) in parts.items():
            grp = in_a if name == "a" else in_b
            have = _part_volume(Xf, F, tris, apex_pose)
            u = np.where(grp[idx], rim_free * (1.0 - buried), 0.0)
            if abs(v0) < 1e-9 or (u * areas[idx]).sum() < 1e-9:
                continue
            delta = np.clip((v0 - have) / (u * areas[idx]).sum(), -0.01, 0.03)
            move = (delta * u)[:, None] * nrm[idx]
            sel = u > 0
            target[sel] = target[sel] + move[sel]
            w_v[sel] = np.maximum(w_v[sel], SOFT_VOLUME)
        diag = w_pin + w_c + w_v
        A = (Lap + sp.diags(diag)).tocsc()
        b = rhs + (w_pin[:, None] * p0) + (w_c[:, None] * target) + (w_v[:, None] * target)
        X = spl.spsolve(A, b).reshape(n, 3)
        for lv_, hp_, ax_, lseg, rmin in clamp:  # never closer to the bone than its share of the bind distance
            rel = X[lv_] - hp_
            along = rel @ ax_
            rad = rel - np.outer(along, ax_)
            size = np.linalg.norm(rad, axis=1)
            inside = (along > 0) & (along < lseg) & (size < rmin)
            if inside.any():
                X[lv_[inside]] = hp_ + np.outer(along[inside], ax_) + rad[inside] * (rmin[inside] / np.maximum(size[inside], 1e-9))[:, None]
        move = X - p0
        big = np.linalg.norm(move, axis=1) > SOFT_MAX_M
        if big.any():
            X[big] = p0[big] + move[big] * (SOFT_MAX_M / np.linalg.norm(move[big], axis=1))[:, None]
    disp = np.zeros_like(P)
    disp[idx] = X - p0
    Xf = P + disp
    errs = []
    for name, (tris, v0) in parts.items():
        errs.append(abs(_part_volume(Xf, F, tris, apex_pose) - v0) / max(abs(v0), 1e-9))
    left = float(crossings(Xf, F, rows_l).max(initial=0.0)) if len(rows_l) else 0.0
    return disp, {"volumeErrPct": 100 * max(errs, default=0.0), "movedMm": 1000 * float(np.linalg.norm(disp, axis=1).max()), "crossMm": 1000 * left}


def _side_share(j: Joints, dense: np.ndarray) -> dict[str, np.ndarray]:
    """Per vertex, the share of its weight on each side's bones (a vertex on neither: half each)."""
    out = {}
    lw = dense[:, [k for k, n in enumerate(j.names) if n.endswith(".L")]].sum(axis=1)
    rw = dense[:, [k for k, n in enumerate(j.names) if n.endswith(".R")]].sum(axis=1)
    tot = lw + rw
    out["L"] = np.where(tot > 1e-9, lw / np.maximum(tot, 1e-12), 0.5)
    out["R"] = 1.0 - out["L"]
    return out


def correctives(V: np.ndarray, F: np.ndarray, ids: np.ndarray, w: np.ndarray, dense: np.ndarray, j: Joints,
                body_rows: np.ndarray | None = None, progress=None) -> tuple[list[str], np.ndarray, dict[str, dict[str, float]]]:
    """The corrective shapes of this body (module docstring): names, offsets (C, N, 3) at the bind pose for the skin V (its
    triangles F, its four weights ids/w over the joints j; `dense` its dense weights, for the sides' shares; `body_rows` the
    vertices skin may press against skin on, the head's left out), and per shape what it does (`movedMm` its largest offset as
    posed, `vertices` how many it moves, `crossMm` how deep skin went into skin in its key pose before the contact pass and
    `crossLeftMm` after; a soft fold's shape also `volumeErrPct`, the largest change of a part's volume from its bind)."""
    named = corrective_names(j)
    B = len(j.names)
    sk = R.Skinned(V, F, ids, w, B)
    shapes = np.zeros((len(named), len(V), 3))
    share = _side_share(j, dense)
    rest_angles = {k: float(v) for k, v in angles(j, np.broadcast_to(np.eye(3), (B, 3, 3))).items()}
    info: dict[str, dict[str, float]] = {}
    deep_info: dict = {}
    turned_by = {"elbow": "lowerarm01", "knee": "lowerleg01", "elbowFold": "lowerarm01", "kneeSoft": "lowerleg01", "hipSoft": "upperleg01", "armDown": "clavicle", "armUp": "clavicle",
                 "armForward": "clavicle", "fist": "wrist"}
    body = np.ones(len(V), bool) if body_rows is None else np.isin(np.arange(len(V)), body_rows)
    contact_rows = np.flatnonzero(body & np.isin(np.arange(len(V)), np.unique(F)))
    contact_rows = contact_rows[crossings(V, F, contact_rows) == 0]  # what touches at the bind stays as the skin has it
    thin = np.isin(np.argmax(dense, axis=1), [k for k, n in enumerate(j.names) if n.startswith(THIN_BONES)])
    all_rows = contact_rows
    contact_rows = contact_rows[~thin[contact_rows]]  # a finger or a toe pressed along its normal folds over, not in (the fist's own
    #                                                   shape presses the fingers: that is its contact)
    chest = np.isin(np.argmax(dense, axis=1), [k for k, n in enumerate(j.names) if n.startswith(("spine01", "spine02", "spine03",
                                                                                                    "clavicle"))])
    arm_w = dense[:, [k for k, n in enumerate(j.names) if n.startswith(ARM_BONES)]].sum(axis=1)
    give = np.where(chest, RIBS_GIVE, np.where(arm_w > 0.5, 1.0 - RIBS_GIVE, 0.5))  # where an arm meets the chest it gives
    for step, (d, key) in enumerate((d, key) for d in DRIVERS for key in d.keys):
        if progress is not None:
            progress(step)
        D = key_pose(j, d, key)
        skin = R.pose(j, D)
        weights = weights_of(j, D, rest_angles)
        start_rest = V + np.tensordot(weights, shapes, axes=1)
        maps = sk.maps(skin)
        lbs = sk.lbs(start_rest, maps)
        moving = np.zeros(B, bool)
        for side in "LR":
            root = j.index(f"{turned_by[d.kind]}.{side}")
            sub = np.zeros(B, bool)
            sub[root] = True
            for b, p in enumerate(j.parents):
                if p >= 0 and sub[p]:
                    sub[b] = True
            moving |= sub
        m = sk.W @ moving.astype(np.float64)
        free = _rings(F, (m > BLEND[0]) & (m < BLEND[1]), ZONE_RINGS)
        if d.kind in FOLDS:  # the pose with the bend's own shapes applied; only the fold's meeting is left to do
            fold, fold_info = fold_displacement(lbs, F, dense, j, skin, d.kind)
            target, met_info = lbs + fold, (fold_info["pressedMm"] / 1000, 0.0)
            if FOLD_FINISH_CONTACT:  # what is left (a belly pinched on itself) is pressed back as the other contacts are
                target, met_left, _ = contact(target, F, contact_rows, give)
                zone = (np.linalg.norm(fold, axis=1) > 0) | met_left
            else:
                zone = np.linalg.norm(fold, axis=1) > 0
        elif d.kind in SOFT_FOLDS:  # solved as a soft body on the skin about the joint
            soft, soft_info = soft_fold(lbs, F, V, dense, j, skin, d.kind, contact_rows, body)
            target, met_info = lbs + soft, (soft_info["crossMm"] / 1000, soft_info["volumeErrPct"])
            zone = np.linalg.norm(soft, axis=1) > 0
            deep_info[(d.kind, key)] = soft_info
        else:
            ease = smooth_in(F, dqs(start_rest, ids, w, skin) - lbs, free, DQS_SMOOTH.get(d.kind, SMOOTH_ITERS))
            size = np.linalg.norm(ease, axis=1)
            ease[size > DQS_MAX_M] *= (DQS_MAX_M / size[size > DQS_MAX_M])[:, None]
            target = lbs + ease
            near = np.zeros(len(V), bool)
            for side in "LR":
                near |= np.linalg.norm(V - j.bind[j.index(f"{CONTACT_JOINT[d.kind]}.{side}"), :3, 3], axis=1) < CONTACT_REACH_M[d.kind]
            rows_d = all_rows if d.kind == "fist" else contact_rows
            target, met, met_info = contact(target, F, rows_d[near[rows_d]], give)
            zone = free | met
        posed_delta = target - lbs
        # back to the bind pose through each vertex's blended map (glTF applies the targets before the skinning)
        A = maps[:, :, :3]
        delta = np.zeros_like(V)
        rows = np.flatnonzero(zone)
        delta[rows] = np.linalg.solve(A[rows], posed_delta[rows][:, :, None])[:, :, 0]
        delta *= CORR_SOFT.get(d.kind, 1.0)
        if d.kind in BIND_MAX_M:  # a map nearly collapsed by the blend (the inside of a bent elbow) multiplies a small move
            size = np.linalg.norm(delta, axis=1)
            cap = BIND_MAX_M[d.kind]
            delta[size > cap] *= (cap / size[size > cap])[:, None]
        for side in "LR":
            c = next(k for k, (name, dd, kk, s) in enumerate(named) if dd is d and kk == key and s == side)
            off = delta * share[side][:, None]
            off[np.linalg.norm(off, axis=1) < CORR_ZERO_M] = 0.0
            shapes[c] = off
            posed_move = np.linalg.norm(np.einsum("nij,nj->ni", A, off), axis=1)
            info[named[c][0]] = {"movedMm": 1000 * float(posed_move.max()), "vertices": int((np.abs(off).max(axis=1) > 0).sum()),
                                 "crossMm": 1000 * met_info[0], "crossLeftMm": 1000 * met_info[1],
                                 **({"volumeErrPct": deep_info[(d.kind, key)]["volumeErrPct"], "crossLeftMm": deep_info[(d.kind, key)]["crossMm"]}
                                    if (d.kind, key) in deep_info else {})}
    return [n for n, *_ in named], shapes, info


# ---------------------------------------------------------------------------------------------------------------- measures

CROSS_EPS_M = 5e-4   # a vertex's outside is looked at this far out along its normal
GIRTH_RAYS_DEG = (-60.0, -30.0, 0.0, 30.0, 60.0)  # the rays from a bent joint's head about its outer side, in its mitre plane


def crossings(P: np.ndarray, F: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """How deep each of the `rows` vertices lies inside the posed surface's own solid (metres, 0 where its outside is open air):
    it is buried when the surface's generalised winding number (libigl's fast one) is a half or more at a point CROSS_EPS_M out
    along its normal and one and a half or more as far in (inside its own part and the one it went into; a fold's turned normal
    points into its own part, which then reads as enclosed only on its outside; ray votes miscount on thin parts, toes and
    fingers), and its depth is how far back it is to the surface it passed through: a ray from just inside it along its inward
    normal meets that surface before the far side of its own part (an arm's skin pushed into the flank meets the flank's skin)."""
    import igl
    import open3d as o3d

    out = np.zeros(len(rows))
    if not len(rows):
        return out
    P = np.ascontiguousarray(P, np.float64)
    F = np.ascontiguousarray(F, np.int64)
    n = R.vertex_normals(P, F)[rows]
    wn = igl.fast_winding_number(P, F, np.ascontiguousarray(P[rows] + CROSS_EPS_M * n))
    inside = wn > 0.5
    k = np.flatnonzero(inside)
    if len(k):
        inside[k] = igl.fast_winding_number(P, F, np.ascontiguousarray(P[rows][k] - CROSS_EPS_M * n[k])) > 1.5
    if inside.any():
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(P.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        start = P[rows][inside] - CROSS_EPS_M * n[inside]
        rays = np.concatenate([start, -n[inside]], axis=1).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        out[inside] = np.where(np.isfinite(t), t + CROSS_EPS_M, 0.0)
    return out


def girth(rest: np.ndarray, posed: np.ndarray, F: np.ndarray, j: Joints, deltas: np.ndarray, upper: str, joint: str, lower: str
          ) -> float:
    """A bent joint's outer girth kept (`upper` "root": the trunk's down axis is the bone above, for the hip): from the joint's head, rays in its mitre plane about the outer side of the bend (opposite
    where the lower bone turned to, GIRTH_RAYS_DEG about it toward the bend's axis) to the posed surface, against the same rays
    at the bind about the same side across the straight bone; the ratio of their mean lengths. Linear blending collapses the
    outer cap toward the joint (cos of half the bend: 0.34 at 140°); a rounded joint keeps about 1."""
    import open3d as o3d

    G = accumulate(j, deltas[None])[0]
    skin = R.pose(j, deltas)
    ij = j.index(joint)
    head0 = j.bind[ij, :3, 3]
    head = skin[ij, :3, :3] @ head0 + skin[ij, :3, 3]
    if upper == "root":  # the hip: the trunk's own down axis stands for the bone above
        u0 = -Y
        u = G[j.index("root")] @ u0
    else:
        u0 = _dir(j, np.broadcast_to(np.eye(3), G.shape), upper, joint)
        u = _dir(j, G, upper, joint)
    v = _dir(j, G, joint, lower)
    axis = np.cross(u, v)
    if np.linalg.norm(axis) < 1e-6:
        return 1.0
    axis /= np.linalg.norm(axis)
    outer = u - v
    outer /= np.linalg.norm(outer)
    gu = G[j.index(upper)]  # the bend's axis and outer side carried back into the bind by the upper bone
    went = v - (v @ u) * u
    axis0, outer0 = gu.T @ axis, -(gu.T @ (went / np.linalg.norm(went)))
    outer0 -= (outer0 @ u0) * u0
    outer0 /= np.linalg.norm(outer0)

    def lengths(V, centre, o, k):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
        dirs = np.array([np.cos(np.radians(a)) * o + np.sin(np.radians(a)) * k for a in GIRTH_RAYS_DEG])
        rays = np.concatenate([np.broadcast_to(centre, dirs.shape), dirs], axis=1).astype(np.float32)
        t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        return t[np.isfinite(t)]

    a, b = lengths(posed, head, outer, axis), lengths(rest, head0, outer0, axis0)
    if not len(a) or not len(b):
        return float("nan")
    return float(a.mean() / b.mean())


def chest_side(j: Joints, V: np.ndarray, posed: np.ndarray, dense: np.ndarray, deltas: np.ndarray) -> float:
    """How far the chest's side moved with the arms (metres): the trunk's vertices (held most by trunk bones) below the
    shoulder and farther from its joint than the arm may reach (ARM_REACH[1] radii, plus one), against where the chest's own
    joint (spine01) carries them."""
    skin = R.pose(j, deltas)
    s = skin[j.index("spine01")]
    carried = V @ s[:3, :3].T + s[:3, 3]
    trunk = np.isin(np.argmax(dense, axis=1), [k for k, n in enumerate(j.names) if n.startswith(("spine", "root"))])
    worst = 0.0
    for side in "LR":
        h = j.bind[j.index(f"upperarm01.{side}"), :3, 3]
        r = arm_radius(V, dense, j, side)
        sign = 1.0 if h[0] > 0 else -1.0
        rows = trunk & (V[:, 1] < h[1]) & (sign * V[:, 0] > 0.5 * abs(h[0])) & (np.linalg.norm(V - h, axis=1) > (ARM_REACH[1] + 1) * r)
        if rows.any():
            worst = max(worst, float(np.linalg.norm(posed[rows] - carried[rows], axis=1).max()))
    return worst


# the range a person moves in: (name, what is posed); `pose` builds each from the joints as the clips pose a body
POSES = ("armsDown", "arms20", "armsOverhead", "armsForward", "elbow90", "knee90", "elbow120", "elbow140", "knee120", "knee140", "sit",
         "squat", "palmUp", "palmDown", "handRelaxed", "fist", "headTurn", "trunkTurn")
# what a standing character's own clips and ordinary standing motion reach (the gates are held over these), and the deep bends, the
# engine's known fault, reported in the open and not gated until a deformation that bends them cleanly exists
GATED_POSES = ("armsDown", "arms20", "armsOverhead", "armsForward", "elbow90", "knee90", "palmUp", "palmDown", "handRelaxed", "fist",
               "headTurn", "trunkTurn")
DEEP_POSES = ("elbow120", "elbow140", "knee120", "knee140", "sit", "squat")
FORWARD_OUT = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0)  # the arms forward at 90°, held this far out of the chest's way: the first this body's skin lets through
FORWARD_STOP_MM = 60.0  # ... without going this deep into the chest on the plain skinning (the correctives press a few centimetres back; a broad chest and a short upper arm stop a straight arm)
BENT = {"elbow90": ("elbow", 90.0), "knee90": ("knee", 90.0), "elbow120": ("elbow", 120.0), "elbow140": ("elbow", 140.0), "knee120": ("knee", 120.0), "knee140": ("knee", 140.0),
        "sit": ("hip", 90.0), "squat": ("hip", 125.0)}
FIST_DEG = ((85.0, 100.0, 65.0), (85.0, 100.0, 65.0), (85.0, 100.0, 65.0), (85.0, 100.0, 65.0))  # MCP, PIP, DIP of fingers 2 to 5
FIST_THUMB_DEG = (25.0, 35.0, 40.0)
HEAD_TURN_DEG = 60.0  # the head turned to the side (the audit's look; at 70° with a nod an orc's chin meets his shoulder)
PALM_UP_DEG, PALM_DOWN_DEG = -20.0, 140.0  # the forearm turned from the bind's palms forward: out past it, and in to palm down


def _fist(b, g: dict, side: str) -> None:
    """A fist: each finger bent about its own flexion axis (clips._Body.hand_frame) by FIST_DEG, the thumb by FIST_THUMB_DEG."""
    h = b.hand_frame(side)
    wrist = b.inherited(g, f"wrist.{side}")
    for f, finger in h["fingers"].items():
        bends = FIST_THUMB_DEG if f == 1 else FIST_DEG[f - 2]
        acc = wrist
        for k, n in enumerate(finger["chain"]):
            acc = acc @ rotation(finger["flex"], bends[k])
            g[b.i(n)] = acc


def pose(j: Joints, name: str, hang: float = 8.0, bent_hang: float | None = None, out: float = 0.0) -> np.ndarray:
    """The world-axis deltas (B, 3, 3) of one of POSES, both sides alike, the twist spread (spread_twist); `hang` the arms' angle
    from hanging in the poses that test the shoulder (as low as the clips hang them), `bent_hang` in those that bend the elbow
    (a forearm brought forward from an arm held in at the side goes through a broad belly whatever the skin does: it is held out
    as far as clips.arm_floor says this body needs; `hang` when not given), `out` how far the arms forward are held out of the chest's way (degrees from straight ahead along the side)."""
    bent_hang = hang if bent_hang is None else bent_hang
    from anatomy.grow import clips as C

    b = C._Body(j)
    g: dict[int, np.ndarray] = {}
    for side in "LR":
        s = -1.0 if side == "L" else 1.0
        if name == "armsDown":
            b.arm(g, side, b.arm_deg(side) - hang, twist=1.0)
        elif name == "arms20":
            b.arm(g, side, b.arm_deg(side) - 20.0, twist=1.0)
        elif name == "armsOverhead":
            b.arm(g, side, b.arm_deg(side) - 170.0)
        elif name == "armsForward":
            b.arm(g, side, b.arm_deg(side) - out, swing_deg=90.0)
        elif name in ("elbow90", "elbow120", "elbow140"):
            b.arm(g, side, b.arm_deg(side) - max(bent_hang, 10.0), swing_deg=10.0, elbow_deg=BENT[name][1], twist=1.0)
        elif name in ("knee90", "knee120", "knee140"):
            g[j.index(f"lowerleg01.{side}")] = rotation(X, BENT[name][1])
        elif name == "sit":
            g[j.index(f"upperleg01.{side}")] = rotation(X, -90.0)
            g[j.index(f"lowerleg01.{side}")] = np.eye(3)
            g[j.index(f"foot.{side}")] = np.eye(3)
        elif name == "squat":
            g[j.index(f"upperleg01.{side}")] = rotation(X, -125.0)
            g[j.index(f"lowerleg01.{side}")] = rotation(X, 15.0)
            g[j.index(f"foot.{side}")] = np.eye(3)
        elif name in ("palmUp", "palmDown"):
            b.arm(g, side, b.arm_deg(side) - max(bent_hang, 10.0), swing_deg=10.0, elbow_deg=90.0,
                  twist=(PALM_UP_DEG if name == "palmUp" else PALM_DOWN_DEG) / C.TWIST_DEG)
        elif name == "handRelaxed":
            b.hand(g, side)
        elif name == "fist":
            _fist(b, g, side)
        elif name == "headTurn":
            b.look(g, HEAD_TURN_DEG, 0.0)
        elif name == "trunkTurn":
            for k, n in enumerate(("spine04", "spine03", "spine02", "spine01")):
                g[j.index(n)] = rotation(Y, 40.0 * (k + 1) / 4) @ rotation(X, 35.0 * (k + 1) / 4)
        else:
            raise ValueError(f"No pose {name!r}.")
    from anatomy.grow.clips import deltas as to_d

    return spread_twist(j, to_d(j, [g])[0])


GIRTH_OF = {"elbow": ("upperarm01", "lowerarm01", "wrist"), "knee": ("upperleg01", "lowerleg01", "foot"),
            "hip": ("root", "upperleg01", "lowerleg01")}


def evaluate(j: Joints, rest: np.ndarray, faces: np.ndarray, ids: np.ndarray, w: np.ndarray, dense: np.ndarray,
             shapes: np.ndarray, body_rows: np.ndarray, others: list = (), names: tuple[str, ...] = POSES, hang: float = 8.0,
             bent_hang: float | None = None) -> dict[str, dict[str, float]]:
    """Each of POSES on a skinned surface (rest (V, 3), faces, four weights, its dense weights for the chest's side and the
    correctives' offsets (C, V, 3) in corrective_names' order, played as the clips play them): `foldsCm2` the surface turned over
    where it can be seen (rig.turned_over, rig.seen; `others` what can hide a fold, the eyes), `crossMm` the deepest a body
    vertex (`body_rows`, those buried at the bind left out: toes pressed together, the skin's own folds) lies inside the
    surface's own solid (`crossings`), `girth` a bent joint's outer girth kept (both sides'
    least), `chestSideMm` how far a lowered or raised arm moved the chest's side, `twistDegPerCm` the fastest twist along a limb."""
    B = len(j.names)
    sk = R.Skinned(rest, faces, ids, w, B)
    half_area = 0.5 * sk.a0
    out: dict[str, dict[str, float]] = {}
    rest_angles = {k: float(v) for k, v in angles(j, np.broadcast_to(np.eye(3), (B, 3, 3))).items()}
    body_rows = np.asarray(body_rows, np.int64)
    body_rows = body_rows[crossings(rest, faces, body_rows) == 0]  # what touches at the bind (toes, folds the skin has) is not the pose's
    for name in names:
        out_deg = 0.0
        if name == "armsForward":  # the pose stops where this body's own skin stops it, as the clips' arm angles do
            for out_deg in FORWARD_OUT:
                Pp = sk.lbs(rest, sk.maps(R.pose(j, pose(j, name, hang, bent_hang, out_deg))))
                if 1000 * float(crossings(Pp, faces, body_rows).max(initial=0.0)) < FORWARD_STOP_MM:
                    break
        D = pose(j, name, hang, bent_hang, out_deg)
        skin = R.pose(j, D)
        wc = weights_of(j, D, rest_angles)
        base = rest + np.tensordot(wc, shapes, axes=1) if len(shapes) else rest
        maps = sk.maps(skin)
        P = sk.lbs(base, maps)
        folded = sk.turned_over(P, maps)
        seen_ = R.seen(P, faces, folded, sk.carried_normals(maps), list(others)) if folded.any() else folded
        row = {"foldsCm2": 1e4 * float(half_area[seen_].sum()), "folds": int(seen_.sum()), "foldsAll": int(folded.sum()),
               "crossMm": 1000 * float(crossings(P, faces, body_rows).max(initial=0.0))}
        if name in BENT:
            kind = BENT[name][0]
            a, b_, c_ = GIRTH_OF[kind]
            row["girth"] = min(girth(rest, P, faces, j, D, a if a == "root" else f"{a}.{s}", f"{b_}.{s}", f"{c_}.{s}") for s in "LR")
        if name in ("armsDown", "arms20"):  # with the arm down; raised, the scapula and the pectoral move the chest's side as they do in a body
            row["chestSideMm"] = 1000 * chest_side(j, rest, P, dense, D)
        if name == "armsForward":
            row["forwardOutDeg"] = out_deg
        rates = twist_rate(j, D)
        row["twistDegPerCm"] = max(rates.values()) if rates else 0.0
        out[name] = row
    return out


# the measures `evaluate` gives, labelled; ROM_SHOWN those the log says
ROM_LABELS = {
    "foldsCm2": ("surface turned over, seen from outside", "cm²"),
    "crossMm": ("deepest a body vertex goes inside the body", "mm"),
    "girth": ("a bent joint's outer girth kept", "×"),
    "chestSideMm": ("the chest's side moved by the arms", "mm"),
    "twistDegPerCm": ("fastest twist along a limb", "°/cm"),
    "forwardOutDeg": ("how far out of the chest's way the arms forward are held (this body's skin stops them there)", "°"),
}
ROM_SHOWN = ("foldsCm2", "crossMm", "girth", "chestSideMm")
# what only a real fault fails, measured on the five bodies (anime, realistic, goblin, orc, alien) in GATED_POSES (DEEP_POSES are reported against the same limits, not gated): (gate id, measure,
# comparison, limit, why)
ROM_CHECKS = (
    ("romFolds", "foldsCm2", "<=", 2.3, "As the clips' flips gate: eight of the base's triangles as area, the most "
     "a pose may turn over where it is seen."),
    ("romCross", "crossMm", "<=", 30.0, "Skin meeting skin (an arm on the flank, a calf on the thigh) presses in; past this the surface has gone through."),
    ("romGirth", "girth", ">=", 0.6, "A bent joint keeps its outer side's volume (linear blending kept 0.52 at 140°)."),
    ("romChestSide", "chestSideMm", "<=", 5.0, "The chest's side stays where the ribs are (the carrier's weights dragged it 11 to 24 mm)."),
    ("romTwist", "twistDegPerCm", "<=", 20.0, "A twist spread along the limb (the clips' forearm turn carried by one bone stepped 23°/cm; a goblin's short "
     "upper arm raised forward reads 17.6)."),
)
