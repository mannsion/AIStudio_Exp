"""Our skeleton (S9's `joints.json`, RigJoints) ↔ the BVH-like skeleton AnyTop conditions on (Gat et al. 2025, arXiv 2502.17327;
github.com/Anytop2025/Anytop @ e780d15, `data_loaders/truebones/truebones_utils/motion_process.py`), and back.

AnyTop reads a skeleton as BVH order (every parent before its children, the root at 0), joint names (embedded by T5), the rest
pose's motion features and the topology matrices. Its rest pose is processed as `process_anim` does: turned about +Y to face +Z
(by the hips and shoulders), the root's xz at the origin, scaled so the mean bone is HumanML3D's mean bone, the lowest joint on
the ground (y = 0). A motion feature row per joint is 13 numbers: the root-relative position (3), the parent's rotation as
continuous 6D (6; the root's own facing), the velocity in the root's frame (3) and foot contact (1). `recover_positions` is
`recover_from_bvh_ric_np` in numpy (no Motion package): rotations are matrices whose first two columns are the 6D.

`Placement` keeps how our skeleton was moved into AnyTop's frame so positions map back into ours (metres, canonical frame).
Finger chains are left out first when the skeleton has more joints than AnyTop takes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MAX_JOINTS = 143  # AnyTop's param_utils.MAX_JOINTS
FEATURES = 13  # AnyTop's param_utils.FEATS_LEN
MAX_PATH_LEN = 5  # graph distances are clipped here (param_utils.MAX_PATH_LEN)
FOOT_CONTACT_HEIGHT = 0.3  # param_utils.FOOT_CONTACT_HEIGHT_THRESH, in AnyTop's scaled units
FOOT_CONTACT_VELOCITY = 0.002  # param_utils.FOOT_CONTACT_VEL_THRESH
# The bone lengths of SMPL's offsets (param_utils.SMPL_OFFSETS[1:]); their mean is the bone every skeleton is scaled to.
SMPL_BONES = (0.1031, 0.1099, 0.1316, 0.3936, 0.3902, 0.1432, 0.4324, 0.4256, 0.0574, 0.1434, 0.1494, 0.2194, 0.1375, 0.1434,
              0.1030, 0.1316, 0.1230, 0.2568, 0.2631, 0.2660, 0.2699)
HML_AVG_BONELEN = float(np.mean(SMPL_BONES))
FOOT_WORDS = ("toe", "foot", "phalanx", "hoof", "ashi")  # get_common_features_from_T_pose's foot rule, on names
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
FACE = ("hip.r", "hip.l", "shoulder.r", "shoulder.l")  # [right hip, left hip, right shoulder, left shoulder]
# Our joint ids name the joint at a bone's head; AnyTop's Truebones names name the bone (Bip01_L_UpperArm). These are the names
# after AnyTop's T5Conditioner clean-up (prefix dropped, split on capitals, digits removed, L/R spelt out).
NAMES = {
    "hips": "Pelvis", "spine": "Spine", "neck": "Neck", "head": "Head", "jaw": "Jaw",
    "clavicle": "Clavicle", "shoulder": "Upper Arm", "elbow": "Forearm", "wrist": "Hand",
    "hip": "Thigh", "knee": "Calf", "ankle": "Foot", "toes": "Toe",
    "thumb": "Thumb", "index": "Index Finger", "middle": "Middle Finger", "ring": "Ring Finger", "pinky": "Pinky Finger",
}
SIDES = {"l": "Left", "r": "Right"}
TINY = 1e-9


@dataclass
class Placement:
    """Ours → AnyTop's: q = scale · R (p - origin) - [0, ground, 0]."""
    rotation: np.ndarray  # 3×3, a turn about +Y
    origin: np.ndarray  # the root's xz in our frame (y = 0)
    scale: float
    ground: float


@dataclass
class Skeleton:
    """A skeleton as AnyTop reads it, in BVH order."""
    ids: list[str]
    parents: np.ndarray  # int, -1 at the root
    names: list[str]  # what T5 embeds
    rest: np.ndarray  # (J, 3) in AnyTop's frame
    offsets: np.ndarray  # (J, 3): the root's position, then each joint from its parent
    feet: list[int]
    placement: Placement
    dropped: list[str] = field(default_factory=list)

    def hash(self) -> str:
        """The T5 embeddings depend on the names alone."""
        return hashlib.sha256(json.dumps(self.names).encode("utf-8")).hexdigest()


def t5_name(joint: str) -> str:
    """Our joint id as a Truebones-style bone name: 'elbow.l' → 'Left Forearm', 'spine.2' → 'Spine'."""
    parts = [p for p in joint.replace("_", ".").split(".") if p]
    side = SIDES.get(parts[-1].lower()) if len(parts) > 1 else None
    if side:
        parts = parts[:-1]
    words = [p for p in parts if not p.isdigit()]
    base = words[0].lower() if words else joint
    name = NAMES.get(base) or " ".join(w[:1].upper() + w[1:] for w in words) or joint
    if base in NAMES and len(words) > 1:
        name = " ".join([*(w[:1].upper() + w[1:] for w in words[1:]), name])
    return f"{side} {name}" if side else name


def is_digit(joint: str) -> bool:
    return joint.split(".")[0].lower() in DIGITS


def read_rig(data: Any) -> tuple[list[str], list[str | None], np.ndarray]:
    """ids, parent ids and head positions (metres) from `joints.json`."""
    joints = data.get("joints") if isinstance(data, dict) else None
    if not isinstance(joints, list) or not joints:
        raise ValueError("joints.json has no joints.")
    ids: list[str] = []
    parents: list[str | None] = []
    heads = []
    for k, joint in enumerate(joints):
        if not isinstance(joint, dict) or not isinstance(joint.get("id"), str) or not joint["id"]:
            raise ValueError(f"Joint {k} has no id.")
        parent = joint.get("parent")
        if parent is not None and not isinstance(parent, str):
            raise ValueError(f"The joint {joint['id']!r} has a parent that is not an id.")
        bone = joint.get("bone") if isinstance(joint.get("bone"), dict) else {}
        head = bone.get("head", joint.get("position"))
        try:
            head = np.asarray(head, np.float64).reshape(3)
        except Exception:
            raise ValueError(f"The joint {joint['id']!r} has no head position [x, y, z].") from None
        if not np.all(np.isfinite(head)):
            raise ValueError(f"The joint {joint['id']!r} has a position that is not finite.")
        ids.append(joint["id"])
        parents.append(parent)
        heads.append(head)
    if len(set(ids)) != len(ids):
        raise ValueError("joints.json names a joint twice.")
    return ids, parents, np.stack(heads)


def bvh_order(ids: list[str], parents: list[str | None]) -> list[int]:
    """Depth first from the one root, children in file order: every parent before its children."""
    index = {j: k for k, j in enumerate(ids)}
    roots = [k for k, p in enumerate(parents) if p is None]
    if len(roots) != 1:
        raise ValueError(f"The skeleton has {len(roots)} roots; AnyTop takes one.")
    children: dict[int, list[int]] = {k: [] for k in range(len(ids))}
    for k, p in enumerate(parents):
        if p is None:
            continue
        if p not in index:
            raise ValueError(f"The joint {ids[k]!r} has the parent {p!r}, which is not in the skeleton.")
        children[index[p]].append(k)
    order: list[int] = []
    stack = [roots[0]]
    while stack:
        k = stack.pop()
        order.append(k)
        stack.extend(reversed(children[k]))
    if len(order) != len(ids):
        raise ValueError("The skeleton is not one tree (a joint is its own ancestor).")
    return order


def facing(rest: np.ndarray, ids: list[str]) -> np.ndarray:
    """The turn about +Y that makes the body face +Z (get_root_quat on the rest pose); identity without hips and shoulders."""
    index = {j: k for k, j in enumerate(ids)}
    if not all(f in index for f in FACE):
        return np.eye(3)
    r_hip, l_hip, r_sdr, l_sdr = (rest[index[f]] for f in FACE)
    across = (r_hip - l_hip) + (r_sdr - l_sdr)
    forward = np.cross([0.0, 1.0, 0.0], across)
    forward[1] = 0.0
    if np.linalg.norm(forward) < TINY:
        return np.eye(3)
    a = -np.arctan2(forward[0], forward[2])
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def from_rig(data: Any, max_joints: int = MAX_JOINTS) -> Skeleton:
    """Our skeleton as AnyTop's. More joints than `max_joints`: the finger chains are left out; still too many is an error."""
    ids, parent_ids, heads = read_rig(data)
    order = bvh_order(ids, parent_ids)
    ids = [ids[k] for k in order]
    parent_ids = [parent_ids[k] for k in order]
    heads = heads[order]
    dropped: list[str] = []
    if len(ids) > max_joints:
        gone: set[str] = set()
        for j, p in zip(ids, parent_ids):
            if is_digit(j) or p in gone:
                gone.add(j)
        kept = len(ids) - len(gone)
        if not gone or kept > max_joints:
            without = f" ({kept} without the finger chains)" if gone else ""
            raise ValueError(f"The skeleton has {len(ids)} joints{without}; AnyTop takes at most {max_joints}.")
        dropped = [j for j in ids if j in gone]
        keep = [k for k, j in enumerate(ids) if j not in gone]
        ids, parent_ids, heads = [ids[k] for k in keep], [parent_ids[k] for k in keep], heads[keep]
    index = {j: k for k, j in enumerate(ids)}
    parents = np.array([-1 if p is None else index[p] for p in parent_ids], np.int64)
    rotation = facing(heads, ids)
    origin = np.array([heads[0, 0], 0.0, heads[0, 2]])
    turned = (heads - origin) @ rotation.T
    lengths = np.linalg.norm(turned[1:] - turned[parents[1:]], axis=1) if len(ids) > 1 else np.zeros(0)
    mean = float(lengths.mean()) if len(lengths) else 0.0
    if mean < TINY:
        raise ValueError("The skeleton's bones have no length.")
    scale = HML_AVG_BONELEN / mean
    scaled = turned * scale
    ground = float(scaled[:, 1].min())
    rest = scaled - np.array([0.0, ground, 0.0])
    offsets = rest.copy()
    offsets[1:] = rest[1:] - rest[parents[1:]]
    names = [t5_name(j) for j in ids]
    feet = [k for k, n in enumerate(names) if any(w in n.lower() for w in FOOT_WORDS)]
    for k in list(feet):
        feet.extend(c for c in np.flatnonzero(parents == k).tolist() if c not in feet)
    return Skeleton(ids=ids, parents=parents, names=names, rest=rest, offsets=offsets, feet=sorted(feet),
                    placement=Placement(rotation=rotation, origin=origin, scale=scale, ground=ground), dropped=dropped)


def to_ours(skeleton: Skeleton, positions: np.ndarray) -> np.ndarray:
    """AnyTop-frame positions (…, 3) back into our metres and canonical frame."""
    p = skeleton.placement
    q = np.asarray(positions, np.float64) + np.array([0.0, p.ground, 0.0])
    return (q / p.scale) @ p.rotation + p.origin


def to_anytop(skeleton: Skeleton, positions: np.ndarray) -> np.ndarray:
    """Our positions (…, 3) in AnyTop's frame (the inverse of `to_ours`)."""
    p = skeleton.placement
    return ((np.asarray(positions, np.float64) - p.origin) @ p.rotation.T) * p.scale - np.array([0.0, p.ground, 0.0])


def relations(parents: np.ndarray, max_path_len: int = MAX_PATH_LEN) -> tuple[np.ndarray, np.ndarray]:
    """create_topology_edge_relations: edge types (self 0, parent 1, child 2, sibling 3, none 4, end effector 5 on the diagonal)
    and tree distances clipped at `max_path_len`."""
    n = len(parents)
    edge = np.full((n, n), 4.0)
    for i in range(n):
        for j in range(n):
            if i == j:
                edge[i, j] = 0
            elif parents[j] == i:
                edge[i, j] = 2
            elif j == parents[i]:
                edge[i, j] = 1
            elif parents[j] == parents[i]:
                edge[i, j] = 3
        if not np.any(parents == i):
            edge[i, i] = 5
    depth = np.zeros(n, np.int64)
    for j in range(1, n):
        depth[j] = depth[parents[j]] + 1
    ancestors = [[j] for j in range(n)]
    for j in range(1, n):
        ancestors[j] = [j, *ancestors[parents[j]]]
    dist = np.zeros((n, n))
    for i in range(n):
        mine = set(ancestors[i])
        for j in range(i + 1, n):
            common = next(a for a in ancestors[j] if a in mine)
            dist[i, j] = dist[j, i] = depth[i] + depth[j] - 2 * depth[common]
    return edge, np.minimum(dist, max_path_len)


def rest_features(skeleton: Skeleton) -> np.ndarray:
    """(J, 13): the rest pose as AnyTop's first motion frame (tpos_first_frame), still unnormalised. Every joint keeps its rest
    rotation (6D identity), the root faces +Z, nothing moves, and a foot joint on the ground is in contact."""
    rest = skeleton.rest
    j = len(rest)
    features = np.zeros((j, FEATURES))
    ric = rest.copy()
    ric[:, [0, 2]] -= rest[0, [0, 2]]
    features[:, 0:3] = ric
    features[:, 3:9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    for k in skeleton.feet:
        if abs(rest[k, 1]) <= FOOT_CONTACT_HEIGHT:
            features[k, 12] = 1.0
    return features


def rotation_6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    """AnyTop's rotation_6d_to_matrix_np: Gram-Schmidt on the two columns; the matrix's columns are x, y, z."""
    x = d6[..., 0:3] / np.maximum(np.linalg.norm(d6[..., 0:3], axis=-1, keepdims=True), TINY)
    z = np.cross(x, d6[..., 3:6])
    z = z / np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), TINY)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def recover_positions(features: np.ndarray) -> np.ndarray:
    """(F, J, 13) denormalised features → (F, J, 3) positions in AnyTop's frame (recover_from_bvh_ric_np)."""
    data = np.asarray(features, np.float64)
    turn = rotation_6d_to_matrix(data[:, 0, 3:9])  # the root's facing per frame
    back = np.swapaxes(turn, -1, -2)  # its inverse
    root = np.zeros((len(data), 3))
    root[1:, [0, 2]] = data[:-1, 0, [9, 11]]
    root = np.einsum("fij,fj->fi", back, root)
    root = np.cumsum(root, axis=0)
    root[:, 1] = data[:, 0, 1]
    joints = np.einsum("fij,fkj->fki", back, data[:, 1:, 0:3])
    joints[..., 0] += root[:, None, 0]
    joints[..., 2] += root[:, None, 2]
    return np.concatenate([root[:, None], joints], axis=1)
