"""Pose correctives from simulated range-of-motion poses (3d-plan.md stage 9, the `flesh_correctives` op): the poses sampled inside
the joint ranges, linear blend skinning from a skinned body's weights, the simulated skin taken back to rest space, sparse
per-joint corrective shapes fitted by least squares, and the shapes written as morph targets the Blender rig drives.

DOFs. A deform joint of the skin (body.glb's joints are named by joint id) turns by a DOF of its skeleton.json record (rotations
only; a `TX`/`TY`/`TZ` slide is left out) inside its range (body.glb's `aistudioBody.limits`, else the DOF's `norm` for the body's
sex). As `skeleton.dof_transform` and the ROM sweep apply it: the child turns by sign × θ about the DOF's axis in the joint's frame
(skeleton.json `frame`, posed world mm: the frame body.glb is bound in), mirrored (S · R · S) for a right-side joint, so its world
turn about the joint centre is W · R · W⁻¹. A joint's DOFs compose in record order; a joint's world transform follows its parent's
(G_j = G_parent · D_j). Angles are measured from the bind pose, as the rig's drivers read them.

Poses (`sample_poses`): per DOF the anchors (`anchors`: ANCHORS angles per direction, the range's extent split evenly and rounded
to ROUND_DEG) each as a pose turning that DOF alone (the strata), extreme anchors first; then random combinations (each DOF turns
with probability RANDOM_SHARE, uniform inside its range), seeded. With fewer poses than strata, a quarter of the budget still goes
to combinations and the strata are taken round by round.

Skinning: v' = M_v · v with M_v = Σ w_jv G_j. The simulated skin s goes back to rest space by inverse skinning, c = A_v⁻¹ (s − v')
(A_v the 3×3 part of M_v), so v + c skinned again lands on s.

Correctives (MHR's sparse per-joint correctives, here linear in the rig's own driver): a shape per DOF and anchor a, named
`<joint>.<dof>@<degrees>`, plays with weight clamp(θ / a, 0, 1) (the rig's driver: 0 at rest, 1 at the anchor, clamped), and
the shapes add. Each DOF's shapes are limited to the vertices its joint moves: those weighted more than MASK_WEIGHT in all to the
joint, its parent and its children. Every vertex solves its own least squares over the shapes whose mask holds it (vertices
grouped by mask signature, ridge RIDGE against unsampled shapes). The error is the RMS of the residual (mm) over every pose and
the vertices of the DOFs that pose turns. Shapes whose largest delta is under MIN_SHAPE_MM are dropped.

No model judges anything; every number is measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from anatomy import gltf_rig

ANCHORS = 3  # anchor angles per direction of a DOF (flexion 45, 90, 135)
ROUND_DEG = 5.0
MIN_EXTENT_DEG = 5.0  # a direction of a DOF reaching less far than this has no anchors
RANDOM_SHARE = 0.25
MASK_WEIGHT = 0.02
RIDGE = 1e-6
MIN_SHAPE_MM = 0.05
UNIT = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
S3 = np.diag([-1.0, 1.0, 1.0])


def rotation(axis: Sequence[float], degrees: float) -> np.ndarray:
    """3×3 rotation of `degrees` about `axis` (right hand)."""
    a = np.asarray(axis, np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-30)
    x, y, z = a
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


@dataclass
class Dof:
    """One rotation DOF of a deform joint: skin joint `index`, `joint` and `dof` names, the joint frame (3×3) and centre (metres),
    the DOF's axis in that frame, its sign, whether the joint is a right-side mirror, and its range [lo, hi] in degrees."""
    index: int
    joint: str
    dof: str
    frame: np.ndarray
    pivot: np.ndarray
    axis: np.ndarray
    sign: float
    mirror: bool
    lo: float
    hi: float

    def turn(self, degrees: float) -> np.ndarray:
        """The world-from-bind 4×4 of this DOF at `degrees`, about the joint centre."""
        R = rotation(self.axis, self.sign * degrees)
        if self.mirror:
            R = S3 @ R @ S3
        R = self.frame @ R @ np.linalg.inv(self.frame)
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = self.pivot - R @ self.pivot
        return M

    def world_axis(self) -> list[float]:
        """The world axis the DOF turns about (positive angles right-handed about it)."""
        q = gltf_rig.matrix_to_quaternion(self.turn(30.0)[:3, :3])
        return (q[:3] / max(float(np.linalg.norm(q[:3])), 1e-30)).tolist()


def name(joint: str, dof: str, degrees: float) -> str:
    """The rig's corrective name: `<joint>.<dof>@<degrees>`."""
    return f"{joint}.{dof}@{float(degrees):g}"


def _axis(axis: Any, ns: Any) -> np.ndarray:
    if isinstance(axis, str):
        return np.asarray(UNIT[axis], np.float64)
    from . import expr

    names = expr.names_in(axis)
    if names and ns is None:
        raise ValueError(f"The DOF axis {axis} reads {', '.join(sorted(names))}, which nothing resolves.")
    space = (ns() if callable(ns) else ns) if names else {}
    return np.asarray(expr.value(axis, space).detach().cpu().numpy(), np.float64).reshape(3)


def joint_dofs(rig: gltf_rig.Rig, skeleton: Mapping[str, Any], limits: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
               ns: Any = None) -> list[Dof]:
    """Every rotation DOF of the skin's joints that skeleton.json describes and that has a range: from `limits` ({joint: {dof:
    [lo, hi]}}) or the DOF's `norm` for skeleton.json's `sex`. `ns` resolves the names of an expression axis (a mapping, or a
    callable returning one, called only when an axis needs it)."""
    sex = str(skeleton.get("sex") or "F")
    joints = skeleton.get("joints") or {}
    out: list[Dof] = []
    for j, joint in enumerate(rig.names):
        record = joints.get(joint)
        if not isinstance(record, Mapping) or record.get("frame") is None:
            continue
        frame = np.asarray(record["frame"], np.float64).reshape(4, 4)
        mirror = record.get("side") == "R" or (record.get("side") is None and joint.endswith("_R"))
        for dof in record.get("dofs") or []:
            axis = dof.get("axis", "X")
            if isinstance(axis, str) and (axis.startswith("T") or axis not in UNIT):
                continue
            bound = (limits or {}).get(joint, {}).get(dof["name"])
            if bound is None:
                table = dof.get("norm") if isinstance(dof.get("norm"), Mapping) else {}
                bound = table.get(sex) or table.get("both")
            if not bound or len(bound) != 2:
                continue
            lo, hi = float(min(bound)), float(max(bound))
            if max(-lo, hi) < MIN_EXTENT_DEG:
                continue
            out.append(Dof(index=j, joint=joint, dof=str(dof["name"]), frame=frame[:3, :3].copy(), pivot=frame[:3, 3] / 1000.0,
                           axis=_axis(axis, ns), sign=float(dof.get("sign", 1)), mirror=mirror, lo=lo, hi=hi))
    return out


def anchors(lo: float, hi: float) -> list[float]:
    """The anchor angles of a range: ANCHORS per direction reaching at least MIN_EXTENT_DEG, the extent split evenly, rounded to
    ROUND_DEG (never past the bound), farthest first within a direction; positive direction first."""
    out: list[float] = []
    for bound in (hi, lo):
        if abs(bound) < MIN_EXTENT_DEG:
            continue
        side = 1.0 if bound > 0 else -1.0
        picked: list[float] = []
        for k in range(ANCHORS, 0, -1):
            a = max(ROUND_DEG, round(abs(bound) * k / ANCHORS / ROUND_DEG) * ROUND_DEG)
            a = min(a, abs(bound))
            if a not in picked:
                picked.append(a)
        out += [side * a for a in picked]
    return out


def sample_poses(dofs: Sequence[Dof], count: int, seed: int) -> np.ndarray:
    """(count, D) angles in degrees, one row per pose (see the module docstring)."""
    if count < 1:
        raise ValueError("At least one pose is needed.")
    D = len(dofs)
    if not D:
        raise ValueError("The skin has no joint DOF with a range to sample.")
    rng = np.random.default_rng(int(seed))
    per = [anchors(d.lo, d.hi) for d in dofs]
    # round r: every DOF's r-th anchor of each direction (the farthest first), shuffled within the round
    rounds: list[list[tuple[int, float]]] = []
    for r in range(ANCHORS):
        row = []
        for d, angles in enumerate(per):
            for side in (1.0, -1.0):
                mine = [a for a in angles if np.sign(a) == side]
                if r < len(mine):
                    row.append((d, mine[r]))
        rounds.append([row[i] for i in rng.permutation(len(row))])
    strata = [s for row in rounds for s in row]
    singles = len(strata) if count >= len(strata) else max(1, count - count // 4)
    poses = np.zeros((count, D))
    for p, (d, a) in enumerate(strata[:singles]):
        poses[p, d] = a
    lo = np.array([d.lo for d in dofs])
    hi = np.array([d.hi for d in dofs])
    for p in range(singles, count):
        active = rng.random(D) < RANDOM_SHARE
        if not active.any():
            active[rng.integers(D)] = True
        poses[p, active] = rng.uniform(lo[active], hi[active])
    return poses


def pose_of(dofs: Sequence[Dof], angles: np.ndarray) -> dict[str, dict[str, float]]:
    """A pose row as {joint: {dof: degrees}}, the DOFs it turns only."""
    out: dict[str, dict[str, float]] = {}
    for d, a in zip(dofs, np.asarray(angles, np.float64)):
        if a != 0:
            out.setdefault(d.joint, {})[d.dof] = float(a)
    return out


def transforms(rig: gltf_rig.Rig, dofs: Sequence[Dof], angles: np.ndarray) -> np.ndarray:
    """Every skin joint's world-from-bind transform (J, 4, 4) for a pose row."""
    J = len(rig.names)
    local = np.repeat(np.eye(4)[None], J, axis=0)
    for d, a in zip(dofs, np.asarray(angles, np.float64)):
        if a != 0:
            local[d.index] = local[d.index] @ d.turn(a)
    world: list[np.ndarray | None] = [None] * J

    def resolve(i: int, depth: int = 0) -> np.ndarray:
        if world[i] is None:
            if depth > J:
                raise ValueError("The skin's joint tree has a cycle.")
            p = int(rig.parents[i])
            world[i] = local[i] if p < 0 else resolve(p, depth + 1) @ local[i]
        return world[i]

    return np.stack([resolve(i) for i in range(J)])


def skin(rig: gltf_rig.Rig, G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linear blend skinning of the rig's rest vertices by `G`: the posed vertices (n, 3) and each vertex's 3×3 blend (n, 3, 3)."""
    w = np.asarray(rig.weights, np.float64)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
    M = np.einsum("ns,nsij->nij", w, G[np.asarray(rig.joints, np.int64)][:, :, :3, :])
    v = np.asarray(rig.positions, np.float64)
    return np.einsum("nij,nj->ni", M[:, :, :3], v) + M[:, :, 3], M[:, :, :3]


def to_rest(blend: np.ndarray, simulated: np.ndarray, skinned: np.ndarray) -> np.ndarray:
    """The rest-space deltas (n, 3) that, skinned by `blend`, move `skinned` onto `simulated` (inverse skinning)."""
    return np.linalg.solve(blend, (np.asarray(simulated, np.float64) - skinned)[..., None])[..., 0]


def masks(rig: gltf_rig.Rig, dofs: Sequence[Dof]) -> np.ndarray:
    """(D, n) the vertices each DOF's joint moves: weighted more than MASK_WEIGHT to the joint, its parent and its children."""
    parents = np.asarray(rig.parents, np.int64)
    w = np.asarray(rig.weights, np.float64)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-30)
    joints = np.asarray(rig.joints, np.int64)
    per_joint: dict[int, np.ndarray] = {}
    out = np.zeros((len(dofs), rig.vertex_count), bool)
    for d, dof in enumerate(dofs):
        j = dof.index
        if j not in per_joint:
            group = [j, *np.flatnonzero(parents == j).tolist()]
            if parents[j] >= 0:
                group.append(int(parents[j]))
            per_joint[j] = (w * np.isin(joints, group)).sum(axis=1) > MASK_WEIGHT
        out[d] = per_joint[j]
    return out


def drive(angles: np.ndarray, shapes: Sequence[tuple[int, float]]) -> np.ndarray:
    """(P, S) every shape's weight in every pose: clamp(θ / anchor, 0, 1), as the rig's driver plays it."""
    angles = np.asarray(angles, np.float64)
    if not shapes:
        return np.zeros((len(angles), 0))
    d = np.array([s[0] for s in shapes], np.int64)
    a = np.array([s[1] for s in shapes], np.float64)
    return np.clip(angles[:, d] / a[None], 0.0, 1.0)


@dataclass
class Fit:
    """The fitted correctives: per shape its name, DOF index, anchor degrees, vertex indices and rest-space deltas (metres);
    `errorMm` the RMS residual, `dropped` the shapes under MIN_SHAPE_MM."""
    names: list[str]
    dof: list[int]
    degrees: list[float]
    index: list[np.ndarray]
    deltas: list[np.ndarray]
    error_mm: float
    dropped: int = 0
    peaks_mm: list[float] = field(default_factory=list)


def fit(angles: np.ndarray, deltas: np.ndarray, dofs: Sequence[Dof], mask: np.ndarray) -> Fit:
    """Least-squares sparse correctives for `deltas` (P, n, 3, rest space, metres) of the poses `angles` (P, D)."""
    angles = np.asarray(angles, np.float64)
    P, n = deltas.shape[0], deltas.shape[1]
    shapes = [(d, a) for d, dof in enumerate(dofs) for a in anchors(dof.lo, dof.hi)]
    W = drive(angles, shapes)
    shape_dof = np.array([s[0] for s in shapes], np.int64)
    members = [np.flatnonzero(mask[d]) for d in range(len(dofs))]
    where = []
    for d in range(len(dofs)):
        at = np.full(n, -1, np.int64)
        at[members[d]] = np.arange(len(members[d]))
        where.append(at)
    values = [np.zeros((len(members[d]), 3), np.float32) for d, _ in shapes]
    active = angles != 0
    region = np.zeros((P, n), bool)
    for p in range(P):
        if active[p].any():
            region[p] = mask[active[p]].any(axis=0)

    signature = np.packbits(mask.T, axis=1) if len(dofs) else np.zeros((n, 1), np.uint8)
    _, groups = np.unique(signature, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    order = np.argsort(groups, kind="stable")
    cuts = np.flatnonzero(np.diff(groups[order])) + 1
    squares, count = 0.0, 0
    for idx in np.split(order, cuts):
        if not len(idx):
            continue
        B = np.asarray(deltas[:, idx, :], np.float64).reshape(P, -1)
        cols = np.flatnonzero(mask[shape_dof, idx[0]]) if len(shapes) else np.zeros(0, np.int64)
        if len(cols):
            A = W[:, cols]
            N = A.T @ A
            N[np.diag_indices_from(N)] += RIDGE * max(float(np.trace(N)) / len(cols), 1.0)
            C = np.linalg.solve(N, A.T @ B)
            R = B - A @ C
            for k, s in enumerate(cols):
                values[s][where[shape_dof[s]][idx]] = C[k].reshape(-1, 3)
        else:
            R = B
        r2 = (R.reshape(P, len(idx), 3) ** 2).sum(axis=2)
        inside = region[:, idx]
        squares += float((r2 * inside).sum())
        count += int(inside.sum())
    error = float(np.sqrt(squares / count)) * 1000.0 if count else 0.0

    out = Fit(names=[], dof=[], degrees=[], index=[], deltas=[], error_mm=error)
    for s, (d, a) in enumerate(shapes):
        peak = float(np.linalg.norm(values[s], axis=1).max()) * 1000.0 if len(values[s]) else 0.0
        if peak < MIN_SHAPE_MM:
            out.dropped += 1
            continue
        out.names.append(name(dofs[d].joint, dofs[d].dof, a))
        out.dof.append(d)
        out.degrees.append(float(a))
        out.index.append(members[d])
        out.deltas.append(values[s])
        out.peaks_mm.append(peak)
    return out


def play(result: Fit, angles: np.ndarray, n: int) -> np.ndarray:
    """The correctives' rest-space deltas (n, 3) for one pose row, as the rig sums them."""
    out = np.zeros((n, 3))
    angles = np.asarray(angles, np.float64)
    for d, a, idx, values in zip(result.dof, result.degrees, result.index, result.deltas):
        w = float(np.clip(angles[d] / a, 0.0, 1.0))
        if w:
            out[idx] += w * values
    return out


def save(path: str | Path, result: Fit, dofs: Sequence[Dof], angles: np.ndarray) -> None:
    """correctives.npz: `names`, `joints`, `dofs`, `degrees`, `offsets` (S + 1) into the concatenated `index` (vertex, int32) and
    `deltas` (f32, metres, rest space), `errorMm`, the sampled `angles` (P, D) and the DOFs they turn (`dofJoints`, `dofNames`,
    `dofRanges`)."""
    offsets = np.concatenate([[0], np.cumsum([len(i) for i in result.index])]).astype(np.int64)
    np.savez_compressed(
        path, names=np.array(result.names, dtype=str), joints=np.array([dofs[d].joint for d in result.dof], dtype=str),
        dofs=np.array([dofs[d].dof for d in result.dof], dtype=str), degrees=np.asarray(result.degrees, np.float32),
        offsets=offsets,
        index=np.concatenate(result.index).astype(np.int32) if result.index else np.zeros(0, np.int32),
        deltas=np.concatenate(result.deltas).astype(np.float32) if result.deltas else np.zeros((0, 3), np.float32),
        errorMm=np.float64(result.error_mm), angles=np.asarray(angles, np.float32),
        dofJoints=np.array([d.joint for d in dofs], dtype=str), dofNames=np.array([d.dof for d in dofs], dtype=str),
        dofRanges=np.array([[d.lo, d.hi] for d in dofs], np.float32).reshape(-1, 2))


def local_rotations(rig: gltf_rig.Rig, G: np.ndarray) -> np.ndarray:
    """(J, 4) every skin joint's local rotation (x, y, z, w) in the pose `G`: its rest local rotation after the turn the pose
    gives it relative to its parent, in its bind frame."""
    bind = np.linalg.inv(np.asarray(rig.inverse_bind, np.float64))
    out = np.zeros((len(rig.names), 4))
    for j in range(len(rig.names)):
        p = int(rig.parents[j])
        parent = G[p] if p >= 0 else np.eye(4)
        delta = np.linalg.inv(bind[j]) @ np.linalg.inv(parent) @ G[j] @ bind[j]
        out[j] = gltf_rig.quaternion_multiply(rig.rotation[j], gltf_rig.matrix_to_quaternion(delta[:3, :3]))
    return out


def add_to_glb(glb_in: str | Path, glb_out: str | Path, names: Sequence[str], index: Sequence[np.ndarray],
               deltas: Sequence[np.ndarray]) -> dict[str, Any]:
    """Writes `glb_in` with the correctives as dense morph targets of its body mesh, after any it already has (the mesh's
    `extras.targetNames` extended, default weights 0; a weights animation already on the mesh keeps its tracks, the new targets
    held at 0). Returns { targets, added }."""
    from pygltflib import Attributes

    from anatomy.plan.sim.bake import _blocks, _mesh_node

    gltf, blob = gltf_rig.load_gltf(glb_in)
    node_index = _mesh_node(gltf)
    mesh = gltf.meshes[gltf.nodes[node_index].mesh]
    blocks, primitives = _blocks(gltf, mesh)
    count = sum(c for _, _, c in blocks)
    out = gltf_rig._Appender(gltf, blob)
    before = len(mesh.primitives[primitives[0][0]].targets or []) if primitives else 0
    if any(len(mesh.primitives[p].targets or []) != before for p, _ in primitives):
        raise ValueError("The GLB's primitives carry different numbers of morph targets.")
    per_block: list[list[int]] = [[] for _ in blocks]
    for idx, values in zip(index, deltas):
        dense = np.zeros((count, 3), np.float32)
        dense[np.asarray(idx, np.int64)] = values
        for b, (_, first, n) in enumerate(blocks):
            per_block[b].append(out.add(dense[first:first + n], "VEC3", gltf_rig.ARRAY_BUFFER, bounds=True))
    for p, block in primitives:
        mesh.primitives[p].targets = list(mesh.primitives[p].targets or []) + [Attributes(POSITION=a) for a in per_block[block]]
    old = list((mesh.extras or {}).get("targetNames") or [f"target{i}" for i in range(before)])
    mesh.extras = {**(mesh.extras or {}), "targetNames": [*old, *names]}
    mesh.weights = list(mesh.weights or [0.0] * before) + [0.0] * len(names)
    if before and names:
        for animation in gltf.animations:
            for channel in animation.channels:
                if channel.target.node != node_index or channel.target.path != "weights":
                    continue
                sampler = animation.samplers[channel.sampler]
                frames = int(gltf.accessors[sampler.input].count)
                values = gltf_rig.accessor(gltf, out.data, sampler.output).reshape(frames, before)
                padded = np.concatenate([values, np.zeros((frames, len(names)))], axis=1)
                sampler.output = out.add(padded.reshape(-1), "SCALAR")
    out.finish()
    Path(glb_out).write_bytes(b"".join(gltf.save_to_bytes()))
    return {"targets": before + len(names), "added": len(names)}
