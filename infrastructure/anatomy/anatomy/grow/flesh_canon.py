"""The reference anatomy the flesh stage carries into every character: the body plan's skeleton and muscle routing, grown once.

The plan (`anatomy/plans/human`, docs/design.md) grows a real skeleton (every bone a closed surface) and routes every muscle
along its attachments, vias and wraps (`anatomy.plan.muscles`). Growing it costs minutes (the routing is most of it) and it does
not depend on the character, so it is grown once at the plan's default adult female dials in a T pose that matches the
carrier's (arms abducted 90 degrees, palms down) and kept as plain arrays:

- every bone's surface, decimated to BONE_FACES in all (millimetres, the plan's frame: +Y up, +Z front, +X the subject's left,
  the soles on y = 0, the hip centres on z = 0);
- every joint centre (instance id → point) and the named landmarks the head's fit uses (LANDMARKS: the orbits' centres);
- every muscle fibre the plan routed: a strand's or a sheet fibre's centreline with its two section radii, its face normal and
  the arc span of its belly (outside it the fibre is tendon), tagged with its muscle instance, group and layer.

Where it is kept: `$ANATOMY_FLESH_CANON` (a folder) when set, else `/opt/flesh-canon` (baked into the image at build time:
`python -m anatomy.grow.flesh_canon /opt/flesh-canon`), else `$ANATOMY_DATA/cache/flesh` (the worker's data volume); a miss
grows it and writes it to the first writable of those. The file is named by the plan's content hash and CANON_VERSION, so an
edited plan grows again.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

CANON_VERSION = 2
PLAN = "human"
SEX = "F"
ARM_ABDUCTION = 90.0  # degrees: the carrier's T
PRONATION = 90.0  # palms down
BONE_VOXEL = 1.5  # mm, extraction
BONE_FACES = 360_000  # triangles over every bone after decimation
BONE_FLOOR = 120  # fewest a small bone keeps
BAKED = Path("/opt/flesh-canon")

Progress = Callable[[str, float, float], None]
LANDMARKS = {"orbit_center_L": ("skull.orbit_center", "L"), "orbit_center_R": ("skull.orbit_center", "R")}


@dataclass(frozen=True)
class Canon:
    bone_names: tuple[str, ...]          # plan bone instance ids
    bone_V: np.ndarray                   # (n, 3) float32 mm, every bone's vertices
    bone_F: np.ndarray                   # (m, 3) int32 into bone_V
    bone_of_vertex: np.ndarray           # (n,) int16 index into bone_names
    bone_of_face: np.ndarray             # (m,) int16
    joints: dict[str, np.ndarray]        # joint instance id → (3,) mm
    landmarks: dict[str, np.ndarray]     # named bone landmarks → (3,) mm (LANDMARKS)
    muscle_names: tuple[str, ...]        # muscle instance ids
    muscle_group: tuple[str, ...]        # their groups
    muscle_layer: np.ndarray             # (M,) int16, 1 deepest
    fibre_muscle: np.ndarray             # (S,) int16 into muscle_names
    fibre_start: np.ndarray              # (S + 1,) int32 offsets into the fibre point arrays
    fibre_span: np.ndarray               # (S, 2) float32 belly start and end (arc fraction)
    fibre_points: np.ndarray             # (K, 3) float32 mm
    fibre_rx: np.ndarray                 # (K,) width radius, mm
    fibre_ry: np.ndarray                 # (K,) thickness radius, mm
    fibre_up: np.ndarray                 # (K, 3) unit normal of the fibre's flat face

    def bone_mesh(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Bone i's own vertices and faces (indices local to its vertices)."""
        vid = np.nonzero(self.bone_of_vertex == i)[0]
        faces = self.bone_F[self.bone_of_face == i]
        if not len(vid):
            return np.zeros((0, 3), np.float64), np.zeros((0, 3), np.int64)
        remap = np.full(len(self.bone_V), -1, np.int64)
        remap[vid] = np.arange(len(vid))
        return self.bone_V[vid].astype(np.float64), remap[faces]

    def fibre(self, s: int) -> slice:
        return slice(int(self.fibre_start[s]), int(self.fibre_start[s + 1]))


def plan_hash() -> str:
    """The plan folder's content (every file's path and bytes) and CANON_VERSION, hashed."""
    from anatomy.plan.schema import PLANS

    h = hashlib.sha256(f"flesh-canon/{CANON_VERSION}/{SEX}/{ARM_ABDUCTION}/{PRONATION}/{BONE_FACES}".encode())
    folder = PLANS / PLAN
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            h.update(str(path.relative_to(folder)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _folders() -> list[Path]:
    out = []
    if os.environ.get("ANATOMY_FLESH_CANON"):
        out.append(Path(os.environ["ANATOMY_FLESH_CANON"]))
    out.append(BAKED)
    out.append(Path(os.environ.get("ANATOMY_DATA", "/data")) / "cache" / "flesh")
    return out


_MEMO: dict[str, Canon] = {}


def load(progress: Progress | None = None) -> tuple[Canon, dict]:
    """The reference anatomy and how it was found: {"key", "path", "hit", "seconds"} (grown and kept on a miss)."""
    key = plan_hash()
    if key in _MEMO:
        return _MEMO[key], {"key": key, "path": None, "hit": True, "seconds": 0.0}
    t0 = time.monotonic()
    name = f"canon-{key}.npz"
    for folder in _folders():
        path = folder / name
        if path.is_file():
            canon = read(path)
            _MEMO[key] = canon
            return canon, {"key": key, "path": str(path), "hit": True, "seconds": round(time.monotonic() - t0, 2)}
    canon = grow(progress)
    kept = None
    for folder in _folders():
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / f".{name}.{os.getpid()}.tmp.npz"
            write(tmp, canon)
            tmp.replace(folder / name)
            kept = str(folder / name)
            break
        except OSError:
            continue
    _MEMO[key] = canon
    return canon, {"key": key, "path": kept, "hit": False, "seconds": round(time.monotonic() - t0, 2)}


def write(path: Path, c: Canon) -> None:
    joint_names = sorted(c.joints)
    np.savez_compressed(
        path, bone_names=np.array(c.bone_names), bone_V=c.bone_V, bone_F=c.bone_F, bone_of_vertex=c.bone_of_vertex,
        bone_of_face=c.bone_of_face, joint_names=np.array(joint_names),
        landmark_names=np.array(sorted(c.landmarks)), landmark_points=np.array([c.landmarks[k] for k in sorted(c.landmarks)],
                                                                               np.float32).reshape(-1, 3),
        joint_points=np.array([c.joints[j] for j in joint_names], np.float32), muscle_names=np.array(c.muscle_names),
        muscle_group=np.array(c.muscle_group), muscle_layer=c.muscle_layer, fibre_muscle=c.fibre_muscle,
        fibre_start=c.fibre_start, fibre_span=c.fibre_span, fibre_points=c.fibre_points, fibre_rx=c.fibre_rx,
        fibre_ry=c.fibre_ry, fibre_up=c.fibre_up)


def read(path: Path) -> Canon:
    with np.load(path, allow_pickle=False) as d:
        return Canon(
            bone_names=tuple(str(x) for x in d["bone_names"]), bone_V=d["bone_V"], bone_F=d["bone_F"],
            bone_of_vertex=d["bone_of_vertex"], bone_of_face=d["bone_of_face"],
            joints={str(k): v.astype(np.float64) for k, v in zip(d["joint_names"], d["joint_points"])},
            landmarks={str(k): v.astype(np.float64) for k, v in zip(d["landmark_names"], d["landmark_points"])},
            muscle_names=tuple(str(x) for x in d["muscle_names"]), muscle_group=tuple(str(x) for x in d["muscle_group"]),
            muscle_layer=d["muscle_layer"], fibre_muscle=d["fibre_muscle"], fibre_start=d["fibre_start"],
            fibre_span=d["fibre_span"], fibre_points=d["fibre_points"], fibre_rx=d["fibre_rx"], fibre_ry=d["fibre_ry"],
            fibre_up=d["fibre_up"])


def _np(t) -> np.ndarray:
    return t.detach().to("cpu").double().numpy()


def _decimate(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    if len(F) <= target:
        return V, F
    import open3d as o3d

    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    m = m.simplify_quadric_decimation(int(target))
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices), np.asarray(m.triangles, np.int64)


def grow(progress: Progress | None = None, *, muscles: bool = True, voxel: float = BONE_VOXEL,
         bone_faces: int = BONE_FACES) -> Canon:
    """Grows the plan's skeleton and muscles (minutes) and returns them as arrays; without `muscles` the bones alone (seconds,
    for tests), at `voxel` mm and `bone_faces` triangles in all."""
    import torch

    from anatomy.plan import body, grid
    from anatomy.plan.resolve import resolve
    from anatomy.plan.schema import load_plan

    say = progress or (lambda stage, value, maximum: None)
    plan = load_plan(PLAN)
    res = resolve(plan, {"sex": SEX}, 0)
    pose = {}
    for s in "LR":
        pose[f"glenohumeral_{s}"] = {"abduction": ARM_ABDUCTION}
        pose[f"radioulnar_{s}"] = {"pronation": PRONATION}
    say("reference skeleton", 0, 3)
    build = body.grow(plan, res, pose, "skeleton", parts=("bone", "muscle"))
    joints = {k: _np(v[:3, 3]) for k, v in build.skel.joints.items()}
    landmarks = {k: _np(body.named_point(build.skel, ref, side)) for k, (ref, side) in LANDMARKS.items()}

    ids = list(build.bones)
    meshes = []
    for i, bid in enumerate(ids):
        say("reference bones", i, len(ids))
        V, F = grid.extract_parts({bid: build.bones[bid].world}, voxel)[bid]
        meshes.append((bid, np.asarray(V, np.float64), np.asarray(F, np.int64)))
    total = sum(len(F) for _, _, F in meshes) or 1
    names, Vs, Fs, bv, bf = [], [], [], [], []
    base = 0
    for bid, V, F in meshes:
        if not len(F):
            continue
        V, F = _decimate(V, F, max(BONE_FLOOR, int(bone_faces * len(F) / total)))
        k = len(names)
        names.append(bid)
        Vs.append(V.astype(np.float32))
        Fs.append((F + base).astype(np.int32))
        bv.append(np.full(len(V), k, np.int16))
        bf.append(np.full(len(F), k, np.int16))
        base += len(V)

    say("reference muscles", 1, 3)
    if muscles:
        build = body.grow(plan, res, pose, "muscles", parts=("bone", "muscle"), resume=build,
                          progress=lambda stage, done, total: say("reference muscles", done, max(total, 1)))
    m_names, m_group, m_layer = [], [], []
    f_muscle, f_start, f_span, pts, rx, ry, up = [], [0], [], [], [], [], []

    def add(k: int, P, RX, RY, UP, s0: float, s1: float) -> None:
        P, RX, RY, UP = _np(P), _np(RX), _np(RY), _np(UP)
        if len(P) < 2:
            return
        f_muscle.append(k)
        f_span.append((s0, s1))
        pts.append(P)
        rx.append(RX)
        ry.append(RY)
        up.append(UP)
        f_start.append(f_start[-1] + len(P))

    with torch.no_grad():
        for mid, m in (build.muscles.items() if muscles else ()):
            k = len(m_names)
            m_names.append(mid)
            m_group.append(str(getattr(m, "group", "") or ""))
            m_layer.append(int(getattr(m, "layer", 4) or 4))
            for s in m.strands:
                if not s.guide:
                    add(k, s.points, s.rx, s.ry, s.up, float(s.s0), float(s.s1))
            for sh in m.sheets:
                for f in range(sh.points.shape[0]):
                    add(k, sh.points[f], sh.rx[f], sh.ry[f], sh.up[f], float(sh.s0), float(sh.s1))
    say("reference anatomy", 3, 3)
    return Canon(
        bone_names=tuple(names), bone_V=np.concatenate(Vs), bone_F=np.concatenate(Fs), bone_of_vertex=np.concatenate(bv),
        bone_of_face=np.concatenate(bf), joints=joints, landmarks=landmarks, muscle_names=tuple(m_names), muscle_group=tuple(m_group),
        muscle_layer=np.array(m_layer, np.int16), fibre_muscle=np.array(f_muscle, np.int16),
        fibre_start=np.array(f_start, np.int32), fibre_span=np.array(f_span, np.float32).reshape(-1, 2),
        fibre_points=_cat(pts, (0, 3)), fibre_rx=_cat(rx, (0,)), fibre_ry=_cat(ry, (0,)), fibre_up=_cat(up, (0, 3)))


def _cat(items: list, shape: tuple) -> np.ndarray:
    return np.concatenate(items).astype(np.float32) if items else np.zeros(shape, np.float32)


def bake(folder: str | Path) -> Path:
    """Grows the reference anatomy into `folder` (the image's build step)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"canon-{plan_hash()}.npz"
    if not path.is_file():
        write(path, grow(lambda stage, value, maximum: print(f"{stage} {value:g}/{maximum:g}", flush=True)))
    return path


if __name__ == "__main__":  # pragma: no cover
    print(bake(sys.argv[1] if len(sys.argv) > 1 else BAKED))
