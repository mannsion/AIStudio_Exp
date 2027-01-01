"""`anatomy_fit` part `skeleton` (3d-plan.md §1 stage 5, B2.6): the body plan's own skeleton fitted inside a shell.

The shell is `shell_prepare`'s: a closed skin mesh in the character frame (GLB, metres, +Y up, +Z the subject's front, +X the
subject's left, the soles on y = 0, the A-pose the views are drawn in), with its landmarks.json (`aistudio.landmarks/1`, the
COCO-WholeBody names: `nose`, `left_shoulder`, `face_0`…`face_67`, `left_hand_0`…`_20`). Nothing of the shell becomes bone: the
skeleton is grown by the plan from its dials (`anatomy.ops.plan_build`'s resolve, skeleton and bones steps, its build cache and its
extraction), and the shell only moves those dials.

1. Proportions, solved together (`solve_proportions`): the length and breadth multipliers (thigh, shank, upper_arm, forearm,
   hands, feet, torso, neck, head_size, shoulders, hips) and the stature, by least squares (SciPy's trust-region reflective inside
   each dial's range, at most SOLVE_EVALS evaluations; soft-L1, so a measure off by more than LOSS_SCALE, a bad landmark, counts
   linearly). An evaluation grows the skeleton alone at the dials it tries (no build cache), places the plan's keypoints
   (`anatomy.plan.keypoints`, the dwpose set: joint centres, landmarks and their offsets) on the shell by the mean offset of the
   shoulder-to-ankle joints (OFFSET_KEYPOINTS) and compares them with the shell's: where the shell's point lies on its surface
   (|signed distance| ≤ SURFACE_MM), a joint of ours is taken at its closest shell point (the same kind of point on both sides: a
   closest point keeps a limb's length along it), while a skin keypoint stays at its skin offset (taken onto the shell along its
   skin step it would land on the shell's own point: a toe's step runs along the foot, and the foot's length would vanish from its
   measure). The residuals are the log ratios ours / the shell's of the mold's
   measures (`anatomy.plan.mold.triangulate`: the limb, hand and foot lengths per side, the shoulder and hip breadths, the torso,
   the neck and the head), our top (the stature's landmark plus scalp, placed) less the shell's times TOP_WEIGHT, and each
   multiplier's change times RIDGE. The Jacobian is taken by finite differences, so the dials' coupling is solved, not iterated
   (the stature's closure rescales the whole spine, so the torso and neck dials only split it between them; the stature scales
   every bone), and the ridge keeps what no measure sees, the torso and neck dials' common scale, where it was. `proportions:
   "population"` keeps each multiplier inside the ANSUR II prior's ±2 sd (`anatomy.plan.mold.dials.bound`) and the stature inside
   the prior's ±2 sd; `free` follows the landmarks inside the dials' own ranges. The solved dials are rounded and the skeleton is
   grown at them through plan_build's build cache.
2. Bones inside: every bone extracted (the plan_build voxel of the quality, at most 1.5 mm), placed by the offset and kept inside
   the skin with COVER_MM of cover: on the shell's signed distance (`Shell`, negative inside) the
   IPC barrier (`anatomy.math.barrier`) over the bone's vertices pushes the bone inward along the shell's normals, a rigid nudge
   of at most MAX_NUDGE_MM; a bone squeezed from opposite sides cannot be nudged. A shoulder or hip bone still short of cover on
   its lateral side shrinks its breadth dial (`shoulders`, `hips`) by what is missing and the skeleton is grown again (at most
   SHRINK_PASSES). The thinnest cover and the worst left-right mismatch (joint centres mirrored about the midline, and the
   nudges of paired bones) are reported.
3. Written: layers.glb, layers.view.glb, measurements.json and preview.png by plan_build's writer, skeleton.json with every point
   placed on the shell (its `shellOffsetMm` and each nudged bone's `nudgeMm`: the tissue fit grows on the same placement),
   landmarks.json (the shell's own points, `joint:<id>` for every joint, and the anatomical ids of 3d-plan.md §5b: the face's and
   ears' from the shell's points or ours carried onto it, the rest cast from the skeleton's named points onto the shell; an id
   that cannot be placed is left out and listed in report.json) and report.json (the proportion solve with its measures, the
   shrinks, cover per bone, skipped ids).

Live: the shell on layer `shell`, the proportions' evaluations as a step (a log line per dial they changed), every bone on layer
`bone` as it is placed (a shrink pass replaces them), the ligaments, and the numbers `residualMm` (as the solve lowers it, then
the fitted skeleton's), `boneCoverMm` (overall and per bone short of cover) and `jointSymmetryMm`.
"""
from __future__ import annotations

import json
import math
import re
import time
from typing import Any, Callable, Mapping

import numpy as np
import torch

from anatomy.job import Job
from anatomy.live import Feed

SCHEMA = "aistudio.landmarks/1"
SHELL_GLB_SCALE = 1000.0  # the shell is metres; the plan is millimetres
LANDMARKS, SKELETON, REPORT = "landmarks.json", "skeleton.json", "report.json"
POSE = "A"  # the views are drawn in the plan's A-pose (stages/shared.ts grows every build in it)
SOLVE_EVALS = 200  # the most skeletons the proportion solve grows (about a second each)
DIFF_STEP = 2e-3  # its finite differences, relative to each value
XTOL = 1e-5  # it stops once a step moves the dials less than this (relative); they keep 3 decimals
LOSS_SCALE = 0.02  # soft-L1 scale of a measure's log ratio: a measure off by more (a bad landmark) counts linearly
RIDGE = 0.05  # a multiplier's change from where the solve started, as a residual (log-ratio units per unit of multiplier)
TOP_WEIGHT = 1e-3  # a millimetre between our top and the shell's weighs like a 0.1 % length
SURFACE_MM = 3.0  # a shell landmark this close to its surface is a surface point
OFFSET_KEYPOINTS = tuple(range(5, 17))  # shoulders, elbows, wrists, hips, knees, ankles: joint centres on both sides
MIN_OFFSET_POINTS = 4
COVER_MM = 4.0  # GATE_BOUNDS.boneCoverMm
MAX_NUDGE_MM = 8.0
NUDGE_STEP_MM = 1.0
NUDGE_ITERATIONS = 40
SQUEEZED = 0.3  # |Σ w n| / Σ w below this: the shell presses from opposite sides
SHRINK_PASSES = 2
LATERAL = 0.6  # mean |n_x| of a bone's short points that makes its failure a breadth
BREADTH = {"shoulders": ("clavicle", "scapula", "humerus"), "hips": ("pelvis", "hip_bone", "sacrum", "femur")}
SHELL_FACES = 60000
SIGN_RAYS = 3  # rays whose majority of crossings gives a shell point's inside or out
RAY_STEP_MM = 2.0
RAY_REACH_MM = 400.0
APEX_MM = 50.0  # ESTIMATE: the window around a nipple ray's hit searched for the breast's most anterior point
NIPPLE_LEVEL = 0.68  # ESTIMATE: share of the way from T12/L1 to C7/T1 (the 4th intercostal space)
NIPPLE_SPREAD = 0.29  # ESTIMATE: half the inter-nipple distance as a share of the glenohumeral distance
GLANS_BOX = (25.0, 220.0)  # ESTIMATE: half-width and drop (mm) of the box below the penis base the glans tip is looked for in

COCO_BODY = ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
             "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
             "right_ankle", "left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel")
FACE = 23
# anatomical id → COCO-WholeBody index (iBUG 68 + 23 for the face): the shell's point when it has one, else ours carried onto it
FACE_POINTS = {"eye_outer_R": FACE + 36, "eye_inner_R": FACE + 39, "eye_inner_L": FACE + 42, "eye_outer_L": FACE + 45,
               "nostril_R": FACE + 31, "nostril_L": FACE + 35, "mouth_corner_R": FACE + 48, "mouth_corner_L": FACE + 54,
               "lip_upper": FACE + 51, "lip_lower": FACE + 57, "ear_L": 3, "ear_R": 4}


def coco_name(k: int) -> str:
    """The COCO-WholeBody name of keypoint index k (the names landmarks.json uses)."""
    if k < FACE:
        return COCO_BODY[k]
    if k < 91:
        return f"face_{k - FACE}"
    if k < 112:
        return f"left_hand_{k - 91}"
    return f"right_hand_{k - 112}"


COCO_INDEX = {coco_name(k): k for k in range(133)}


# ---------------------------------------------------------------------------------------------------------------- the shell


class Shell:
    """A closed skin mesh in millimetres: signed distance (negative inside), closest points and outward normals, answered by one
    ray-casting scene (Open3D, built on first use: the fit asks thousands of times; the sign is the majority of SIGN_RAYS rays'
    crossings, so a hole shell_prepare left does not flip it)."""

    def __init__(self, V, F):
        self.V = np.ascontiguousarray(np.asarray(V, np.float64).reshape(-1, 3))
        self.F = np.ascontiguousarray(np.asarray(F, np.int64).reshape(-1, 3))
        if not len(self.F):
            raise ValueError("The shell has no triangles.")
        self._scene: Any = None

    def _ready(self) -> Any:
        from anatomy.ops.raycast import make_scene

        if self._scene is None:
            self._scene = make_scene(self.V, self.F)
        return self._scene

    def _query(self, P) -> Any:
        import open3d as o3d

        self._ready()
        return o3d.core.Tensor(np.ascontiguousarray(P, np.float32))


    def sdf(self, P) -> np.ndarray:
        P = np.asarray(P, np.float64).reshape(-1, 3)
        if not len(P):
            return np.zeros(0)
        q = self._query(P)
        return self._scene.compute_signed_distance(q, nsamples=SIGN_RAYS).numpy().astype(np.float64)

    def closest(self, P) -> np.ndarray:
        P = np.asarray(P, np.float64).reshape(-1, 3)
        if not len(P):
            return P
        q = self._query(P)
        return self._scene.compute_closest_points(q)["points"].numpy().astype(np.float64)

    def normals(self, P, s=None) -> np.ndarray:
        """The outward direction of the distance field at each point (from the closest point; zero where it is degenerate)."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        s = self.sdf(P) if s is None else np.asarray(s, np.float64)
        d = P - self.closest(P)
        length = np.linalg.norm(d, axis=1, keepdims=True)
        n = np.where(length > 1e-9, d / np.maximum(length, 1e-12), 0.0)
        return n * np.where(s < 0, -1.0, 1.0)[:, None]

    @property
    def top(self) -> float:
        return float(self.V[:, 1].max())


def load_shell(path) -> Shell:
    from anatomy.mesh import load_mesh

    V, F = load_mesh(path)
    return Shell(V * SHELL_GLB_SCALE, F)


def load_landmarks(path) -> dict[str, np.ndarray]:
    """landmarks.json's points in millimetres."""
    try:
        doc = json.loads(open(path, encoding="utf-8").read())
    except (OSError, ValueError) as error:
        raise ValueError(f"The landmarks are not readable JSON: {error}") from None
    points = doc.get("points") if isinstance(doc, dict) else None
    if not isinstance(points, dict):
        raise ValueError(f"The landmarks must be {{\"schema\": \"{SCHEMA}\", \"points\": {{id: [x, y, z]}}}}.")
    out = {}
    for name, p in points.items():
        if not (isinstance(p, list) and len(p) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in p)):
            raise ValueError(f"Landmark {name!r} must be [x, y, z] in metres.")
        out[str(name)] = np.asarray(p, np.float64) * SHELL_GLB_SCALE
    return out


def shell_indexed(points: Mapping[str, np.ndarray]) -> dict[int, np.ndarray]:
    """The shell's COCO-WholeBody points by keypoint index."""
    return {COCO_INDEX[name]: p for name, p in points.items() if name in COCO_INDEX}


def ray_exit(shell: Shell, origin, direction, reach: float = RAY_REACH_MM) -> np.ndarray | None:
    """Where a ray from `origin` along `direction` first leaves the shell (inside to outside), bisected; None if it never does."""
    u = np.asarray(direction, np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    o = np.asarray(origin, np.float64)
    ts = np.arange(0.0, reach + RAY_STEP_MM, RAY_STEP_MM)
    s = shell.sdf(o[None] + ts[:, None] * u[None])
    out = np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]
    if not len(out):
        return None
    lo, hi = float(ts[out[0]]), float(ts[out[0] + 1])
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if shell.sdf((o + mid * u)[None])[0] < 0:
            lo = mid
        else:
            hi = mid
    return o + 0.5 * (lo + hi) * u


# ---------------------------------------------------------------------------------------------------------------- proportions


def our_keypoints(skel: Any) -> dict[int, np.ndarray]:
    """The plan's dwpose keypoints of a grown skeleton (mm, posed; skin points at their offsets) by index."""
    from anatomy.plan.keypoints import keypoints3d

    with torch.no_grad():
        P, mask = keypoints3d(skel)
    P = P.detach().to(torch.float64).cpu().numpy()
    return {k: P[k] for k in range(len(P)) if bool(mask[k])}


def our_skin(skel: Any) -> set[int]:
    """Our skin keypoints by index: those with a skin step (`anatomy.plan.keypoints.keypoint_rays`)."""
    from anatomy.plan.keypoints import keypoint_rays

    with torch.no_grad():
        _, mask, D = keypoint_rays(skel)
    moved = D.detach().abs().sum(-1) > 0
    return {k for k in range(len(D)) if bool(mask[k]) and bool(moved[k])}


def placement(shell_pts: Mapping[int, np.ndarray], ours: Mapping[int, np.ndarray]) -> np.ndarray | None:
    """The translation that puts our joint centres on the shell's (their mean difference), None with too few of them."""
    ks = [k for k in OFFSET_KEYPOINTS if k in shell_pts and k in ours]
    if len(ks) < MIN_OFFSET_POINTS:
        return None
    return np.mean([shell_pts[k] - ours[k] for k in ks], axis=0)


def on_surface(shell: Shell, shell_pts: Mapping[int, np.ndarray]) -> set[int]:
    """The shell's points that lie on its surface (|signed distance| ≤ SURFACE_MM)."""
    keys = sorted(shell_pts)
    if not keys:
        return set()
    s = shell.sdf(np.array([shell_pts[k] for k in keys], np.float64))
    return {k for k, d in zip(keys, s) if abs(float(d)) <= SURFACE_MM}


def compare(shell: Shell, shell_pts: Mapping[int, np.ndarray], ours: Mapping[int, np.ndarray], offset,
            surface: set[int] | None = None, skin: set[int] | None = None) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """(the shell's points, ours placed by `offset`) over the keypoints both have; where the shell's is on its surface
    (`surface`, found when not given), ours is its closest shell point, unless it is a skin keypoint (`skin`: it stays at its skin
    offset, so a measure along its skin step keeps our length)."""
    keys = sorted(set(shell_pts) & set(ours))
    if not keys:
        return {}, {}
    surface = on_surface(shell, shell_pts) if surface is None else surface
    skin = skin or set()
    S = np.array([shell_pts[k] for k in keys], np.float64)
    O = np.array([ours[k] for k in keys], np.float64) + np.asarray(offset, np.float64)
    nearest = [i for i, k in enumerate(keys) if k in surface and k not in skin]
    if nearest:
        O[nearest] = shell.closest(O[nearest])
    return {k: S[i] for i, k in enumerate(keys)}, {k: O[i] for i, k in enumerate(keys)}


def residual(td: Mapping[int, np.ndarray], to: Mapping[int, np.ndarray]) -> float | None:
    """The mean distance (mm) between the shell's points and ours."""
    keys = [k for k in td if k in to]
    return float(np.mean([np.linalg.norm(td[k] - to[k]) for k in keys])) if keys else None


def _num(x: Any, default: float) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach())
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else default


def clamp(spec: Mapping[str, Any] | None, dial: str, value: float, prior: Any, proportions: str) -> float:
    """A multiplier inside its range, and with `population` inside the prior's ±2 sd."""
    from anatomy.plan.mold import dials as D

    if proportions == "population":
        return D.bound(spec, dial, value, prior)
    lo, hi = -math.inf, math.inf
    if spec:
        lo, hi = float(spec.get("min", lo)), float(spec.get("max", hi))
    return min(max(value, lo), hi)


def bounds(spec: Mapping[str, Any] | None, dial: str, prior: Any, proportions: str) -> tuple[float, float]:
    """A dial's range in the solve: its own and, with `population`, inside the prior's ±2 sd (`anatomy.plan.mold.dials.bound` for
    a multiplier, the prior's mean ± 2 sd for the stature)."""
    from anatomy.plan.mold import dials as D

    lo, hi = -math.inf, math.inf
    if spec:
        lo, hi = float(spec.get("min", lo)), float(spec.get("max", hi))
    if proportions != "population":
        return lo, hi
    if dial != "stature":
        return D.bound(spec, dial, -math.inf, prior), D.bound(spec, dial, math.inf, prior)
    if prior is not None:
        try:
            mean, sd = float(prior.mean[prior.index("stature")]), prior.sd("stature")
            lo, hi = max(lo, mean - 2.0 * sd), min(hi, mean + 2.0 * sd)
        except (KeyError, ValueError, IndexError):
            pass
    return lo, hi


def measures(td: Mapping[int, np.ndarray], to: Mapping[int, np.ndarray]) -> dict[str, tuple[str, float, float]]:
    """The proportion measures both sides have, id → (dial, the shell's mm, ours mm): the mold's lengths and breadths per pair
    (`triangulate.LENGTHS`), the torso (shoulder middle to hip middle), the neck (shoulder middle to ear middle, which holds part
    of the head too) and the head (the eyes' middle to the chin, frontal)."""
    from anatomy.plan.mold import triangulate as T

    out: dict[str, tuple[str, float, float]] = {}
    for dial, pairs in T.LENGTHS.items():
        for a, b in pairs:
            s, o = T.distance(td, a, b), T.distance(to, a, b)
            if s and o:
                out[f"{dial} {coco_name(a)}-{coco_name(b)}"] = (dial, s, o)
    for dial, length in (("torso", T.torso_length), ("neck", T.neck_length), ("head_size", T.eye_chin)):
        s, o = length(td), length(to)
        if s and o:
            out[dial] = (dial, s, o)
    return out


class _Spent(Exception):
    """The proportion solve used its evaluations."""


STATUS = {0: "out of evaluations", 1: "gradient settled", 2: "cost settled", 3: "dials settled", 4: "cost and dials settled"}


def solve_proportions(shell: Shell, shell_pts: Mapping[int, np.ndarray],
                      grow: Callable[[Mapping[str, Any]], tuple[dict[int, np.ndarray], float, set[int]]],
                      dials: Mapping[str, Any],
                      current: Mapping[str, float], specs: Mapping[str, Any], prior: Any, proportions: str,
                      seen: Callable[[int, float | None], None] | None = None, evals: int = SOLVE_EVALS) -> dict[str, Any]:
    """Step 1 of the module docstring. `grow(dials)` answers our keypoints (mm, by index), top (mm) and skin keypoints (`our_skin`)
    at a set of dials; `dials` are the job's, `current` the multipliers and stature they resolve to; `seen(evaluation, residualMm)` hears each evaluation.
    Answers {dials (the solved values, rounded), changes [{dial, from, to, n}], stature {from, to} (mm; None when the plan has
    no stature dial), evaluations, residualMm [first, solved], status}."""
    from scipy.optimize import least_squares
    from anatomy.plan.mold import dials as D, triangulate as T

    surface = on_surface(shell, shell_pts)
    names = [d for d in D.MULTIPLIERS if d in specs]
    with_stature = "stature" in specs and "stature" in current
    base = {**dials, **{d: float(current.get(d, 1.0)) for d in names}}
    if with_stature:
        base["stature"] = float(current["stature"])
    memo: dict[str, Any] = {}
    used = 0

    def look(values: Mapping[str, Any]) -> tuple[dict[str, tuple[str, float, float]], float, float | None]:
        nonlocal used
        key = json.dumps({k: round(v, 9) if isinstance(v, float) else v for k, v in values.items()}, sort_keys=True, default=str)
        if memo.get("key") == key:
            return memo["out"]
        if used >= evals:
            raise _Spent()
        used += 1
        ours, top, skin = grow(values)
        offset = placement(shell_pts, ours)
        if offset is None:
            raise ValueError("The plan places too few of the shoulder-to-ankle joints to compare with the shell.")
        td, to = compare(shell, shell_pts, ours, offset, surface, skin)
        memo.update(key=key, out=(measures(td, to), top + float(offset[1]), residual(td, to)))
        if seen is not None:
            seen(used, memo["out"][2])
        return memo["out"]

    first, _, first_mm = look(base)
    # a dial is solved when the plan has it and one of its measures is a body, not a bad detection
    ids = [m for m, (dial, s, o) in first.items() if dial in names and T.RATIO_RANGE[0] <= s / o <= T.RATIO_RANGE[1]]
    free, ranges = [], []
    for d in names:
        lo, hi = bounds(specs.get(d), d, prior, proportions)
        if lo < hi and any(first[m][0] == d for m in ids):
            free.append(d)
            ranges.append((lo, hi))
    ids = [m for m in ids if first[m][0] in free]
    if with_stature:
        lo_s, hi_s = bounds(specs.get("stature"), "stature", prior, proportions)
        with_stature = lo_s < hi_s
    if not free and not with_stature:
        return {"dials": {}, "changes": [], "stature": None, "evaluations": used, "residualMm": [first_mm, first_mm],
                "status": "nothing to solve"}
    n = len(free)
    # the stature in metres: the step tolerance is relative to the whole vector, which millimetres would swamp
    lo = np.array([r[0] for r in ranges] + ([lo_s / 1000.0] if with_stature else []))
    hi = np.array([r[1] for r in ranges] + ([hi_s / 1000.0] if with_stature else []))
    x0 = np.clip(np.array([base[d] for d in free] + ([base["stature"] / 1000.0] if with_stature else [])), lo, hi)
    best: dict[str, Any] = {"cost": math.inf, "x": x0, "mm": first_mm}

    def values_at(x: np.ndarray) -> dict[str, Any]:
        values = dict(base)
        values.update({d: float(x[i]) for i, d in enumerate(free)})
        if with_stature:
            values["stature"] = float(x[n]) * 1000.0
        return values

    def residuals(x: np.ndarray) -> np.ndarray:
        now, top, mm = look(values_at(x))
        r = [math.log(now[m][2] / now[m][1]) if m in now else 0.0 for m in ids]
        if with_stature:
            r.append(TOP_WEIGHT * (top - shell.top))
        r = np.concatenate([np.asarray(r, np.float64), RIDGE * (np.asarray(x[:n]) - x0[:n])])
        cost = float(np.sum(np.sqrt(1.0 + (r / LOSS_SCALE) ** 2) - 1.0))
        if cost < best["cost"]:
            best.update(cost=cost, x=np.array(x, np.float64), mm=mm)
        return r

    try:
        sol = least_squares(residuals, x0, bounds=(lo, hi), method="trf", loss="soft_l1", f_scale=LOSS_SCALE,
                            diff_step=DIFF_STEP, xtol=XTOL, ftol=1e-10, gtol=1e-10, max_nfev=evals)
        status = STATUS.get(int(sol.status), str(sol.message))
    except _Spent:
        status = STATUS[0]
    x = best["x"]
    out: dict[str, float] = {}
    changes = []
    for i, d in enumerate(free):
        out[d] = D.rounded("mult", float(x[i]))
        if abs(out[d] - base[d]) > 1e-9:
            changes.append({"dial": d, "from": base[d], "to": out[d], "n": sum(1 for m in ids if first[m][0] == d)})
    stature = None
    if with_stature:
        out["stature"] = round(float(x[n]) * 1000.0, 1)
        stature = {"from": base["stature"], "to": out["stature"]}
    return {"dials": out, "changes": changes, "stature": stature, "evaluations": used, "residualMm": [first_mm, best["mm"]],
            "status": status}


# ---------------------------------------------------------------------------------------------------------------- bones inside


def nudge(shell: Shell, V, d_hat: float = COVER_MM) -> dict[str, Any]:
    """A bone's vertices (mm, placed) kept `d_hat` inside the shell by a rigid nudge `t` (mm): steps along the barrier's push
    (Σ −b'(cover) · inward normal) until the thinnest cover reaches `d_hat`, the nudge reaches MAX_NUDGE_MM or the push cancels
    (`squeezed`). Answers {t, before, cover (after), squeezed, lateral (mean |n_x| of the short points), worstX}."""
    from anatomy.math.barrier import barrier_derivative

    V = np.asarray(V, np.float64).reshape(-1, 3)
    c = -shell.sdf(V)
    before = float(c.min())
    zero = np.zeros(3)
    if before >= d_hat:
        return {"t": zero, "before": before, "cover": before, "squeezed": False, "lateral": 0.0, "worstX": float(V[int(np.argmin(c)), 0])}
    near = V[c < d_hat + MAX_NUDGE_MM]
    t = zero.copy()
    best_cover, best_t = before, zero.copy()
    squeezed = False
    lateral = None
    for _ in range(NUDGE_ITERATIONS):
        P = near + t
        s = shell.sdf(P)
        cover = -s
        worst = float(cover.min())
        if worst > best_cover:
            best_cover, best_t = worst, t.copy()
        if worst >= d_hat:
            break
        short = cover < d_hat
        n = shell.normals(P[short], s[short])
        w = -barrier_derivative(torch.from_numpy(np.maximum(cover[short], 0.05)), d_hat).numpy()
        if lateral is None:
            lateral = float((w * np.abs(n[:, 0])).sum() / max(float(w.sum()), 1e-12))
        push = (w[:, None] * -n).sum(0)
        size = float(np.linalg.norm(push))
        if size <= 1e-12 or size / max(float(w.sum()), 1e-12) < SQUEEZED:
            squeezed = True
            break
        step = min(d_hat - worst, NUDGE_STEP_MM)
        moved = t + push / size * step
        length = float(np.linalg.norm(moved))
        if length > MAX_NUDGE_MM:
            moved = moved / length * MAX_NUDGE_MM
            if np.allclose(moved, t, atol=1e-6):
                break
        t = moved
    else:
        s = shell.sdf(near + t)
        if float((-s).min()) > best_cover:
            best_cover, best_t = float((-s).min()), t.copy()
    P = near + best_t
    cover = -shell.sdf(P)
    return {"t": best_t, "before": before, "cover": float(cover.min()), "squeezed": squeezed,
            "lateral": 0.0 if lateral is None else lateral, "worstX": float(P[int(np.argmin(cover)), 0])}


def base_of(bone: str) -> str:
    return re.sub(r"_[LR]$", "", bone)


def breadth_wants(rows: Mapping[str, Mapping[str, Any]], current: Mapping[str, Any], specs: Mapping[str, Any], prior: Any,
                  proportions: str, mid_x: float) -> dict[str, float]:
    """The breadth dials to shrink: a shoulder or hip bone still short of cover on its lateral side asks for its dial times
    1 − missing cover / its half-breadth there."""
    from anatomy.plan.mold import dials as D

    need: dict[str, float] = {}
    for bid, row in rows.items():
        if row["cover"] >= COVER_MM or row["lateral"] < LATERAL:
            continue
        for dial, bases in BREADTH.items():
            if base_of(bid) in bases:
                half = max(abs(float(row["worstX"]) - mid_x), 50.0)
                need[dial] = min(need.get(dial, 1.0), 1.0 - (COVER_MM - float(row["cover"])) / half)
    out = {}
    for dial, factor in need.items():
        if dial not in specs:
            continue
        cur = _num(current.get(dial), 1.0)
        value = D.rounded("mult", clamp(specs.get(dial), dial, cur * factor, prior, proportions))
        if value < cur:
            out[dial] = value
    return out


def mirrored(p, mid_x: float) -> np.ndarray:
    q = np.asarray(p, np.float64).copy()
    q[0] = 2.0 * mid_x - q[0]
    return q


def symmetry(joints: Mapping[str, Any], nudges: Mapping[str, Any], mid_x: float) -> tuple[float, str | None]:
    """The worst left-right mismatch (mm): each `<id>_L` joint against its `<id>_R` mirrored about x = mid_x, and each paired
    bone's nudge against its partner's mirrored; with the pair it is on."""
    worst, on = 0.0, None
    for jid, p in joints.items():
        if jid.endswith("_L") and f"{jid[:-2]}_R" in joints:
            d = float(np.linalg.norm(np.asarray(p, np.float64) - mirrored(joints[f"{jid[:-2]}_R"], mid_x)))
            if d > worst:
                worst, on = d, jid[:-2]
    for bid, t in nudges.items():
        if bid.endswith("_L"):
            other = np.asarray(nudges.get(f"{bid[:-2]}_R", np.zeros(3)), np.float64)
            d = float(np.linalg.norm(np.asarray(t, np.float64) - other * np.array([-1.0, 1.0, 1.0])))
            if d > worst:
                worst, on = d, bid[:-2]
    return worst, on


# ---------------------------------------------------------------------------------------------------------------- landmarks


def _np(t: Any) -> np.ndarray:
    return t.detach().to(torch.float64).cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, np.float64)


def anatomical_points(skel: Any, sex: str, shell: Shell, shell_pts: Mapping[int, np.ndarray], ours: Mapping[int, np.ndarray],
                      offset) -> tuple[dict[str, np.ndarray], list[str]]:
    """The anatomical ids of 3d-plan.md §5b (mm, on the shell; the pubic symphysis on the bone) and the ids not placed."""
    from anatomy.plan.body import named_point, segment_axis, segment_frame

    off = np.asarray(offset, np.float64)
    out: dict[str, np.ndarray] = {}
    missing: list[str] = []

    def named(name: str, side: str | None = None) -> np.ndarray:
        with torch.no_grad():
            return _np(named_point(skel, name, side)) + off

    def put(name: str, make) -> None:
        try:
            p = make()
        except Exception:  # a plan still growing region by region may lack a point
            p = None
        if p is None:
            missing.append(name)
        else:
            out[name] = np.asarray(p, np.float64)

    for name, k in FACE_POINTS.items():
        if k in shell_pts:
            out[name] = np.asarray(shell_pts[k], np.float64)
        elif k in ours:
            out[name] = shell.closest(ours[k] + off)[0]
        else:
            missing.append(name)

    def navel():
        rec = skel.plan.kind("skin").get("navel") or {}
        at = rec.get("at") or {"segment": ["lumbosacral", "t12_l1"], "t": 0.12, "around": 0}
        with torch.no_grad():
            p, a, b = segment_axis(skel, at["segment"], at.get("t", 0.5))
            _, ant, lat = segment_frame(a, b)
        angle = math.radians(float(at.get("around", 0.0)))
        return ray_exit(shell, _np(p) + off, math.cos(angle) * _np(ant) + math.sin(angle) * _np(lat))

    put("navel", navel)

    def nipple(side: str):
        def make():
            gh_l, gh_r = named("glenohumeral", "L"), named("glenohumeral", "R")
            with torch.no_grad():
                p = _np(segment_axis(skel, ["t12_l1", "c7_t1"], NIPPLE_LEVEL)[0]) + off
            p[0] = 0.5 * (gh_l[0] + gh_r[0]) + (1.0 if side == "L" else -1.0) * NIPPLE_SPREAD * float(np.linalg.norm(gh_l - gh_r))
            hit = ray_exit(shell, p, [0.0, 0.0, 1.0])
            if hit is None:
                return None
            window = (np.abs(shell.V[:, 0] - hit[0]) < APEX_MM) & (np.abs(shell.V[:, 1] - hit[1]) < APEX_MM) & (shell.V[:, 2] >= hit[2])
            return shell.V[np.nonzero(window)[0][np.argmax(shell.V[window, 2])]] if window.any() else hit
        return make

    put("nipple_L", nipple("L"))
    put("nipple_R", nipple("R"))
    put("pubic_symphysis", lambda: named("pelvis.symphysis"))
    down = [0.0, -1.0, 0.0]

    def along(t: float):
        return named("pelvis.symphysis") + t * (named("coccyx.tip") - named("pelvis.symphysis"))

    # ESTIMATE: the perineum's openings cast straight down from the line symphysis → coccyx tip at these shares of it
    put("anus", lambda: ray_exit(shell, along(0.7), down))
    if sex == "F":
        put("clitoris", lambda: ray_exit(shell, named("pelvis.symphysis"), [0.0, -0.55, 0.84]))
        put("urethra", lambda: ray_exit(shell, along(0.2), down))
        put("introitus", lambda: ray_exit(shell, along(0.35), down))
    else:
        put("penis_base", lambda: ray_exit(shell, named("pelvis.symphysis"), [0.0, -0.35, 0.94]))

        def glans():
            base = out.get("penis_base")
            if base is None:
                return None
            V = shell.V
            box = ((np.abs(V[:, 0] - off[0]) < GLANS_BOX[0]) & (V[:, 1] < base[1]) & (V[:, 1] > base[1] - GLANS_BOX[1])
                   & (V[:, 2] > base[2] - 10.0))
            if not box.any():
                return None
            idx = np.nonzero(box)[0]
            return V[idx[np.argmax(np.linalg.norm(V[idx] - base, axis=1))]]

        put("glans_tip", glans)
        put("scrotum", lambda: ray_exit(shell, along(0.2), down))
    return out, missing


def landmarks_file(given: Mapping[str, np.ndarray], joints: Mapping[str, np.ndarray], anatomical: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """landmarks.json: the shell's points, `joint:<id>` and the anatomical ids, metres."""
    points: dict[str, list[float]] = {}
    for name, p in given.items():
        points[name] = [round(float(x) / SHELL_GLB_SCALE, 6) for x in p]
    for jid, p in joints.items():
        points[f"joint:{jid}"] = [round(float(x) / SHELL_GLB_SCALE, 6) for x in p]
    for name, p in anatomical.items():
        points[name] = [round(float(x) / SHELL_GLB_SCALE, 6) for x in p]
    return {"schema": SCHEMA, "points": points}


def placed_skeleton(doc: dict[str, Any], offset, nudges: Mapping[str, Any]) -> dict[str, Any]:
    """skeleton.json with every frame, centre and landmark moved by the placement, each nudged bone (and its landmarks) by its
    nudge too."""
    off = np.asarray(offset, np.float64)

    def moved(row: list[float], by: np.ndarray) -> list[float]:
        return [float(row[i]) + float(by[i]) for i in range(3)]

    for bid, bone in doc.get("bones", {}).items():
        by = off + np.asarray(nudges.get(bid, np.zeros(3)), np.float64)
        frame = bone.get("frame")
        if frame:
            for r in range(3):
                frame[r][3] = float(frame[r][3]) + float(by[r])
        if bid in nudges and float(np.linalg.norm(nudges[bid])) > 0:
            bone["nudgeMm"] = [round(float(x), 3) for x in nudges[bid]]
    for joint in doc.get("joints", {}).values():
        if joint.get("center") is not None:
            joint["center"] = moved(joint["center"], off)
        if joint.get("frame") is not None:
            for r in range(3):
                joint["frame"][r][3] = float(joint["frame"][r][3]) + float(off[r])
    for ref, p in list(doc.get("landmarks", {}).items()):
        bid = ref.rsplit(".", 1)[0]
        doc["landmarks"][ref] = moved(p, off + np.asarray(nudges.get(bid, np.zeros(3)), np.float64))
    doc["shellOffsetMm"] = [round(float(x), 3) for x in off]
    return doc


# ---------------------------------------------------------------------------------------------------------------- the fit


def _grow(job: Job, p: Mapping[str, Any], dials: Mapping[str, Any], feed: Feed):
    """plan_build's skeleton stage up to the bones (resolve, skeleton, stature), cached by its build cache."""
    from anatomy.ops import plan_build as PB

    voxel = min(1.5, float(PB.QUALITY[p["quality"]]["canon_voxel"]))
    b = PB.Build(job, p["plan"], dict(dials), p["seed"], POSE, ["bones"], voxel, PB.PREVIEW, stage="skeleton", quality=p["quality"])
    b.feed = feed
    for step in (PB.step_resolve, PB.step_skeleton, PB.step_bones):
        step(b)
    return b


def _grower(b: Any, seed: int) -> Callable[[Mapping[str, Any]], tuple[dict[int, np.ndarray], float, set[int]]]:
    """The proportion solve's grow: plan_build's skeleton step alone at a set of dials, without its build cache (the solve grows
    many it never keeps); answers the skeleton's keypoints, its top (the landmark plan.json `root.top` names, plus scalp) and its
    skin keypoints."""
    from anatomy.ops import plan_build as PB
    from anatomy.plan import body
    from anatomy.plan.resolve import resolve

    root = b.plan.species.get("root", {})

    def grow(dials: Mapping[str, Any]) -> tuple[dict[int, np.ndarray], float, set[int]]:
        res = resolve(b.plan, dict(dials), seed)
        skel = body.grow(b.plan, res, b.pose_angles, "skeleton", parts=PB._parts(b)).skel
        top = root.get("top")
        y = float(skel.landmark(top, posed=False)[1]) + float(res.value(root.get("scalp", 0.0))) if top else float(res.f("stature"))
        return our_keypoints(skel), y, our_skin(skel)

    return grow


def _place_bones(b: Any, offset, shell: Shell, feed: Feed, replaces: str | None) -> tuple[dict[str, tuple[Any, Any]], dict[str, dict[str, Any]]]:
    """Every bone extracted, placed, nudged inside and shown; (meshes mm, cover rows) by bone."""
    from anatomy.ops import plan_build as PB

    meshes: dict[str, tuple[Any, Any]] = {}
    rows: dict[str, dict[str, Any]] = {}
    ids = list(b.bones)
    first = True
    for i, bid in enumerate(ids):
        feed.step("inside", "Bones inside the shell", i, len(ids))
        t0 = time.monotonic()
        V, F_ = PB._extracted(b, "skeleton", bid, b.bones[bid].world, b.voxel)
        b.job.check()
        if len(F_) == 0:
            b.warnings.append(f"Bone {bid!r} gave no surface at {b.voxel:g} mm; it is left out.")
            continue
        V = np.asarray(V, np.float64) + offset
        row = nudge(shell, V)
        V = V + row["t"]
        meshes[bid] = (V, F_)
        rows[bid] = row
        feed.part("bone", bid, V, F_, max_faces=PB.LIVE_FACES["bone"], replaces=replaces if first else None,
                  seconds=time.monotonic() - t0)
        first = False
    if not meshes:
        raise ValueError("No bone produced a surface; nothing can be written.")
    return meshes, rows


def _ligaments(b: Any, offset, feed: Feed) -> None:
    from anatomy.ops import plan_build as PB

    if not b.plan.kind("ligaments"):
        return
    from anatomy.plan.ligament_mesh import ligament_nodes

    nodes = ligament_nodes(b.plan, b.res, b.skel, b.bones)
    b.ligaments = len(nodes)
    voxel = PB.QUALITY[b.quality]["muscle_voxel"]
    for i, (lid, node) in enumerate(nodes.items()):
        feed.step("ligaments", "Ligaments", i, len(nodes))
        t0 = time.monotonic()
        V, F_ = PB._extracted(b, "skeleton", lid, node, voxel)
        if len(F_):
            V = np.asarray(V, np.float64) + offset
            b.layer_meshes.setdefault("ligament", []).append((lid, V, F_))
            feed.part("ligament", lid, V, F_, max_faces=PB.LIVE_FACES["ligament"], seconds=time.monotonic() - t0)
        b.job.check()


def _load_prior(b: Any, warnings: list[str]) -> Any:
    try:
        from anatomy.plan.prior import load_prior

        return load_prior(b.plan, b.res.sex)
    except Exception as error:
        warnings.append(f"No ANSUR II prior ({error}); multipliers are bounded by the fallback sd.")
        return None


def fit_shell(job: Job, p: Mapping[str, Any], feed: Feed) -> dict[str, Any]:
    """The skeleton part of `anatomy_fit` (see the module docstring); contracts/api.ts `AnatomyFitResult`."""
    from anatomy.ops import plan_build as PB
    from anatomy.plan.mold import dials as D
    from anatomy.plan.resolve import dial_specs

    start = time.monotonic()
    proportions = p["proportions"]
    feed.step("shell", "Shell", 0, 1)
    shell = load_shell(job.input(p["shell"]))
    feed.part("shell", "shell", shell.V, shell.F, max_faces=SHELL_FACES)
    given = load_landmarks(job.input(p["landmarks"]))
    shell_pts = shell_indexed(given)
    if sum(1 for k in OFFSET_KEYPOINTS if k in shell_pts) < MIN_OFFSET_POINTS:
        raise ValueError(f"The landmarks need at least {MIN_OFFSET_POINTS} of the shoulders, elbows, wrists, hips, knees and ankles "
                         "(COCO-WholeBody names) to place the skeleton.")
    feed.log(f"shell: {len(shell.F):,} faces, {len(shell_pts)} keypoints, top at {shell.top:.0f} mm")

    dials = dict(p["dials"])
    warnings: list[str] = []
    feed.step("proportions", "Proportions", 0, SOLVE_EVALS)
    b = _grow(job, p, dials, feed)
    specs = dial_specs(b.plan)
    prior = _load_prior(b, warnings) if proportions == "population" else None
    current = {d: _num(b.res.dials.get(d), 1.0) for d in D.MULTIPLIERS}
    current["stature"] = _num(b.res.dials.get("stature"), b.res.f("stature"))
    lowest = [math.inf]

    def seen(n: int, mm: float | None) -> None:
        job.check()
        feed.step("proportions", f"Proportions: skeleton {n}", n, SOLVE_EVALS)
        if mm is not None and mm < lowest[0]:
            lowest[0] = mm
            feed.measured([{"id": "residualMm", "on": None, "value": mm}])

    solved = solve_proportions(shell, shell_pts, _grower(b, p["seed"]), dials, current, specs, prior, proportions, seen)
    for w in solved["changes"]:
        dials[w["dial"]] = w["to"]
        feed.log(f"{w['dial']}: {w['from']:.3f} -> {w['to']:.3f} ({w['n']} measure{'s' if w['n'] > 1 else ''})")
    st = solved["stature"]
    moved = bool(solved["changes"])
    if st is not None and abs(st["to"] - st["from"]) > 1e-6:
        dials["stature"] = st["to"]
        moved = True
        feed.log(f"stature: {st['from']:.1f} -> {st['to']:.1f} mm (shell top {shell.top:.1f} mm)")
    a, z = solved["residualMm"]
    feed.log(f"proportions: {solved['evaluations']} skeletons, {solved['status']}"
             + (f", mean distance {a:.1f} -> {z:.1f} mm" if a is not None and z is not None else ""))
    feed.step("proportions", "Fitted skeleton", SOLVE_EVALS, SOLVE_EVALS)
    if moved:
        b = _grow(job, p, dials, feed)
    ours = our_keypoints(b.skel)
    offset = placement(shell_pts, ours)
    if offset is None:
        raise ValueError("The plan places too few of the shoulder-to-ankle joints to compare with the shell.")
    td, to = compare(shell, shell_pts, ours, offset, skin=our_skin(b.skel))
    err = residual(td, to)
    if err is not None:
        feed.measured([{"id": "residualMm", "on": None, "value": err}])
    feed.log(f"fitted skeleton: {len(td)} points compared, mean distance {err:.1f} mm" if err is not None
             else "fitted skeleton: no points compared")

    shrinks: list[dict[str, Any]] = []
    replaces = None
    for n in range(SHRINK_PASSES + 1):
        meshes, rows = _place_bones(b, offset, shell, feed, replaces)
        shrink = breadth_wants(rows, b.res.dials, specs, prior, proportions, float(offset[0])) if n < SHRINK_PASSES else {}
        if not shrink:
            break
        for dial, value in shrink.items():
            feed.log(f"{dial}: {_num(b.res.dials.get(dial), 1.0):.3f} -> {value:.3f} (a bone short of lateral cover)")
            dials[dial] = value
        shrinks.append({"pass": n + 1, "dials": dict(shrink)})
        replaces = "|".join(meshes)
        b = _grow(job, p, dials, feed)
        ours = our_keypoints(b.skel)
        offset = placement(shell_pts, ours)
        td, to = compare(shell, shell_pts, ours, offset, skin=our_skin(b.skel))
    err = residual(td, to)
    _ligaments(b, offset, feed)

    thinnest = min(float(row["cover"]) for row in rows.values())
    nudges = {bid: row["t"] for bid, row in rows.items() if float(np.linalg.norm(row["t"])) > 0}
    joints = {jid: _np(M[:3, 3]) + offset for jid, M in b.skel.joints.items()}
    sym, sym_on = symmetry(joints, nudges, float(offset[0]))
    short = sorted((bid for bid, row in rows.items() if row["cover"] < COVER_MM), key=lambda x: rows[x]["cover"])
    feed.measured([{"id": "boneCoverMm", "on": None, "value": thinnest}, {"id": "jointSymmetryMm", "on": None, "value": sym}]
                  + [{"id": "boneCoverMm", "on": bid, "value": float(rows[bid]["cover"])} for bid in short])
    feed.log(f"cover: thinnest {thinnest:.1f} mm, {len(nudges)} bones nudged, {len(short)} short of {COVER_MM:g} mm; "
             f"left-right {sym:.1f} mm{' at ' + sym_on if sym_on else ''}")

    feed.step("write", "Write", 0, 1)
    b.meshes = meshes
    PB.step_write(b)
    job.output(SKELETON).write_text(json.dumps(placed_skeleton(PB.skeleton_json(b), offset, nudges), indent=1))
    anatomical, missing = anatomical_points(b.skel, b.res.sex, shell, shell_pts, our_keypoints(b.skel), offset)
    if missing:
        feed.log(f"landmarks not placed: {', '.join(missing)}")
    job.output(LANDMARKS).write_text(json.dumps(landmarks_file(given, joints, anatomical)))
    seconds = round(time.monotonic() - start, 3)
    stature = float(b.stature) if b.stature is not None else b.res.f("stature")
    report = {"part": "skeleton", "plan": b.plan.name, "proportions": proportions, "quality": b.quality, "voxelMm": b.voxel,
              "proportions": {**solved, "measures": {m: {"dial": dial, "shellMm": round(sv, 2), "oursMm": round(ov, 2)}
                                                       for m, (dial, sv, ov) in measures(td, to).items()}},
              "shrinks": shrinks, "offsetMm": [float(x) for x in offset], "residualMm": err,
              "cover": {bid: {"beforeMm": round(float(row["before"]), 3), "afterMm": round(float(row["cover"]), 3),
                              "nudgeMm": [round(float(x), 3) for x in row["t"]], "squeezed": bool(row["squeezed"])}
                        for bid, row in rows.items()},
              "jointSymmetry": {"mm": sym, "on": sym_on}, "landmarksMissing": missing, "warnings": warnings + b.warnings,
              "seconds": seconds}
    job.output(REPORT).write_text(json.dumps(report, indent=1))
    feed.step("done", "Done", 1, 1)
    out_dials = {k: (_num(v, 0.0) if isinstance(v, torch.Tensor) else v) for k, v in dials.items()}
    return {"part": "skeleton", "dials": out_dials, "statureMm": stature, "bones": len(meshes), "coverMm": thinnest,
            "jointSymmetryMm": sym, "residualMm": err if err is not None else 0.0, "seconds": seconds}
