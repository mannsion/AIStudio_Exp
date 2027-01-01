"""The collision stop (3d-implementation.md §S9, `limit = min(collision stop, anatomical band)`): the distal segment, taken
rigidly as the vertices the quick binding of `anatomy.binding` gives to the distal bone (weight ≥ 0.5), is turned about the
joint step by step until it interpenetrates the proximal side by more than a tolerance; the last free step is the stop.

The proximal side is the rest surface's solid (Open3D signed distance, so the surface must be closed) behind the joint plane
(the plane through the joint whose normal bisects the two bones). A turned vertex's depth is the smaller of its depth inside the
rest solid and its distance behind the joint plane, so the overlap a joint always has round its centre does not count. The
tolerance is `DEPTH_TOLERANCE` of the distal bone's length.

Inputs: `surface.glb`, `segments.u8` (anatomy.binding). Params: `joint`, `proximal`, `distal` (Vec3), `kind` ('hinge' |
'swing-twist'), `axis` (Vec3; a hinge's axis, required for a hinge; for a swing-twist the direction of azimuth 0, projected
off the bone), `stepDeg` (default 2), `maxDeg` (default 180).
- hinge: right-handed turns about `axis` and about its opposite; `hinge` = [−stop about −axis, stop about axis].
- swing-twist: per azimuth (every 360/SWING_AZIMUTHS degrees round the bone, 0 along `axis` when given) a turn about that
  azimuth's axis, perpendicular to the bone; `swing` = [min, max] of those stops (half-angles). Then twist about the bone both
  ways; `twist` = [−stop the negative way, stop the positive way].
A direction that never interpenetrates stops at maxDeg. Result: { hinge? | swing? and twist?, samples: [{ kind, direction,
stopDeg }] } with direction +1/−1 for hinge and twist samples and the azimuth in degrees for swing samples.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from anatomy import binding
from anatomy.job import Job
from anatomy.ops.raycast import make_scene

OP = "collision_stop"

STEP_DEG = 2.0
MAX_DEG = 180.0
DEPTH_TOLERANCE = 0.01
SWING_AZIMUTHS = 12


def penetration(vertices: np.ndarray, faces: np.ndarray, moving: np.ndarray, joint: np.ndarray, normal: np.ndarray,
                tolerance: float) -> Callable[[np.ndarray], bool]:
    """A test for one rotation matrix: does the turned distal segment reach deeper than `tolerance` into the proximal side."""
    import open3d as o3d

    scene = make_scene(vertices, faces)
    rest = vertices[moving] - joint

    def deeper(r: np.ndarray) -> bool:
        p = rest @ r.T + joint
        behind = -((p - joint) @ normal)
        mask = behind > tolerance
        if not mask.any():
            return False
        sd = scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(p[mask], np.float32))).numpy().astype(np.float64)
        depth = np.minimum(-sd, behind[mask])
        return bool((depth > tolerance).any())

    return deeper


def stop(deeper: Callable[[np.ndarray], bool], axis: np.ndarray, step: float, maximum: float) -> float:
    """The last angle (degrees) about `axis` before the segment interpenetrates; `maximum` when it never does."""
    last = 0.0
    for angle in np.arange(step, maximum + 1e-9, step):
        if deeper(binding.rotation(axis, float(angle))):
            return last
        last = float(angle)
    return last


def run(job: Job) -> dict:
    params = job.params or {}
    joint, proximal, distal = binding.points(params)
    kind = params.get("kind")
    if kind not in ("hinge", "swing-twist"):
        raise ValueError(f"kind must be 'hinge' or 'swing-twist', not {kind!r}.")
    step = float(params.get("stepDeg", STEP_DEG))
    maximum = float(params.get("maxDeg", MAX_DEG))
    if not (np.isfinite(step) and step > 0) or not (np.isfinite(maximum) and step <= maximum <= 360):
        raise ValueError("stepDeg must be positive and maxDeg between stepDeg and 360.")
    raw_axis: Any = params.get("axis")
    if kind == "hinge" and raw_axis is None:
        raise ValueError("A hinge needs its axis.")
    axis = binding.unit(raw_axis) if raw_axis is not None else None

    vertices, faces, labels = binding.load(job)
    w = binding.weights(vertices, faces, labels, joint, proximal, distal)
    moving = w >= 0.5
    if not moving.any():
        raise ValueError("No vertex belongs to the distal bone.")
    length = float(np.linalg.norm(distal - joint))
    deeper = penetration(vertices, faces, moving, joint, binding.joint_normal(joint, proximal, distal), DEPTH_TOLERANCE * length)

    samples: list[dict[str, Any]] = []
    if kind == "hinge":
        job.progress("hinge", 0, 2)
        positive = stop(deeper, axis, step, maximum)
        job.progress("hinge", 1, 2)
        negative = stop(deeper, -axis, step, maximum)
        job.progress("done", 2, 2)
        samples += [{"kind": "hinge", "direction": 1, "stopDeg": positive}, {"kind": "hinge", "direction": -1, "stopDeg": negative}]
        return {"hinge": [-negative, positive], "samples": samples}

    bone = binding.unit(distal - joint)
    swing_axes = binding.circle_axes(bone, SWING_AZIMUTHS, axis)
    total = SWING_AZIMUTHS + 2
    swings = []
    for index, swing_axis in enumerate(swing_axes):
        job.progress("swing", index, total)
        s = stop(deeper, swing_axis, step, maximum)
        swings.append(s)
        samples.append({"kind": "swing", "direction": index * 360.0 / SWING_AZIMUTHS, "stopDeg": s})
    job.progress("twist", SWING_AZIMUTHS, total)
    positive = stop(deeper, bone, step, maximum)
    job.progress("twist", SWING_AZIMUTHS + 1, total)
    negative = stop(deeper, -bone, step, maximum)
    job.progress("done", total, total)
    samples += [{"kind": "twist", "direction": 1, "stopDeg": positive}, {"kind": "twist", "direction": -1, "stopDeg": negative}]
    return {"swing": [min(swings), max(swings)], "twist": [-negative, positive], "samples": samples}
