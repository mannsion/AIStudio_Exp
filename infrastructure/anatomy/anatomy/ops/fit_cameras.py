"""Fits a camera to each drawn view's silhouette (S2 mesh): the 6-DoF camera plus lens that maximises the IoU of the mesh's
ray-cast silhouette with the view's mask, from a prior shot. The same parametrisation as the app's `fitCamera`
(domain/measure/silhouette.ts): yaw, pitch and roll about the prior's target, log distance, a target offset across the view and
log lens; Nelder-Mead, coarse at a quarter of the resolution then at full. Embree casts each silhouette in milliseconds, so the
seven fits of a sheet take seconds here instead of holding the app. Every camera tried is shown as it goes (`job.watch`: the
view, the level, the camera and the overlap it gave, the best so far), so the app can draw the mesh moving over the drawing.

Params: `{ mesh: str, shots: [{ view: str, prior: CharacterShot, mask: str /* u8 file, prior.width × prior.height */ }],
iterations?: int, scale?: float }`. Result: `{ fits: [{ view, shot, iou, start }] }`.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from anatomy.camera import camera_of, pixel_rays
from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.ops.raycast import make_scene

OP = "fit_cameras"


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: `v` turned about the unit `axis` by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1 - c)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def silhouette(scene: Any, shot: dict[str, Any]) -> np.ndarray:
    """The mesh's silhouette (bool, height × width) through the shot's camera."""
    import open3d as o3d

    camera = camera_of(shot)
    origins, directions = pixel_rays(camera)
    rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return np.isfinite(t).reshape(camera["height"], camera["width"])


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


def resample(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """A bool mask at another size, each cell the mask's value at its centre."""
    h, w = mask.shape
    ys = np.minimum(h - 1, ((np.arange(height) + 0.5) * h / height).astype(np.int64))
    xs = np.minimum(w - 1, ((np.arange(width) + 0.5) * w / width).astype(np.int64))
    return mask[np.ix_(ys, xs)]


SHOT_KEYS = ("width", "height", "eye", "target", "up", "lensMm", "sensorMm")
# The longest side the optimizer casts at: the fine levels at 768 px (a pixel is 0.13% of the view, finer than the fit can tell
# apart), the coarse ones at 256; a 2016 px front cast whole took minutes per facing. The IoU answered is measured at full size.
FINE_MAX = 768
COARSE_MAX = 256


def capped(width: float, height: float, longest: int) -> tuple[int, int]:
    """A size of the same shape whose longest side is at most `longest` (at least 8 px a side)."""
    k = min(1.0, longest / max(width, height))
    return max(8, round(width * k)), max(8, round(height * k))

Report = Callable[[dict[str, Any]], None]


def fit(scene: Any, mask: np.ndarray, prior: dict[str, Any], iterations: int = 200, scale: float = 0.25, report: Report | None = None) -> dict[str, Any]:
    """`report` hears every camera tried: `{level, evals, iou, best, start, shot}` (the shot at the size it was cast)."""
    from scipy.optimize import minimize

    eye, target, up0 = (np.asarray(prior[k], np.float64) for k in ("eye", "target", "up"))
    offset = eye - target
    distance = float(np.linalg.norm(offset))
    if not distance > 0:
        raise ValueError("The prior shot has its eye on its target.")
    back = offset / distance
    right = _unit(np.cross(-back, up0))
    if not np.linalg.norm(right) > 0:
        raise ValueError("The prior shot looks along its up direction.")
    up = np.cross(back, right)
    span = distance * prior["sensorMm"] / prior["lensMm"]

    def shot_at(x: np.ndarray, width: int, height: int) -> dict[str, Any]:
        yaw, pitch, roll, log_distance, dx, dy, log_lens = x
        b = _rotate(_rotate(back, right, pitch), up, yaw)
        u = _rotate(_rotate(up, right, pitch), up, yaw)
        t = target + right * dx + up * dy
        return {
            **prior, "width": int(width), "height": int(height),
            "target": t.tolist(), "eye": (t + b * distance * np.exp(log_distance)).tolist(),
            "up": _rotate(u, b, roll).tolist(), "lensMm": float(prior["lensMm"] * np.exp(log_lens)),
        }

    full = mask.astype(bool)
    cw, ch = capped(max(8, prior["width"] * scale), max(8, prior["height"] * scale), COARSE_MAX)
    small = resample(full, cw, ch)
    fw, fh = capped(prior["width"], prior["height"], FINE_MAX)
    fine = full if (fw, fh) == (prior["width"], prior["height"]) else resample(full, fw, fh)
    steps = np.array([0.05, 0.05, 0.05, 0.05, 0.03 * span, 0.03 * span, 0.05])
    start = iou(silhouette(scene, shot_at(np.zeros(7), prior["width"], prior["height"])), full)
    seen = {"evals": 0, "best": start}

    def tried(level: int, shot: dict[str, Any], value: float) -> None:
        seen["evals"] += 1
        seen["best"] = max(seen["best"], value)
        if report:
            report({"level": level, "evals": seen["evals"], "iou": value, "best": seen["best"], "start": start,
                    "shot": {key: shot[key] for key in SHOT_KEYS}})

    x = np.zeros(7)
    levels = (((small, cw, ch), 1.0), ((small, cw, ch), 0.5), ((fine, fw, fh), 0.25), ((fine, fw, fh), 0.125))
    for level, ((target_mask, width, height), k) in enumerate(levels):
        def cost(p: np.ndarray, m: np.ndarray = target_mask, w: int = width, h: int = height, level: int = level) -> float:
            shot = shot_at(p, w, h)
            value = iou(silhouette(scene, shot), m)
            tried(level, shot, value)
            return 1.0 - value

        simplex = np.vstack([x] + [x + np.eye(7)[i] * steps[i] * k for i in range(7)])
        x = minimize(cost, x, method="Nelder-Mead", options={"initial_simplex": simplex, "maxiter": iterations, "xatol": 1e-4, "fatol": 1e-4}).x
    fitted = iou(silhouette(scene, shot_at(x, prior["width"], prior["height"])), full)
    if start > fitted:
        return {"shot": dict(prior), "iou": start, "start": start}
    return {"shot": shot_at(x, prior["width"], prior["height"]), "iou": fitted, "start": start}


def run(job: Job) -> dict:
    params = job.params or {}
    shots = params.get("shots") or []
    if not shots:
        raise ValueError("fit_cameras needs at least one shot.")
    vertices, faces = load_mesh(job.input(params.get("mesh") or job.inputs[0]))
    scene = make_scene(vertices, faces)
    iterations = int(params.get("iterations", 200))
    scale = float(params.get("scale", 0.25))
    fits = []
    for index, item in enumerate(shots):
        view = item["view"]
        job.progress(f"fitting {view}", index, len(shots))
        prior = item["prior"]
        mask = np.fromfile(job.input(item["mask"]), np.uint8)
        if mask.size != prior["width"] * prior["height"]:
            raise ValueError(f"The {view} mask is not {prior['width']}×{prior['height']}.")

        def report(state: dict[str, Any], view: str = view, index: int = index) -> None:
            job.watch({"op": OP, "view": view, "index": index, "count": len(shots), "done": False, **state})

        result = fit(scene, mask.reshape(prior["height"], prior["width"]) > 0, prior, iterations, scale, report)
        job.watch({"op": OP, "view": view, "index": index, "count": len(shots), "done": True, "level": 3, "iou": result["iou"], "best": result["iou"],
                   "start": result["start"], "shot": {key: result["shot"][key] for key in SHOT_KEYS}}, force=True)
        fits.append({"view": view, **result})
    job.progress("done", len(shots), len(shots))
    return {"fits": fits}
