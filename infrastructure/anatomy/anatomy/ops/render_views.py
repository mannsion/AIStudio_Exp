"""`render_views` (GPU): a mesh (GLB, character frame, metres) seen from exact engine cameras, the guides every view is drawn
against (`RenderViewsParams` / `RenderViewsResult`). The drawing is anatomy/gpu/render.py (nvdiffrast on CUDA, else the Open3D
ray caster); each pass lands as `<camera>.<pass>.png` and is announced at once as a `guide` picture seen from its camera.

Named surface points say what each camera can see of them (the orientation gates: a face, the breasts, the genitals and the
buttocks are each one point): `points` gives them in the world (each snapped to the nearest surface point), `lift` as a pixel
of a camera (one of the listed cameras by its id, or a camera of its own) taken onto the surface along its ray, at the nearest surface (`near`) or the farthest (`far`: the back of
the body behind that pixel). Each point keeps the surface's outward normal there (the mesh is wound outward); each shot answers
for every point its pixel, how squarely it faces the camera (the cosine between its normal and the way to the camera) and
whether the camera sees it (nothing of the mesh lies between them and it faces the camera).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from anatomy.gpu.camera import focal_px, project, to_world
from anatomy.gpu.render import PASSES, Renderer, Source, draw_pass, painted as painted_pass
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.mesh import load_mesh
from anatomy.ops.raycast import make_scene, png_bytes

OP = "render_views"

MAX_PIXELS = 4096 * 4096


def _check(params: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
    mesh = params.get("mesh")
    if not isinstance(mesh, str):
        raise ValueError("The render_views params need mesh, the uploaded GLB's name.")
    passes = params.get("passes")
    if not isinstance(passes, list) or not passes:
        raise ValueError("The render_views params need at least one pass.")
    for kind in passes:
        if kind not in PASSES:
            raise ValueError(f"There is no render pass {kind!r}; passes are {', '.join(PASSES)}.")
    if len(set(passes)) != len(passes):
        raise ValueError("Each render pass may be asked for once.")
    cameras = params.get("cameras")
    if not isinstance(cameras, list) or not cameras:
        raise ValueError("The render_views params need at least one camera.")
    seen: set[str] = set()
    for camera in cameras:
        cid = camera.get("id") if isinstance(camera, dict) else None
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError(f"Camera ids must be distinct names; {cid!r} is not.")
        seen.add(cid)
        w, h = camera.get("width"), camera.get("height")
        if not isinstance(w, int) or not isinstance(h, int) or w < 1 or h < 1 or w * h > MAX_PIXELS:
            raise ValueError(f"Camera {cid!r} has an image size outside 1 to {MAX_PIXELS} pixels.")
        matrix = camera.get("toWorld")
        if not isinstance(matrix, list) or len(matrix) != 16 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in matrix):
            raise ValueError(f"Camera {cid!r} needs toWorld as 16 finite numbers.")
        fov = camera.get("fovX")
        if not isinstance(fov, (int, float)) or not 0.0 < fov < math.pi:
            raise ValueError(f"Camera {cid!r} needs fovX in (0, pi) radians.")
    if "color" in passes and not isinstance(params.get("paint"), dict):
        raise ValueError("The color pass needs paint: the pictures the body was seen in, each with its camera.")
    return mesh, cameras, list(passes)


PAINT_MAX = 128


def _check_paint(params: dict[str, Any], inputs: list[str]) -> tuple[list[tuple[str, dict[str, Any]]], int]:
    """The pictures the color pass paints from (each an uploaded PNG with the camera it was seen from) and how many a pixel may use."""
    paint = params.get("paint")
    if not isinstance(paint, dict):
        return [], 0
    images = paint.get("images")
    if not isinstance(images, list) or not images or len(images) > PAINT_MAX:
        raise ValueError(f"paint.images lists 1 to {PAINT_MAX} pictures, each {{name, camera}}.")
    out: list[tuple[str, dict[str, Any]]] = []
    for item in images:
        name = item.get("name") if isinstance(item, dict) else None
        camera = item.get("camera") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in inputs:
            raise ValueError(f"The paint picture {name!r} was not uploaded with the job.")
        if not isinstance(camera, dict) or not isinstance(camera.get("width"), int) or not isinstance(camera.get("height"), int) \
                or not _finite(camera.get("toWorld"), 16) or not isinstance(camera.get("fovX"), (int, float)) or not 0.0 < camera["fovX"] < math.pi:
            raise ValueError(f"The paint picture {name!r} needs a camera with width, height, toWorld (16 numbers) and fovX.")
        out.append((name, camera))
    top = paint.get("top", 4)
    if not isinstance(top, int) or isinstance(top, bool) or not 1 <= top <= 16:
        raise ValueError("paint.top must be a whole number from 1 to 16.")
    return out, top


def _finite(values: Any, count: int) -> bool:
    return isinstance(values, (list, tuple)) and len(values) == count and all(isinstance(x, (int, float)) and math.isfinite(x) for x in values)


def _check_points(params: dict[str, Any], cameras: list[dict[str, Any]]) -> tuple[dict[str, list[float]], dict[str, dict[str, Any]]]:
    points = params.get("points") or {}
    lift = params.get("lift") or {}
    if not isinstance(points, dict) or not isinstance(lift, dict):
        raise ValueError("points and lift are objects of named entries.")
    ids = {camera["id"] for camera in cameras}
    for name, at in points.items():
        if not _finite(at, 3):
            raise ValueError(f"Point {name!r} needs three finite numbers.")
    for name, entry in lift.items():
        if name in points:
            raise ValueError(f"Point {name!r} is both given and lifted.")
        if not isinstance(entry, dict) or not _finite([entry.get("u"), entry.get("v")], 2):
            raise ValueError(f"Lifted point {name!r} needs a camera and its pixel u, v.")
        camera = entry.get("camera")
        if isinstance(camera, dict):
            if not _finite(camera.get("toWorld"), 16) or not isinstance(camera.get("fovX"), (int, float)) or not 0.0 < camera["fovX"] < math.pi \
                    or not isinstance(camera.get("width"), int) or not isinstance(camera.get("height"), int):
                raise ValueError(f"Lifted point {name!r} has a camera that is not a camera.")
        elif camera not in ids:
            raise ValueError(f"Lifted point {name!r} needs one of the cameras (by id) or a camera of its own.")
        if entry.get("side", "near") not in ("near", "far"):
            raise ValueError(f"Lifted point {name!r} has a side that is not near or far.")
    return points, lift


# A point is seen when the first surface along the way to it lies no nearer than this (metres) and it faces the camera.
SEEN_TOLERANCE = 0.01
# A named point faces the way the surface around it does: the area-weighted normal of the triangles within this radius (metres).
# One triangle's normal turns sideways on the side of a nose or in the cleft of the buttocks, and a profile camera then read the
# face or the buttocks as turned away (2026-11-03).
NORMAL_RADIUS = 0.06


def _ray(camera: dict[str, Any], u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """The world ray through a pixel (continuous, centres at half-integers): its origin (the eye) and unit direction."""
    c2w = to_world(camera)
    f = focal_px(camera)
    local = np.array([(u - 0.5 * camera["width"]) / f, -(v - 0.5 * camera["height"]) / f, -1.0])
    direction = c2w[:3, :3] @ local
    return c2w[:3, 3].copy(), direction / np.linalg.norm(direction)


def _cast(scene: Any, origins: np.ndarray, directions: np.ndarray) -> dict[str, np.ndarray]:
    import open3d as o3d

    rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
    answer = scene.cast_rays(o3d.core.Tensor(rays))
    return {"t": answer["t_hit"].numpy().astype(np.float64), "normal": answer["primitive_normals"].numpy().astype(np.float64)}


def regional_normal(vertices: np.ndarray, faces: np.ndarray, tree: Any, point: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """The area-weighted outward normal of the triangles whose centroids lie within NORMAL_RADIUS of `point` (the fallback when
    they cancel out, as on both sides of a thin part)."""
    near = tree.query_ball_point(point, NORMAL_RADIUS)
    if not near:
        return fallback
    tri = vertices[faces[near]]
    summed = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(axis=0)
    length = float(np.linalg.norm(summed))
    return summed / length if length > 1e-12 else fallback


def resolve_points(scene: Any, vertices: np.ndarray, points: dict[str, list[float]], lift: dict[str, dict[str, Any]],
                   cameras: dict[str, dict[str, Any]], faces: np.ndarray | None = None) -> dict[str, dict[str, list[float]] | None]:
    """Every named point on the surface with its outward normal (the region's around it when `faces` is given): given points
    snapped to the nearest surface point, lifted pixels along their camera's ray (None when the ray misses the mesh)."""
    import open3d as o3d

    out: dict[str, dict[str, list[float]] | None] = {}
    if points:
        names = list(points)
        query = o3d.core.Tensor(np.asarray([points[n] for n in names], np.float32))
        closest = scene.compute_closest_points(query)
        at = closest["points"].numpy().astype(np.float64)
        normals = closest["primitive_normals"].numpy().astype(np.float64)
        for i, name in enumerate(names):
            out[name] = {"at": at[i].tolist(), "normal": _unit(normals[i]).tolist()}
    reach = float(np.linalg.norm(vertices.max(0) - vertices.min(0))) + 1.0
    for name, entry in lift.items():
        camera = entry["camera"] if isinstance(entry["camera"], dict) else cameras[entry["camera"]]
        origin, direction = _ray(camera, float(entry["u"]), float(entry["v"]))
        near = _cast(scene, origin[None], direction[None])
        t = float(near["t"][0])
        if not math.isfinite(t):
            out[name] = None
            continue
        if entry.get("side", "near") == "far":
            # the last surface along the ray: the first one met coming back from beyond the body
            start = origin + direction * (t + reach)
            back = _cast(scene, start[None], -direction[None])
            point = start - direction * float(back["t"][0])
            normal = back["normal"][0]
        else:
            point = origin + direction * t
            normal = near["normal"][0]
        out[name] = {"at": point.tolist(), "normal": _unit(normal).tolist()}
    if faces is not None and len(out):
        from scipy.spatial import cKDTree

        tree = cKDTree(vertices[faces].mean(axis=1))
        for name, point in out.items():
            if point is not None:
                point["normal"] = _unit(regional_normal(vertices, faces, tree, np.asarray(point["at"]), np.asarray(point["normal"]))).tolist()
    return out


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def seen_from(scene: Any, camera: dict[str, Any], resolved: dict[str, dict[str, list[float]] | None]) -> dict[str, dict[str, Any]]:
    """What one camera sees of the named points: each one's pixel, how squarely it faces the camera and whether it is seen."""
    names = [name for name, point in resolved.items() if point is not None]
    if not names:
        return {}
    at = np.asarray([resolved[n]["at"] for n in names], np.float64)
    normal = np.asarray([resolved[n]["normal"] for n in names], np.float64)
    eye = to_world(camera)[:3, 3]
    toward = eye[None] - at
    distance = np.linalg.norm(toward, axis=1)
    toward = toward / np.maximum(distance, 1e-12)[:, None]
    facing = np.einsum("ij,ij->i", normal, toward)
    hit = _cast(scene, np.repeat(eye[None], len(names), 0), -toward)["t"]
    clear = ~np.isfinite(hit) | (hit >= distance - SEEN_TOLERANCE)
    pixel, depth = project(camera, at)
    out = {}
    for i, name in enumerate(names):
        out[name] = {"u": round(float(pixel[i, 0]), 2), "v": round(float(pixel[i, 1]), 2), "facing": round(float(facing[i]), 4),
                     "visible": bool(clear[i] and facing[i] > 0.0 and depth[i] > 0.0)}
    return out


def run(job: Job) -> dict[str, Any]:
    started = time.monotonic()
    mesh, cameras, passes = _check(job.params)
    points, lift = _check_points(job.params, cameras)
    feed = Feed(job)
    total = len(cameras)
    feed.step("render", "Loading the mesh", 0, total)
    vertices, faces = load_mesh(job.input(mesh))
    renderer = Renderer(vertices, faces)
    feed.log(f"{mesh}: {len(vertices)} vertices, {len(faces)} faces; drawing {', '.join(passes)} on {renderer.label}")
    sources: list[Source] = []
    paint, top = _check_paint(job.params, job.inputs)
    if "color" in passes:
        from PIL import Image

        feed.step("render", f"Seeing the body from the {len(paint)} pictures it is painted from", 0, total)
        for name, camera in paint:
            image = np.asarray(Image.open(job.input(name)).convert("RGB"))
            if image.shape[0] != camera["height"] or image.shape[1] != camera["width"]:
                raise ValueError(f"The paint picture {name!r} is {image.shape[1]}×{image.shape[0]}, not its camera's {camera['width']}×{camera['height']}.")
            sources.append(Source(camera, image, renderer.draw(camera).depth))
        feed.log(f"painting from {len(sources)} pictures, each pixel from the best of the {top} looking most nearly its way")
    scene = make_scene(vertices, faces) if points or lift else None
    resolved = resolve_points(scene, vertices, points, lift, {c["id"]: c for c in cameras}, faces) if scene is not None else {}
    missed = [name for name, point in resolved.items() if point is None]
    if missed:
        feed.log(f"No surface behind the pixels of {', '.join(missed)}")
    shots = []
    for index, camera in enumerate(cameras):
        cid = camera["id"]
        job.progress("render", index, total)
        feed.step("render", f"Rendering {cid}", index, total)
        moment = time.monotonic()
        frame = renderer.draw(camera)
        files: dict[str, str] = {}
        for kind in passes:
            name = f"{cid}.{kind}.png"
            job.output(name).write_bytes(png_bytes(painted_pass(frame, sources, top) if kind == "color" else draw_pass(frame, kind)))
            files[kind] = name
            feed.picture(name, "guide", cid)
        covered = int(frame.hit.sum())
        feed.log(f"{cid}: {camera['width']}×{camera['height']}, {covered} body pixels, {time.monotonic() - moment:.2f} s")
        shot: dict[str, Any] = {"camera": cid, "files": files}
        if scene is not None:
            shot["points"] = seen_from(scene, camera, resolved)
        shots.append(shot)
    job.progress("render", total, total)
    feed.step("render", "Rendered", total, total)
    feed.flush()
    result: dict[str, Any] = {"shots": shots, "seconds": round(time.monotonic() - started, 3)}
    if scene is not None:
        result["points"] = resolved
    return result
