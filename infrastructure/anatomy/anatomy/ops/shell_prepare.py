"""A reconstruction brought into the character frame (3d-plan.md B2.4). The mesh (Pixal3D, TRELLIS.2 and Hi3D decodes are Y-up,
facing +Z) is made one closed surface first (a mesh that is one already keeps its largest piece; any other, a soup with inner
layers, holes and mixed winding as TRELLIS.2 decodes, is rebuilt by `repair.solidify` at SOLID_DIVISIONS of its height; it is
wound outward and its genus reported as it is: touching toes or fingers make handles, which the shape stage's gate judges), then
placed: scaled so
its height is `statureMm` with the soles at y = 0 and centred over the origin, then aligned finely by a similarity ICP on the
triangulated keypoints (each keypoint is matched to its nearest surface point, Umeyama on the pairs, `ROUNDS` rounds, pairs farther
than `MAX_PAIR` dropped). The genus comes from the Euler characteristic of the closed surface. Every keypoint is projected to its
nearest surface point for landmarks.json. Writes `shell.glb` (metres), `shell.proxy.glb` (decimated to `proxyFaces`) and
`landmarks.json` (`aistudio.landmarks/1`).

Params: `mesh`, `source` ('trellis2' | 'pixal3d' | 'hi3d'), `statureMm`, `keypoints` ([{id, point}] metres, character frame),
`proxyFaces`. Result: { statureMm (as measured on the aligned shell), genus, pieces, watertight, faces, seconds }.
"""

from __future__ import annotations

import json
import time

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed
from anatomy.math.procrustes import apply, umeyama
from anatomy.mesh import load_mesh, save_glb
from anatomy.ops import repair

OP = "shell_prepare"

SHELL = "shell.glb"
PROXY = "shell.proxy.glb"
LANDMARKS = "landmarks.json"
SOURCES = ("trellis2", "pixal3d", "hi3d")
ROUNDS = 10
MAX_PAIR = 0.05  # metres: a keypoint farther than this from the surface is not matched
SOLID_DIVISIONS = 768  # a soup is rebuilt on voxels this share of its height (2.3 mm on a 1.75 m body)
HAND_REACH = 0.09  # metres: how much of the body's farthest reach to each side counts as its hand


def nearest_surface(vertices: np.ndarray, faces: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The nearest point on the surface for each row of `points` (Open3D's exact closest point, Embree)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)), o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))
    query = o3d.core.Tensor(np.ascontiguousarray(points, np.float32))
    return scene.compute_closest_points(query)["points"].numpy().astype(np.float64)


def place(vertices: np.ndarray, stature_m: float) -> np.ndarray:
    """Y-up, +Z-facing source: scaled to the stature, soles at y = 0, bounding box centred over the origin in x and z."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    height = float(high[1] - low[1])
    if height <= 0:
        raise ValueError("The mesh has no height.")
    out = (vertices - low) * (stature_m / height)
    out[:, 0] -= float(out[:, 0].max() + out[:, 0].min()) / 2
    out[:, 2] -= float(out[:, 2].max() + out[:, 2].min()) / 2
    return out


def align(vertices: np.ndarray, faces: np.ndarray, keypoints: np.ndarray, rounds: int = ROUNDS) -> tuple[np.ndarray, int]:
    """Similarity ICP of the mesh onto the keypoints; answers the aligned vertices and the pairs the last round used."""
    used = 0
    for _ in range(rounds):
        near = nearest_surface(vertices, faces, keypoints)
        keep = np.linalg.norm(near - keypoints, axis=1) <= MAX_PAIR
        used = int(keep.sum())
        if used < 3:
            break
        s, r, t = umeyama(near[keep], keypoints[keep])
        vertices = apply(vertices, s, r, t)
    return vertices, used


def euler_genus(faces: np.ndarray) -> int:
    """Genus from the Euler characteristic V - E + F = 2 - 2g - b (b boundary loops; 0 for a closed surface)."""
    v = len(np.unique(faces))
    e = len(np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0))
    b = len(repair.boundary_loops(faces))
    return int(round((2 - b - (v - e + len(faces))) / 2))


def hands(vertices: np.ndarray) -> dict:
    """Where the body reaches farthest to each side (metres): the middle of its outermost HAND_REACH, its hands when the arms are out."""
    out = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        reach = vertices[:, 0] * sign
        out[side] = vertices[reach >= float(reach.max()) - HAND_REACH].mean(axis=0).tolist()
    return out


def run(job: Job) -> dict:
    t0 = time.monotonic()
    params = job.params or {}
    name = params.get("mesh") or (job.inputs[0] if job.inputs else None)
    if not name:
        raise ValueError("The shell needs a mesh input.")
    if params.get("source") not in SOURCES:
        raise ValueError(f"source must be one of {', '.join(SOURCES)}, not {params.get('source')!r}.")
    stature = float(params.get("statureMm", 0))
    if not stature > 0:
        raise ValueError("statureMm must be positive.")
    keypoints = params.get("keypoints") or []
    ids = [str(k["id"]) for k in keypoints]
    points = np.asarray([k["point"] for k in keypoints], np.float64).reshape(-1, 3)
    proxy_faces = int(params.get("proxyFaces", 0))
    if proxy_faces < 4:
        raise ValueError("proxyFaces must be at least 4.")
    feed = Feed(job)

    feed.step("read", "Reading the reconstruction", 0, 5)
    job.progress("reading", 0, 5)
    vertices, faces = load_mesh(job.input(name))
    feed.log(f"{name}: {len(vertices):,} vertices, {len(faces):,} faces ({params['source']})")

    feed.step("repair", "Repairing", 1, 5)
    job.progress("repairing", 1, 5)
    groups = sorted(repair.pieces(faces), key=lambda g: repair.volume(vertices, faces[g]), reverse=True)
    if not groups:
        raise ValueError(f"{name} has no faces.")
    if params.get("keepSurface"):
        # the engine's surface exactly as it made it: every piece and every face, only moved and scaled
        feed.log(f"kept as the engine made it: {len(groups):,} piece(s)")
        manifold = repair.as_manifold(vertices, faces)
    else:
        manifold = repair.as_manifold(*repair.compact(vertices, faces[groups[0]]))
        if manifold is not None:
            vertices, faces = repair.compact(vertices, faces[groups[0]])
            feed.log(f"closed already: the largest of {len(groups):,} piece(s) kept")
        else:
            voxel = float(np.ptp(vertices[:, 1])) / SOLID_DIVISIONS
            feed.log(f"not one closed surface ({len(groups):,} pieces); rebuilt from the faces seen from outside on {SOLID_DIVISIONS} voxels of its height")
            vertices, faces = repair.solidify(vertices, faces, voxel)
            manifold = repair.as_manifold(vertices, faces)
        faces = repair.outward_wound(vertices, faces)
    watertight = manifold is not None
    genus = euler_genus(faces)
    feed.log(f"{len(faces):,} faces, {'watertight' if watertight else 'not watertight'}, genus {genus}")

    feed.step("place", "Placing at stature", 2, 5)
    job.progress("placing", 2, 5)
    vertices = place(vertices, stature / 1000)

    feed.step("align", "Aligning to the keypoints", 3, 5)
    job.progress("aligning", 3, 5)
    pairs = 0
    if len(points):
        vertices, pairs = align(vertices, faces, points)
    feed.log(f"{pairs} of {len(points)} keypoints matched within {MAX_PAIR * 100:g} cm" if len(points) else "no keypoints; placed by stature only")
    height_mm = float((vertices[:, 1].max() - vertices[:, 1].min()) * 1000)

    feed.step("write", "Writing the shell", 4, 5)
    job.progress("writing", 4, 5)
    save_glb(job.output(SHELL), vertices, faces)
    if len(faces) > proxy_faces:
        pv, pf = repair.decimate(vertices, faces, proxy_faces)
    else:
        pv, pf = vertices, faces
    save_glb(job.output(PROXY), pv, pf)
    feed.part("shell", "shell", vertices * 1000.0, faces, max_faces=proxy_faces, seconds=time.monotonic() - t0)
    landmarks = nearest_surface(vertices, faces, points) if len(points) else points
    job.output(LANDMARKS).write_text(json.dumps({"schema": "aistudio.landmarks/1", "points": {i: p.tolist() for i, p in zip(ids, landmarks)}}))
    feed.measured([{"id": "genus", "on": "shell", "value": genus}, {"id": "stature", "on": "shell", "value": height_mm}])
    feed.step("done", "Shell ready", 5, 5)
    job.progress("done", 5, 5)
    return {"statureMm": height_mm, "genus": genus, "pieces": len(groups), "watertight": watertight, "faces": int(len(faces)),
            "vertices": int(len(vertices)), "hands": hands(vertices), "seconds": time.monotonic() - t0}
