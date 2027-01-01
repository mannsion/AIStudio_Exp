"""Garment shells from a dressed mesh (3d-implementation.md §S14): each dressed triangle goes to the concept whose SAM votes lead
(at least `VOTE_MIN`), each concept's faces become a shell (debris pieces trimmed, ragged boundary faces trimmed, remeshed),
every shell vertex inside the body or within the offset of its skin is pushed out along the body's normal (signed distance),
the shell is thickened outward into a closed sheet and unwrapped (xatlas, per-corner UVs as the surface's `uv.f32`).

Inputs: `dressed.glb` (the dressed mesh in the body's frame), `body.glb` (the body, closed), `votes.f32` (per dressed triangle ×
garment, row-major f32). Params: `garments` (the concepts, the votes' columns), `thicknessM` (default 0.003), `offsetM` (default
0.002). Writes `garment-<i>.glb` and `garment-<i>.uv.f32` per shell. Result: { garments: [{ noun, faces, vertices, inside (vertices
inside the body before the push), remaining (vertices still inside after the push and thickening), file, uv }] }.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh, save_glb
from anatomy.ops.raycast import make_scene
from anatomy.ops.repair import compact, pieces

OP = "garments"

VOTE_MIN = 0.5
THICKNESS_M = 0.003
OFFSET_M = 0.002
# A piece below this share of a shell's largest piece, or below MIN_FACES faces, is debris [I].
PIECE_SHARE = 0.05
MIN_FACES = 20
TRIM_ROUNDS = 3
REMESH_ITERATIONS = 3


def owners(votes: np.ndarray, vote_min: float = VOTE_MIN) -> np.ndarray:
    """Per triangle the concept whose vote leads, or -1 when no vote reaches `vote_min`."""
    if votes.size == 0:
        return np.full(len(votes), -1, np.int64)
    best = np.argmax(votes, axis=1)
    return np.where(votes[np.arange(len(votes)), best] >= vote_min, best, -1).astype(np.int64)


def boundary_counts(faces: np.ndarray) -> np.ndarray:
    """Per face, how many of its edges no other face shares."""
    edges = np.sort(np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=1), axis=2).reshape(-1, 2)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    return (counts[inverse.reshape(-1)] == 1).reshape(-1, 3).sum(axis=1)


def trim(faces: np.ndarray) -> np.ndarray:
    """Debris pieces dropped, then faces with two or more open edges (slivers on a ragged rim) peeled for a few rounds."""
    groups = pieces(faces)
    if not groups:
        return faces[:0]
    keep = [g for g in groups if len(g) >= MIN_FACES and len(g) >= len(groups[0]) * PIECE_SHARE]
    if not keep:
        return faces[:0]
    f = faces[np.sort(np.concatenate(keep))]
    for _ in range(TRIM_ROUNDS):
        ragged = boundary_counts(f) >= 2
        if not ragged.any() or ragged.all():
            break
        f = f[~ragged]
    return f


def remesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pymeshlab's isotropic remesh at the shell's median edge length; the input when it fails."""
    import pymeshlab

    edges = vertices[faces[:, [1, 2, 0]]] - vertices[faces]
    target = float(np.median(np.linalg.norm(edges, axis=2)))
    if not target > 0:
        return vertices, faces
    try:
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(vertices, np.float64), face_matrix=np.ascontiguousarray(faces, np.int32)))
        kind = getattr(pymeshlab, "PureValue", None) or getattr(pymeshlab, "AbsoluteValue")
        ms.meshing_isotropic_explicit_remeshing(iterations=REMESH_ITERATIONS, targetlen=kind(target), featuredeg=60, selectedonly=False)
        m = ms.current_mesh()
        v, f = np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)
        return (v, f) if len(f) else (vertices, faces)
    except pymeshlab.PyMeshLabException:
        return vertices, faces


def signed_distance(scene: Any, points: np.ndarray) -> np.ndarray:
    """Signed distance to the body: negative inside."""
    import open3d as o3d

    return scene.compute_signed_distance(o3d.core.Tensor(np.ascontiguousarray(points, np.float32))).numpy().astype(np.float64)


def push_out(scene: Any, body_vertices: np.ndarray, body_faces: np.ndarray, vertices: np.ndarray, offset: float) -> tuple[np.ndarray, int]:
    """Every vertex closer than `offset` to the skin, or inside, moved to the closest skin point plus `offset` along the body's
    outward face normal there; the moved vertices and how many were inside before."""
    import open3d as o3d

    sd = signed_distance(scene, vertices)
    inside = int((sd < 0).sum())
    near = sd < offset
    if not near.any():
        return vertices, inside
    answer = scene.compute_closest_points(o3d.core.Tensor(np.ascontiguousarray(vertices[near], np.float32)))
    points = answer["points"].numpy().astype(np.float64)
    tris = body_faces[answer["primitive_ids"].numpy().astype(np.int64)]
    a, b, c = body_vertices[tris[:, 0]], body_vertices[tris[:, 1]], body_vertices[tris[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    out = vertices.copy()
    out[near] = points + normal * offset
    return out, inside


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals."""
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, faces[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def thicken(vertices: np.ndarray, faces: np.ndarray, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """The open shell as a closed sheet: an outer layer `thickness` out along the normals, the inner layer's faces turned inward
    and each open edge stitched to its outer copy with two triangles."""
    n = len(vertices)
    outer = vertices + vertex_normals(vertices, faces) * thickness
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    rim = edges[counts[inverse.reshape(-1)] == 1]
    a, b = rim[:, 0], rim[:, 1]
    # The turned inner face runs b→a and the outer a'→b', so the wall takes a→b and b'→a': (a, b, b') and (a, b', a').
    walls = np.concatenate([np.stack([a, b, b + n], axis=1), np.stack([a, b + n, a + n], axis=1)])
    return np.concatenate([vertices, outer]), np.concatenate([faces[:, ::-1], faces + n, walls]).astype(np.int64)


def parse(params: dict, inputs: list[str]) -> dict:
    garments = params.get("garments")
    if not isinstance(garments, list) or not garments or not all(isinstance(g, str) and g.strip() for g in garments):
        raise ValueError("garments must be a list of garment nouns.")
    for name in ("dressed.glb", "body.glb", "votes.f32"):
        if name not in inputs:
            raise ValueError(f"The garments op needs the input {name}.")
    thickness = float(params.get("thicknessM", THICKNESS_M))
    offset = float(params.get("offsetM", OFFSET_M))
    if not thickness > 0 or offset < 0:
        raise ValueError("thicknessM must be above zero and offsetM not below it.")
    return {"garments": garments, "thickness": thickness, "offset": offset}


def run(job: Job) -> dict:
    from anatomy.ops.remesh import unwrap

    p = parse(job.params or {}, job.inputs)
    garments = p["garments"]
    job.progress("reading", 0, len(garments) + 1)
    vertices, faces = load_mesh(job.input("dressed.glb"))
    body_vertices, body_faces = load_mesh(job.input("body.glb"))
    votes = np.fromfile(job.input("votes.f32"), dtype="<f4")
    if votes.size != len(faces) * len(garments):
        raise ValueError(f"votes.f32 has {votes.size} values, not {len(faces)} triangles × {len(garments)} garments.")
    owner = owners(votes.reshape(len(faces), len(garments)).astype(np.float64))
    scene = make_scene(body_vertices, body_faces)
    out = []
    for index, noun in enumerate(garments):
        job.progress(f"shell {noun}", index + 1, len(garments) + 1)
        entry = {"noun": noun, "faces": 0, "vertices": 0, "inside": 0, "remaining": 0, "file": None, "uv": None}
        shell = trim(faces[owner == index])
        if len(shell) == 0:
            out.append(entry)
            continue
        v, f = compact(vertices, shell)
        v, f = remesh(v, f)
        v, f = compact(v, f)
        v, inside = push_out(scene, body_vertices, body_faces, v, p["offset"])
        v, f = thicken(v, f, p["thickness"])
        remaining = int((signed_distance(scene, v) < 0).sum())
        uv, _ = unwrap(v, f, np.zeros(len(f), np.int64), [noun])
        name = f"garment-{index}"
        save_glb(job.output(f"{name}.glb"), v, f)
        uv.astype("<f4").tofile(job.output(f"{name}.uv.f32"))
        entry.update({"faces": int(len(f)), "vertices": int(len(v)), "inside": inside, "remaining": remaining, "file": f"{name}.glb", "uv": f"{name}.uv.f32"})
        out.append(entry)
    job.progress("done", len(garments) + 1, len(garments) + 1)
    return {"garments": out}
