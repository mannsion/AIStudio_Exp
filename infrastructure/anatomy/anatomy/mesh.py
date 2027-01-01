"""Mesh files for every op: load any triangle mesh (GLB/glTF/OBJ/PLY/STL) as plain arrays, save arrays as a GLB.

Loading never merges or reorders vertices (`process=False`), so a triangle index is the file's own triangle order: primitives
and nodes in the scene's order, each node's transform applied.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from trimesh.exchange.gltf import export_glb


def load_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """float64 vertices (n, 3) and int64 faces (m, 3) of every triangle mesh in the file, concatenated in world space."""
    scene = trimesh.load_scene(str(path), process=False)
    vertices: list[np.ndarray] = []
    faces: list[np.ndarray] = []
    offset = 0
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        geometry = scene.geometry.get(name)
        if not isinstance(geometry, trimesh.Trimesh) or len(geometry.faces) == 0:
            continue
        v = trimesh.transform_points(np.asarray(geometry.vertices, dtype=np.float64), transform)
        vertices.append(v)
        faces.append(np.asarray(geometry.faces, dtype=np.int64) + offset)
        offset += len(v)
    if not faces:
        raise ValueError(f"{Path(path).name} has no triangles.")
    return np.ascontiguousarray(np.concatenate(vertices), dtype=np.float64), np.ascontiguousarray(np.concatenate(faces), dtype=np.int64)


def save_glb(path: str | Path, vertices: np.ndarray, faces: np.ndarray, *, normals: np.ndarray | None = None,
             extras: dict[str, Any] | None = None) -> None:
    """One mesh as a GLB, vertices and faces kept as given. `normals` (n, 3) are written per vertex; `extras` (JSON) land in
    the scene's `extras` (trimesh reads them back into `Scene.metadata`)."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("A mesh needs vertices (n, 3) and faces (m, 3).")
    if len(f) and (f.min() < 0 or f.max() >= len(v)):
        raise ValueError("A face points at a vertex that does not exist.")
    kwargs: dict[str, Any] = {}
    if normals is not None:
        n = np.asarray(normals, dtype=np.float64)
        if n.shape != v.shape:
            raise ValueError("Normals must match the vertices (n, 3).")
        kwargs["vertex_normals"] = n
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False, **kwargs)

    def put_extras(tree: dict) -> None:
        if extras:
            tree["scenes"][tree.get("scene", 0)].setdefault("extras", {}).update(extras)

    data = export_glb(mesh.scene(), include_normals=normals is not None, tree_postprocessor=put_extras)
    Path(path).write_bytes(data)
