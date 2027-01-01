"""View-sized copies of a layers GLB (`layers.view.glb`): the page draws these, the full file stays for export and inspection.

`allocate(areas, counts, budget, floor)` splits a triangle budget over meshes by surface area: a mesh never gets more than it
has, never fewer than `floor` (or all it has when smaller), and the shares of the others are scaled to what is left.
`decimate_mesh(V, F, target)` is pymeshlab's quadric edge collapse with the mesh's boundary preserved.
`write_view_glb(src, dst, budget, floor)` reads every node of `src` (layers.glb: metres, Y-up), decimates each mesh to its
share of `budget` triangles in total, and writes them again under the same node names with the same `extras` (layer included)
and the same scene `extras`; a file already within the budget is copied mesh for mesh (no decimation). Returns the triangle
counts (before, after).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

VIEW_BUDGET = 1_200_000  # triangles in all view meshes of one file
VIEW_FLOOR = 300  # fewest triangles a decimated mesh keeps
SCALE = 0.001  # export.write_glb's default: millimetres to metres
_DECIMATE_MEM: "OrderedDict[str, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_DECIMATE_CAP = 512


def allocate(areas, counts, budget: int, floor: int = VIEW_FLOOR) -> list[int]:
    """Triangles per mesh: proportional to `areas` out of `budget`, within [min(floor, count), count] each."""
    areas = np.maximum(np.asarray(areas, np.float64), 1e-12)
    counts = np.asarray(counts, np.int64)
    if int(counts.sum()) <= budget:
        return [int(c) for c in counts]
    lo = np.minimum(floor, counts)
    out = np.zeros(len(counts), np.int64)
    fixed = np.zeros(len(counts), bool)
    for _ in range(len(counts) + 1):
        free = ~fixed
        if not free.any():
            break
        left = max(0, budget - int(out[fixed].sum()))
        share = left * areas[free] / areas[free].sum()
        out[free] = np.floor(share).astype(np.int64)
        over = free & (out >= counts)
        under = free & (out < lo)
        if not over.any() and not under.any():
            break
        out[over] = counts[over]
        out[under & ~over] = lo[under & ~over]
        fixed |= over | under
    return [int(x) for x in np.minimum(np.maximum(out, lo), counts)]


def _mesh_base_key(V: np.ndarray, F: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(f"{V.shape}|{F.shape}|".encode())
    step_v = max(1, len(V) // 64)
    step_f = max(1, len(F) // 64)
    h.update(np.ascontiguousarray(V[::step_v]).tobytes())
    h.update(np.ascontiguousarray(F[::step_f]).tobytes())
    return h.hexdigest()[:32]


def _mesh_key(V: np.ndarray, F: np.ndarray, target: int) -> str:
    return f"{_mesh_base_key(V, F)}_{target}"


_BASE_MEM: "OrderedDict[str, tuple[np.ndarray, np.ndarray]]" = OrderedDict()


def _run_pymeshlab(V: np.ndarray, F: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F))
    for goal in (target, int(target * 0.9)):
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=goal, preserveboundary=True, preservenormal=True, qualitythr=0.3)
        if ms.current_mesh().face_number() <= target:
            break
    ms.meshing_remove_unreferenced_vertices()
    mesh = ms.current_mesh()
    return np.asarray(mesh.vertex_matrix(), np.float64), np.asarray(mesh.face_matrix(), np.int64)


def decimate_mesh(V, F, target: int) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with about `target` triangles (at most, after a second pass): quadric edge collapse, boundaries preserved."""
    V = np.ascontiguousarray(V, np.float64)
    F = np.ascontiguousarray(F, np.int32)
    target = max(1, int(target))
    if len(F) <= target:
        return V, F.astype(np.int64)
    bkey = _mesh_base_key(V, F)
    key = f"{bkey}_{target}"
    hit = _DECIMATE_MEM.get(key)
    if hit is not None:
        _DECIMATE_MEM.move_to_end(key)
        return hit
    cache_dir = Path(os.environ.get("ANATOMY_DATA", "/data")) / "cache" / "decimate"
    disk_file = cache_dir / f"{key}.npz"
    if disk_file.is_file():
        try:
            with np.load(disk_file, allow_pickle=False) as data:
                res = (np.asarray(data["V"], np.float64), np.asarray(data["F"], np.int64))
                _DECIMATE_MEM[key] = res
                while len(_DECIMATE_MEM) > _DECIMATE_CAP:
                    _DECIMATE_MEM.popitem(last=False)
                return res
        except Exception:
            pass
    # Check if we already have a slightly larger decimated version of this exact mesh in memory or on disk
    src_V, src_F = V, F
    base_hit = _BASE_MEM.get(bkey)
    if base_hit is not None and len(base_hit[1]) >= target:
        src_V, src_F = base_hit[0], np.ascontiguousarray(base_hit[1], np.int32)
    else:
        base_disk = cache_dir / f"{bkey}_base.npz"
        if base_disk.is_file():
            try:
                with np.load(base_disk, allow_pickle=False) as data:
                    bV, bF = np.asarray(data["V"], np.float64), np.asarray(data["F"], np.int64)
                    _BASE_MEM[bkey] = (bV, bF)
                    if len(bF) >= target:
                        src_V, src_F = bV, np.ascontiguousarray(bF, np.int32)
            except Exception:
                pass
    res = _run_pymeshlab(src_V, src_F, target)
    if base_hit is None or len(res[1]) > len(base_hit[1]):
        _BASE_MEM[bkey] = res
        while len(_BASE_MEM) > _DECIMATE_CAP:
            _BASE_MEM.popitem(last=False)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            btmp = cache_dir / f".{os.getpid()}.{bkey}_base.tmp.npz"
            np.savez(btmp, V=res[0], F=res[1])
            btmp.replace(cache_dir / f"{bkey}_base.npz")
        except Exception:
            pass
    _DECIMATE_MEM[key] = res
    while len(_DECIMATE_MEM) > _DECIMATE_CAP:
        _DECIMATE_MEM.popitem(last=False)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_dir / f".{os.getpid()}.{key}.tmp.npz"
        np.savez(tmp, V=res[0], F=res[1])
        tmp.replace(disk_file)
    except Exception:
        pass
    return res


def _areas(meshes: list[dict]) -> list[float]:
    out = []
    for m in meshes:
        V, F = m["vertices_m"], m["faces"]
        out.append(float(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()))
    return out


def write_view_meshes(meshes: list[dict], dst: str | Path, scene_extras: dict | None = None,
                      budget: int = VIEW_BUDGET, floor: int = VIEW_FLOOR) -> tuple[int, int, list[dict]]:
    """Decimates in-memory `export.write_glb` mesh dicts (`vertices_mm`, `faces`, `layer`, `extras`) directly without
    reading `layers.glb` back from disk, writes `dst`, and returns `(before, after, view_meshes)`."""
    from anatomy.plan import export

    if not meshes:
        raise ValueError("write_view_meshes received no meshes.")
    counts = [len(m["faces"]) for m in meshes]
    areas = []
    for m in meshes:
        V = np.asarray(m["vertices_mm"], np.float64) * SCALE
        F = np.asarray(m["faces"], np.int64)
        areas.append(float(0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1).sum()))
    targets = allocate(areas, counts, budget, floor)
    out = []
    for m, target in zip(meshes, targets):
        V_m = np.asarray(m["vertices_mm"], np.float64) * SCALE
        V_dec, F_dec = decimate_mesh(V_m, m["faces"], target)
        out.append({"name": m["name"], "vertices_mm": V_dec / SCALE, "faces": F_dec,
                    "layer": m.get("layer"), "extras": dict(m.get("extras") or {})})
    export.write_glb(dst, out, extras=json.loads(json.dumps(scene_extras)) if scene_extras else None, scale=SCALE)
    return int(sum(counts)), int(sum(len(m["faces"]) for m in out)), out


def write_view_glb(src: str | Path, dst: str | Path, budget: int = VIEW_BUDGET, floor: int = VIEW_FLOOR) -> tuple[int, int]:
    """Writes the view copy of `src` to `dst` (see the module docstring); (triangles before, triangles after)."""
    from anatomy.gltf_rig import load_gltf
    from anatomy.plan import export

    meshes = export.read_glb_meshes(src)
    if not meshes:
        raise ValueError(f"{Path(src).name} has no meshes.")
    gltf, _ = load_gltf(src)
    scene = dict(gltf.scenes[0].extras or {}) if gltf.scenes else {}
    counts = [len(m["faces"]) for m in meshes]
    targets = allocate(_areas(meshes), counts, budget, floor)
    out = []
    for m, target in zip(meshes, targets):
        V, F = decimate_mesh(m["vertices_m"], m["faces"], target)
        extras = dict(m["extras"])
        layer = extras.pop("layer", None)
        out.append({"name": m["name"], "vertices_mm": V / SCALE, "faces": F, "layer": layer, "extras": extras})
    export.write_glb(dst, out, extras=json.loads(json.dumps(scene)) or None, scale=SCALE)
    return int(sum(counts)), int(sum(len(m["faces"]) for m in out))
