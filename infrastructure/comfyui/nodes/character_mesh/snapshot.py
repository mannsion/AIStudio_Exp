"""Live mesh snapshots: every intermediate mesh of a run lands as a small GLB the app can fetch the moment it exists.

A snapshot is the engine's own mesh placed in the character frame (Y-up, metres, soles at y = 0, bounding box centred in x
and z, like `place` in the anatomy worker's shell_prepare), reduced to at most `max_faces` and written beside a json with the
engine's real counts. Files go to `<temp dir>/aistudio/meshlive/<prefix>.<phase>.glb` and `.json`; each is written under a
`.tmp` name and renamed, the json last, so a half-written file is never served. A snapshot never fails a run.
"""

import json
import re
import struct
import time
from pathlib import Path

import numpy as np

NAME = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
PHASE = re.compile(r"^[a-z0-9_-]{1,32}$")
KEEP_SECONDS = 2 * 3600
FOLDER = ("aistudio", "meshlive")


def valid_prefix(prefix):
    if not isinstance(prefix, str) or not NAME.match(prefix):
        raise ValueError("The snapshot prefix must be 1-80 letters, digits, '_' or '-'.")
    return prefix


def valid_phase(phase):
    if not isinstance(phase, str) or not PHASE.match(phase):
        raise ValueError("The snapshot phase must be 1-32 lowercase letters, digits, '_' or '-'.")
    return phase


def snapshot_directory():
    import folder_paths

    return Path(folder_paths.get_temp_directory()).joinpath(*FOLDER)


def snapshot_paths(directory, prefix, phase):
    """The glb and json paths for a prefix and phase, proven to sit directly in `directory`."""
    base = Path(directory).resolve()
    stem = f"{valid_prefix(prefix)}.{valid_phase(phase)}"
    glb, meta = (base / f"{stem}.glb").resolve(), (base / f"{stem}.json").resolve()
    if glb.parent != base or meta.parent != base:
        raise ValueError("The snapshot path leaves the meshlive folder.")
    return glb, meta


def place(vertices, height_m):
    """Y-up: scaled so the height along Y is `height_m`, soles at y = 0, bounding box centred in x and z."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[0] == 0 or vertices.shape[1] != 3:
        raise ValueError("The mesh has no vertices.")
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    height = float(high[1] - low[1])
    if height <= 0:
        raise ValueError("The mesh has no height.")
    out = (vertices - low) * (float(height_m) / height)
    out[:, 0] -= float(out[:, 0].max() + out[:, 0].min()) / 2
    out[:, 2] -= float(out[:, 2].max() + out[:, 2].min()) / 2
    return out


def _compact(vertices, faces):
    """Drop degenerate faces and unreferenced vertices."""
    faces = np.asarray(faces, dtype=np.int64)
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces = faces[keep]
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return vertices[used], inverse.reshape(-1, 3)


def cluster_reduce(vertices, faces, max_faces):
    """Vertex clustering on a uniform grid; the grid is refined until the face count fits `max_faces`."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    extent = float(np.max(high - low)) or 1.0
    cells = max(8.0, float(np.sqrt(max_faces / 2.0)))
    best = (vertices, faces)
    for _ in range(8):
        size = extent / cells
        cell = np.floor((vertices - low) / size).astype(np.int64)
        span = cell.max(axis=0) + 1
        key = (cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2]
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        count = len(first)
        sums = np.stack([np.bincount(inverse, weights=vertices[:, a], minlength=count) for a in range(3)], axis=1)
        merged = sums / np.bincount(inverse, minlength=count)[:, None]
        v, f = _compact(merged, inverse[faces])
        best = (v, f)
        if len(f) <= max_faces:
            break
        cells *= max(0.5, min(0.95, float(np.sqrt(max_faces / len(f)))))
    return best


def reduce_mesh(vertices, faces, max_faces):
    """At most `max_faces` faces: pyfqmr's quadric decimation when the container has it, else vertex clustering."""
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if max_faces <= 0 or len(faces) <= max_faces:
        return vertices, faces
    try:
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(vertices.astype(np.float64), faces.astype(np.int32))
        simplifier.simplify_mesh(target_count=int(max_faces), aggressiveness=7, preserve_border=True, verbose=False)
        v, f, _ = simplifier.getMesh()
        if len(f) > 0:
            return np.asarray(v, dtype=np.float32), np.asarray(f, dtype=np.int64)
    except Exception:
        pass
    v, f = cluster_reduce(vertices.astype(np.float64), faces, max_faces)
    return v.astype(np.float32), f


def vertex_normals(vertices, faces):
    v = vertices.astype(np.float64)
    tri = v[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(v)
    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    length[length == 0] = 1.0
    return (normals / length).astype(np.float32)


def glb_bytes(vertices, faces):
    """A binary glTF 2.0 with positions, normals and uint32 indices in one buffer."""
    vertices = np.ascontiguousarray(vertices, dtype=np.float32)
    faces = np.ascontiguousarray(faces, dtype=np.uint32)
    normals = vertex_normals(vertices, faces)
    positions, norms, indices = vertices.tobytes(), normals.tobytes(), faces.tobytes()
    body = positions + norms + indices
    low, high = vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()
    document = {
        "asset": {"version": "2.0", "generator": "AIStudio mesh snapshot"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 1, "NORMAL": 2}, "indices": 0, "mode": 4}]}],
        "buffers": [{"byteLength": len(body)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": len(positions) + len(norms), "byteLength": len(indices), "target": 34963},
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions), "target": 34962},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(norms), "target": 34962},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5125, "count": int(faces.size), "type": "SCALAR"},
            {"bufferView": 1, "componentType": 5126, "count": int(len(vertices)), "type": "VEC3", "min": low, "max": high},
            {"bufferView": 2, "componentType": 5126, "count": int(len(vertices)), "type": "VEC3"},
        ],
    }
    text = json.dumps(document, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    body += b"\0" * (-len(body) % 4)
    total = 12 + 8 + len(text) + 8 + len(body)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<II", len(text), 0x4E4F534A) + text
        + struct.pack("<II", len(body), 0x004E4942) + body
    )


def _write_atomic(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _sweep(directory, now):
    for entry in directory.iterdir():
        try:
            if entry.is_file() and now - entry.stat().st_mtime > KEEP_SECONDS:
                entry.unlink()
        except OSError:
            pass


def write_snapshot(vertices, faces, prefix, phase, height_m=1.63, max_faces=800000):
    """Place, reduce and write one snapshot; answers the json that was written."""
    started = time.time()
    directory = snapshot_directory()
    glb, meta = snapshot_paths(directory, prefix, phase)
    directory.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        raise ValueError("The mesh has no faces.")
    placed = place(vertices, height_m).astype(np.float32)
    shown_vertices, shown_faces = reduce_mesh(placed, faces, int(max_faces))
    _write_atomic(glb, glb_bytes(shown_vertices, shown_faces))
    info = {
        "phase": phase,
        "faces": int(len(faces)),
        "vertices": int(len(vertices)),
        "view_faces": int(len(shown_faces)),
        "seconds": round(time.time() - started, 3),
    }
    _write_atomic(meta, json.dumps(info).encode("utf-8"))
    _sweep(directory, time.time())
    return info


def first_mesh(mesh):
    """Vertices and faces (numpy) of the first mesh of a batch, honouring the real lengths of a padded batch."""
    vertices, faces = mesh.vertices[0], mesh.faces[0]
    counts, face_counts = getattr(mesh, "vertex_counts", None), getattr(mesh, "face_counts", None)
    if counts is not None and face_counts is not None:
        vertices, faces = vertices[: int(counts[0])], faces[: int(face_counts[0])]
    return vertices.detach().cpu().float().numpy(), faces.detach().cpu().long().numpy()


class AIStudioMeshSnapshot:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mesh": ("MESH",),
            "prefix": ("STRING", {"default": "run"}),
            "phase": ("STRING", {"default": "shape"}),
            "height_m": ("FLOAT", {"default": 1.63, "min": 0.1, "max": 10.0, "step": 0.01}),
            "max_faces": ("INT", {"default": 800000, "min": 1000, "max": 5000000, "step": 1000}),
        }}

    RETURN_TYPES = ()
    FUNCTION = "snapshot"
    OUTPUT_NODE = True
    CATEGORY = "AIStudio/Mesh"

    def snapshot(self, mesh, prefix, phase, height_m=1.63, max_faces=800000):
        try:
            vertices, faces = first_mesh(mesh)
            write_snapshot(vertices, faces, prefix, phase, height_m, max_faces)
        except Exception as error:
            print(f"[AIStudio] mesh snapshot '{phase}' skipped: {error}")
        return {}
