"""A job's live feed: the meshes an op makes as it makes them, its current step and its log, for the app to draw as they come.

`Feed(job)` writes each mesh part to `<job folder>/live/<seq:05d>.part` (GET /files/:job/live/:name) and publishes its state
with `job.watch(state, force=True)`: {"live": {"parts": count, "run": job id}, "step": {name, label, done, total, startedAt},
"log": [{at, text}, ... the last LOG_LINES]} (times epoch ms). Every part publishes at once; a step or log line alone at most
every THROTTLE_S (the next publish carries it).

A part file, little-endian: uint32 header length H; H bytes of UTF-8 JSON header, padded with spaces so 4 + H is a multiple
of 4; n × 3 float32 vertices; m × 3 uint32 triangle indices. Header {"seq", "layer", "name", "vertices": n, "faces": m,
"replaces"}. Vertices are in layers.glb's frame and unit (anatomy.plan.export.write_glb: the generator's millimetres × SCALE,
metres, Y-up), so live parts overlay the finished body. `replaces` names a prefix, or several joined by "|": the viewer drops
every earlier part whose name starts with one (chunks replaced by the finished layer, the canonical mesh replaced step by step,
the form's design rounds by the next round and then by the finished skin).

Layers are "bone", "ligament", "muscle", "volume", "fat", "skin" and "canonical"; a chunk of an extraction still running is named
"<layer>:chunk:<k>" and snapped to one grid per layer (the cell fixed by its first chunk, so neighbouring chunks keep identical
border vertices and meet without cracks; no face cap), every other part welded and decimated by quadric decimation to `max_faces`.
`outward(sdf, V, F)` turns a chunk's faces to look out of the field (extraction winds them inward; the finished layer is turned
whole at the end), so the viewer lights the outside.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from anatomy.job import Job

FOLDER = "live"
SCALE = 0.001  # export.write_glb's default: millimetres to metres
LOG_LINES = 400
THROTTLE_S = 0.2
LAYERS = ("bone", "ligament", "muscle", "fascia", "volume", "fat", "skin", "canonical",
          "shell", "detail", "loops", "topology", "face", "flesh")
_LIVE_CACHE: "OrderedDict[str, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_LIVE_CACHE_CAP = 512


def _live_key(V: np.ndarray, F: np.ndarray, max_faces: int) -> str:
    h = hashlib.sha256()
    h.update(f"{V.shape}|{F.shape}|{max_faces}|".encode())
    sv = max(1, len(V) // 64)
    sf = max(1, len(F) // 64)
    h.update(np.ascontiguousarray(V[::sv]).tobytes())
    h.update(np.ascontiguousarray(F[::sf]).tobytes())
    return h.hexdigest()[:32]


def now_ms() -> int:
    return int(time.time() * 1000)


def encode(seq: int, layer: str, name: str, V: np.ndarray, F: np.ndarray, replaces: str | None) -> bytes:
    """One part file: header length, padded JSON header, float32 vertices, uint32 faces (all little-endian)."""
    V = np.ascontiguousarray(np.asarray(V, np.float64).reshape(-1, 3) * SCALE, "<f4")
    F = np.ascontiguousarray(np.asarray(F, np.int64).reshape(-1, 3), "<u4")
    header = json.dumps({"seq": int(seq), "layer": layer, "name": name, "vertices": int(len(V)), "faces": int(len(F)),
                         "replaces": replaces}).encode("utf-8")
    header += b" " * (-(4 + len(header)) % 4)
    return struct.pack("<I", len(header)) + header + V.tobytes() + F.tobytes()


def decode(data: bytes) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """A part file read back: (header, vertices (n, 3) float32 metres, faces (m, 3) uint32)."""
    (h,) = struct.unpack_from("<I", data, 0)
    header = json.loads(data[4:4 + h].decode("utf-8"))
    at = 4 + h
    n, m = header["vertices"], header["faces"]
    V = np.frombuffer(data, "<f4", n * 3, at).reshape(n, 3)
    F = np.frombuffer(data, "<u4", m * 3, at + n * 12).reshape(m, 3)
    return header, V, F


def weld(V, F, tol: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with vertices closer than `tol` (mm, by rounding to a grid of that size) merged and degenerate triangles dropped:
    extraction blocks arrive unwelded, so neighbouring blocks share their border only after this."""
    V = np.asarray(V, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return V, F
    _, first, inverse = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    # merged vertices keep the order they first appear in, so a mesh with nothing to weld comes back unchanged
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    F = rank[inverse.reshape(-1)][F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    used, remap = np.unique(F, return_inverse=True)
    return V[first[order]][used], remap.reshape(-1, 3).astype(np.int64)


def snap(V, F, size: float) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with every vertex moved to the centre of its `size` mm cell of the world grid and cells merged: meshes snapped
    with the same size share their border vertices exactly."""
    V = np.round(np.asarray(V, np.float64).reshape(-1, 3) / size) * size
    return weld(V, F, size / 2)


def outward(sdf: Callable[[np.ndarray], np.ndarray], V, F, probe: float = 1.0, samples: int = 48) -> np.ndarray:
    """The faces, turned over when their normals point to where the field `sdf` (mm points -> distances, negative inside) is lower:
    a sample of triangles is probed `probe` mm either side along its normal."""
    V = np.asarray(V, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return F
    tri = V[F[np.linspace(0, len(F) - 1, min(samples, len(F))).astype(np.int64)]]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    keep = length[:, 0] > 0
    if not keep.any():
        return F
    n = n[keep] / length[keep]
    c = tri[keep].mean(1)
    score = float(np.sum(np.asarray(sdf(c + n * probe)) - np.asarray(sdf(c - n * probe))))
    return F[:, [0, 2, 1]] if score < 0 else F


def _cluster(V: np.ndarray, F: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
    size = max(np.sqrt(2.0 * area / max_faces), 1e-6)
    for _ in range(8):
        out = mesh.simplify_vertex_clustering(voxel_size=size)
        if len(out.triangles) <= max_faces:
            break
        size *= 1.5
    return np.asarray(out.vertices, np.float64), np.asarray(out.triangles, np.int64)


def _quadric(V: np.ndarray, F: np.ndarray, max_faces: int) -> tuple[np.ndarray, np.ndarray]:
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32)))
    out = mesh.simplify_quadric_decimation(target_number_of_triangles=int(max_faces))
    return np.asarray(out.vertices, np.float64), np.asarray(out.triangles, np.int64)


def decimate(V, F, max_faces: int, *, cluster: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with at most `max_faces` triangles: untouched when it has no more, else Open3D's quadric decimation (vertex
    clustering when `cluster`); faces still above the cap after that are thinned evenly."""
    V = np.asarray(V, np.float64).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    max_faces = max(1, int(max_faces))
    if len(F) <= max_faces:
        return V, F
    V, F = (_cluster if cluster else _quadric)(V, F, max_faces)
    if len(F) > max_faces:
        F = F[np.linspace(0, len(F) - 1, max_faces).astype(np.int64)]
    return V, F


def _count(n: int) -> str:
    return f"{int(n):,}".replace(",", " ")


class Feed:
    """The live feed of one job (see the module docstring). Starts from an empty `live/` folder."""

    def __init__(self, job: Job):
        self.job = job
        self.folder = job.folder / FOLDER
        shutil.rmtree(self.folder, ignore_errors=True)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.seq = 0
        self.chunk_counts: dict[str, int] = {}
        self.snap_sizes: dict[str, float] = {}
        self.current: dict[str, Any] | None = None
        self.lines: deque[dict[str, Any]] = deque(maxlen=LOG_LINES)
        self.pictures: list[dict[str, Any]] = []
        self._numbers: dict[tuple[str, str | None], dict[str, Any]] = {}
        self._published = 0.0

    def state(self) -> dict[str, Any]:
        state: dict[str, Any] = {"live": {"parts": self.seq, "run": self.job.id}, "step": self.current, "log": list(self.lines)}
        if self.pictures:
            state["pictures"] = list(self.pictures)
        if self._numbers:
            state["numbers"] = list(self._numbers.values())
        return state

    def picture(self, name: str, kind: str, camera: str | None = None) -> None:
        """A picture the op has just written into the job's folder as `name` (a top-level scratch file, served at GET
        /files/:job/:name), announced at once so the app shows it while the op still runs (the engine's `watch.pictures`).
        The same name again replaces its earlier entry. `kind` is one of the app's live picture kinds (view, guide, normal,
        compare, uv, tile...), `camera` the camera it was seen from, if any."""
        self.pictures = [p for p in self.pictures if p["name"] != name]
        self.pictures.append({"name": str(name), "kind": str(kind), "camera": camera, "at": now_ms()})
        self.publish(force=True)

    def measured(self, rows: list[dict[str, Any]]) -> None:
        """Numbers measured now ({id, on, value}), announced at once (the engine's `watch.numbers`); a row replaces the
        earlier one with the same id and `on`."""
        for row in rows:
            key = (str(row["id"]), None if row.get("on") is None else str(row["on"]))
            self._numbers[key] = {"id": key[0], "on": key[1], "value": float(row["value"])}
        self.publish(force=True)

    def publish(self, force: bool = False) -> None:
        moment = time.monotonic()
        if force or moment - self._published >= THROTTLE_S:
            self._published = moment
            self.job.watch(self.state(), force=True)

    def part(self, layer: str, name: str, V, F, *, max_faces: int, replaces: str | None = None,
             seconds: float | None = None) -> None:
        """Decimates the mesh (world mm) to `max_faces`, writes it as the next part file and publishes at once. A part that is
        not a chunk logs one line (its full face count and, given, the `seconds` it took)."""
        if layer not in LAYERS:
            raise ValueError(f"There is no live layer {layer!r}; layers are {', '.join(LAYERS)}.")
        faces = int(np.asarray(F).reshape(-1, 3).shape[0])
        if faces == 0:
            return
        if ":chunk:" in name:
            if layer not in self.snap_sizes:
                a, b, c = (np.asarray(V, np.float64)[np.asarray(F, np.int64)[:, i]] for i in range(3))
                area = float(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum())
                self.snap_sizes[layer] = max(float(np.sqrt(2.0 * area / max_faces)), 1e-3)
            Vd, Fd = snap(V, F, self.snap_sizes[layer])
        else:
            V_arr = np.asarray(V, np.float64).reshape(-1, 3)
            F_arr = np.asarray(F, np.int64).reshape(-1, 3)
            lkey = _live_key(V_arr, F_arr, int(max_faces))
            hit = _LIVE_CACHE.get(lkey)
            if hit is not None:
                _LIVE_CACHE.move_to_end(lkey)
                Vd, Fd = hit
            else:
                disk_file = Path(os.environ.get("ANATOMY_DATA", "/data")) / "cache" / "live_parts" / f"{lkey}.npz"
                loaded = None
                if disk_file.is_file():
                    try:
                        with np.load(disk_file, allow_pickle=False) as data:
                            loaded = (np.asarray(data["V"], np.float64), np.asarray(data["F"], np.int64))
                    except Exception:
                        loaded = None
                if loaded is not None:
                    Vd, Fd = loaded
                else:
                    Vw, Fw = weld(V_arr, F_arr)
                    Vd, Fd = decimate(Vw, Fw, max_faces)
                    try:
                        disk_file.parent.mkdir(parents=True, exist_ok=True)
                        tmp_d = disk_file.parent / f".{os.getpid()}.{lkey}.tmp.npz"
                        np.savez(tmp_d, V=Vd, F=Fd)
                        tmp_d.replace(disk_file)
                    except Exception:
                        pass
                _LIVE_CACHE[lkey] = (Vd, Fd)
                while len(_LIVE_CACHE) > _LIVE_CACHE_CAP:
                    _LIVE_CACHE.popitem(last=False)
        if not len(Fd):
            return
        path = self.folder / f"{self.seq:05d}.part"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(encode(self.seq, layer, name, Vd, Fd, replaces))
        tmp.replace(path)
        self.seq += 1
        if ":chunk:" not in name:
            label = name if name.startswith(f"{layer}:") or name == layer else f"{layer} {name}"
            took = "" if seconds is None else f", {seconds:.1f} s"
            self._line(f"{label}: {_count(faces)} faces{took}")
        self.publish(force=True)

    def chunks(self, layer: str, max_faces: int) -> Callable[[np.ndarray, np.ndarray], None]:
        """A callback for grid.extract's `chunks`: each call becomes the part "<layer>:chunk:<k>"."""
        def chunk(V: np.ndarray, F: np.ndarray) -> None:
            k = self.chunk_counts.get(layer, 0)
            self.chunk_counts[layer] = k + 1
            self.part(layer, f"{layer}:chunk:{k}", V, F, max_faces=max_faces)
        return chunk

    def step(self, name: str, label: str, done: float, total: float) -> None:
        """The step now running and how far it is; `startedAt` is kept while the name stays the same."""
        started = self.current["startedAt"] if self.current and self.current["name"] == name else now_ms()
        self.current = {"name": name, "label": label, "done": done, "total": total, "startedAt": started}
        self.publish()

    def log(self, text: str) -> None:
        self._line(text)
        self.publish()

    def flush(self) -> None:
        """Publishes the latest state now (what the throttle held back)."""
        self.publish(force=True)

    def _line(self, text: str) -> None:
        self.lines.append({"at": now_ms(), "text": str(text)})
