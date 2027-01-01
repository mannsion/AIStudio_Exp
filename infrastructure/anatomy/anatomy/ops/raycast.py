"""The ray-cast detection passes (3d-implementation.md §8): one ray per pixel centre per shot through Embree (Open3D's
`RaycastingScene`), in the canonical camera of `anatomy.camera`.

Params are a CharacterRenderSpec (`RaycastParams`); every shot writes its one pass as `<shot id>-<pass>.png|.bin`:
- `clay`: Lambert from three fixed lights given in camera space, neutral grey, RGBA PNG with alpha = hit;
- `normal`: the camera-space normal as (n + 1) / 2, RGB PNG, black background;
- `depth`: planar depth in millimetres, 16-bit grey PNG, background 65535;
- `mask`: 8-bit grey, white on black;
- `position`: world xyz per pixel, raw f32 little-endian, NaN background (its image is the shot's mask PNG);
- `triangle`: the triangle hit per pixel, raw u32 little-endian, background 4294967295 (its image is the shot's mask PNG).
A hit outside the shot's [near, far] planar depth is background, as the camera clips it. `beauty` is Blender's.
"""

from __future__ import annotations

import struct
import zlib
from typing import Any

import numpy as np

from anatomy.camera import camera_directions, camera_of, pixel_rays
from anatomy.job import Job
from anatomy.mesh import load_mesh

OP = "raycast"

PASSES = ("clay", "normal", "depth", "mask", "position", "triangle")
BACKGROUND_DEPTH = 65535
BACKGROUND_TRIANGLE = 4294967295
MAX_PIXELS = 4096 * 4096

# Camera-space directions toward the lights (key upper left, fill right, rim from above behind) with their weights.
LIGHTS = (((-0.5, 0.6, 0.62), 0.75), ((0.65, 0.1, 0.75), 0.35), ((0.0, 0.8, -0.6), 0.25))
AMBIENT = 0.08
ALBEDO = 0.8


def cast(vertices: np.ndarray, faces: np.ndarray, shot: dict[str, Any], scene: Any = None) -> dict[str, Any]:
    """Casts one shot: per pixel (height, width) `hit`, planar `depth` (m, NaN background), world `position` (NaN background),
    `triangle` (u32, background 4294967295) and the camera-space unit `normal` (zero background), plus the shot's `camera`."""
    import open3d as o3d

    if scene is None:
        scene = make_scene(vertices, faces)
    camera = camera_of(shot)
    w, h = camera["width"], camera["height"]
    origins, directions = pixel_rays(camera)
    rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
    answer = scene.cast_rays(o3d.core.Tensor(rays))
    t = answer["t_hit"].numpy().astype(np.float64)
    ids = answer["primitive_ids"].numpy().astype(np.uint32)

    # Planar depth = distance along the unit ray / the length of its camera-space direction (whose z is -1).
    depth = t / np.linalg.norm(camera_directions(camera), axis=1)
    hit = np.isfinite(t) & (ids != BACKGROUND_TRIANGLE) & (depth >= shot["nearM"]) & (depth <= shot["farM"])
    position = np.full((h * w, 3), np.nan)
    position[hit] = origins[hit] + t[hit, None] * directions[hit]
    rotation = np.asarray(camera["view"], np.float64).reshape(4, 4)[:3, :3]
    normal = np.zeros((h * w, 3))
    # The face normal by the triangle's winding (counter-clockwise seen from outside), in float64 from the mesh itself.
    tri = np.asarray(faces, np.int64)[ids[hit]]
    v = np.asarray(vertices, np.float64)
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]) @ rotation.T
    lengths = np.linalg.norm(n, axis=1, keepdims=True)
    normal[hit] = np.divide(n, lengths, out=np.zeros_like(n), where=lengths > 0)
    return {
        "camera": camera,
        "hit": hit.reshape(h, w),
        "depth": np.where(hit, depth, np.nan).reshape(h, w),
        "position": position.reshape(h, w, 3),
        "triangle": np.where(hit, ids, BACKGROUND_TRIANGLE).astype(np.uint32).reshape(h, w),
        "normal": normal.reshape(h, w, 3),
    }


def make_scene(vertices: np.ndarray, faces: np.ndarray) -> Any:
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, np.float32)), o3d.core.Tensor(np.ascontiguousarray(faces, np.uint32)))
    return scene


def clay(cast_: dict[str, Any]) -> np.ndarray:
    """Two-sided Lambert from the three camera-space lights, neutral grey; RGBA uint8 with alpha = hit."""
    n = cast_["normal"]
    # Face the camera: a normal pointing away (seen from behind) is flipped, as a viewer sees that side.
    facing = np.where(n[..., 2:3] < 0, -n, n)
    light = np.full(n.shape[:2], AMBIENT)
    for direction, weight in LIGHTS:
        d = np.asarray(direction, np.float64)
        light += ALBEDO * weight * np.clip(facing @ (d / np.linalg.norm(d)), 0.0, None)
    grey = np.clip(np.round(light * 255), 0, 255).astype(np.uint8)
    hit = cast_["hit"]
    out = np.zeros((*hit.shape, 4), np.uint8)
    out[..., 0] = out[..., 1] = out[..., 2] = np.where(hit, grey, 0)
    out[..., 3] = np.where(hit, 255, 0)
    return out


def normal_rgb(cast_: dict[str, Any]) -> np.ndarray:
    rgb = np.clip(np.round((cast_["normal"] + 1) / 2 * 255), 0, 255).astype(np.uint8)
    return np.where(cast_["hit"][..., None], rgb, 0).astype(np.uint8)


def depth_mm(cast_: dict[str, Any]) -> np.ndarray:
    """Planar depth in whole millimetres, uint16; background (and anything at or beyond 65.535 m) 65535."""
    mm = np.round(np.nan_to_num(cast_["depth"], nan=0.0) * 1000)
    return np.where(cast_["hit"], np.clip(mm, 0, BACKGROUND_DEPTH - 1), BACKGROUND_DEPTH).astype(np.uint16)


def mask(cast_: dict[str, Any]) -> np.ndarray:
    return np.where(cast_["hit"], 255, 0).astype(np.uint8)


def png_bytes(image: np.ndarray) -> bytes:
    """A PNG of a (h, w) grey or (h, w, 3|4) RGB/RGBA uint8 or uint16 image (no filtering)."""
    channels = 1 if image.ndim == 2 else image.shape[2]
    color = {1: 0, 3: 2, 4: 6}[channels]
    bits = 16 if image.dtype == np.uint16 else 8
    h, w = image.shape[:2]
    data = image.astype(">u2" if bits == 16 else np.uint8).reshape(h, -1).view(np.uint8).reshape(h, -1)
    raw = np.concatenate([np.zeros((h, 1), np.uint8), data], axis=1).tobytes()

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", w, h, bits, color, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def _check(params: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(params.get("meshGlb"), str):
        raise ValueError("The raycast params need meshGlb, the uploaded GLB's name.")
    shots = params.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("The raycast params need at least one shot.")
    seen: set[str] = set()
    for shot in shots:
        sid, kind = shot.get("id"), shot.get("pass")
        if kind == "beauty":
            raise ValueError(f"Shot {sid!r} asks for a beauty pass; beauty is rendered by Blender, not the ray-caster.")
        if kind not in PASSES:
            raise ValueError(f"Shot {sid!r} asks for an unknown pass {kind!r}.")
        if not isinstance(sid, str) or sid in seen:
            raise ValueError(f"Shot ids must be distinct names; {sid!r} is not.")
        seen.add(sid)
        w, h = shot.get("width"), shot.get("height")
        if not isinstance(w, int) or not isinstance(h, int) or w < 1 or h < 1 or w * h > MAX_PIXELS:
            raise ValueError(f"Shot {sid!r} has an image size outside 1 to {MAX_PIXELS} pixels.")
        if not shot.get("lensMm", 0) > 0 or not shot.get("sensorMm", 0) > 0:
            raise ValueError(f"Shot {sid!r} needs a positive lens and sensor size.")
        if not 0 < shot.get("nearM", 0) < shot.get("farM", 0):
            raise ValueError(f"Shot {sid!r} needs 0 < near < far.")
        for key in ("eye", "target", "up"):
            if not isinstance(shot.get(key), list) or len(shot[key]) != 3:
                raise ValueError(f"Shot {sid!r} needs {key} as three numbers.")
    return shots


def run(job: Job) -> dict[str, Any]:
    shots = _check(job.params)
    job.progress("loading", 0, len(shots))
    vertices, faces = load_mesh(job.input(job.params["meshGlb"]))
    if len(faces) == 0:
        raise ValueError("The mesh has no triangles to cast against.")
    scene = make_scene(vertices, faces)
    stats = {"vertices": int(len(vertices)), "triangles": int(len(faces))}
    results = []
    for index, shot in enumerate(shots):
        job.progress("raycast", index, len(shots))
        found = cast(vertices, faces, shot, scene)
        sid, kind = shot["id"], shot["pass"]
        result: dict[str, Any] = {"id": sid, "pass": kind, "camera": found["camera"], "stats": stats}
        if kind == "clay":
            image = clay(found)
        elif kind == "normal":
            image = normal_rgb(found)
        elif kind == "depth":
            image = depth_mm(found)
            result["depth"] = {"file": f"{sid}-depth.png", "encoding": "png16-mm", "background": BACKGROUND_DEPTH}
        else:
            image = mask(found)
        png = f"{sid}-{kind}.png" if kind in ("clay", "normal", "depth", "mask") else f"{sid}-mask.png"
        job.output(png).write_bytes(png_bytes(image))
        result["png"] = png
        if kind == "position":
            name = f"{sid}-position.bin"
            job.output(name).write_bytes(found["position"].astype("<f4").tobytes())
            result["position"] = {"file": name, "encoding": "f32x3-le"}
        elif kind == "triangle":
            name = f"{sid}-triangle.bin"
            job.output(name).write_bytes(found["triangle"].astype("<u4").tobytes())
            result["triangle"] = {"file": name, "encoding": "u32-le", "background": BACKGROUND_TRIANGLE}
        results.append(result)
    job.progress("raycast", len(shots), len(shots))
    return {"shots": results}
