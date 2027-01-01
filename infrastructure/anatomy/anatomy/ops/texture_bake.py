"""The skin maps of the topology mesh per UDIM tile, from the views (3d-plan.md stage 7; the bake maths is anatomy/gpu/bake.py).

Inputs (TextureBakeParams, contracts/api.ts): `body` (the topology's body.glb: the animation mesh with its UDIM UVs, metres,
character frame), `detail` (surface_fit's detail.glb: the detailed surface the body was remeshed from), `albedo` (surface_fit's
delit atlas on detail.glb's own UVs), `lights` (surface_fit's lights.json: each view's SH light), `views` (FitView: camera,
picture, mask, optional camera-space normal map and weight), `size` (2048, 4096 or 8192) and `micro` (close-up micro detail).

Per tile (1001 + floor(u) + 10 floor(1 - v), glTF's v running down, from each face's UV centroid), at size × size:

- The texel table: the tile's faces drawn into UV space, so each covered texel knows its triangle and barycentrics (bake.py).
- Geometry: each texel's body point is cast along its body normal (both ways, at most REACH_M) onto detail.glb (Open3D's
  Embree scene); the signed hit distance is the displacement, the detail's interpolated normal at the hit the detailed normal,
  its UV the place in the fit's albedo atlas (the closest point stands in where no ray hits).
- Albedo: every view's samples, visibility-weighted (cos × pixel footprint × the view's weight; on the body's own depth, in the
  mask, facing the camera), each delit by dividing by its view's SH shading at the detailed normal, reduced by the robust
  median and inlier mean (bake.robust_colour). Where fewer than AGREE views agree the fit's atlas takes the rest of the weight
  (inliers / AGREE of the views, the remainder the fit); where nothing saw the texel and the fit has no colour it is filled
  (pull-push plus harmonic relaxation, the gutter too).
- Normal: the detailed normal in the body surface's tangent frame (bake.tangent_space). With `micro`: every view that has a
  normal map gives one sample per texel and the texel keeps the most confident (bake.gather_best: the close-up nearest and most
  frontal wins); that normal in the detailed surface's tangent frame is high-passed over HIGHPASS_MM (the mesh already holds the
  rest) and laid on the baked normal by reoriented normal mapping. Where no normal map sees the skin, procedural pores do the
  same job: skin_texture.py's cellular pores at the default pore dials (cell 0.9 mm, at least 4 texels; depth 0.1 mm), as a
  height turned into a normal. The two are blended over FEATHER_TEXELS so the edge of a close-up leaves no step.
- Displacement: the signed distance in mm as 16-bit (32768 the body surface, `displacementScaleMm` per 32767 steps, chosen per
  tile as the 99.9th percentile of |d| so nothing but outliers clips).
- Roughness and subsurface: from the albedo by bake.roughness_map and bake.subsurface_map (darker and redder regions: hair,
  creases, lips, mucosa); subsurface is written as the red scatter colour × that strength, as plan_texture writes it.

Lights are read in light.py's convention (raster camera space: +x right, +y down, +z away), 9 × 3 coefficients per view as
surface_fit writes them (`{"cameras": [{"camera": id, "sh": ..., "toWorld": ...}]}`), or `{"views": [...]}`, `{"lights": {id: ...}}`,
`{"lights": [...]}` or `{id: ...}`, the coefficients either 27 numbers (row-major 9 × 3) or 9 rows of 3; a view with no light is used
undelit, and says so in the log. A camera the fit nudged (its `toWorld` there) is projected from where the fit put it, so the colours
land where the fit saw them.

Live: the step per tile and phase, a log line per view, each finished tile's albedo as a `tile` picture and the coverage per tile
and overall as numbers. Outputs `<map>_<tile>.png` (albedo, normal, displacement, roughness, subsurface), preview.png (the
albedo tiles side by side) and report.json (`aistudio.texture-bake/1`: tiles, size, coverage per tile, displacement scales).
Result {tiles, coverage, seconds}.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from anatomy.job import Job

OP = "texture_bake"
SIZES = (2048, 4096, 8192)
FIRST_TILE = 1001
SAMPLES_PER_TEXEL = 8
AGREE = 2
FILL_ITERATIONS = 64
NORMAL_FILL_ITERATIONS = 8
REACH_M = 0.01
RAY_EPS_M = 1e-4
HIGHPASS_MM = 3.0
FEATHER_TEXELS = 4
PORE_CELL_MM = 0.9
PORE_DEPTH_MM = 0.10
PORE_PRESENCE = 0.7
PORE_GAIN = 1.5
PORE_SALT = 0x5EED
DISPLACEMENT_PERCENTILE = 99.9
DISPLACEMENT_FLOOR_MM = 0.01
SCATTER = (0.95, 0.36, 0.22)
PREVIEW = 512
CAST_CHUNK = 1 << 21


# ---------------------------------------------------------------- tiles and UVs

def udim_tile(u, v) -> np.ndarray:
    """UDIM tile numbers of glTF UVs (v down): 1001 + floor(u) + 10 floor(1 - v)."""
    u = np.asarray(u, np.float64)
    v = np.asarray(v, np.float64)
    return (FIRST_TILE + np.floor(u) + 10 * np.floor(1.0 - v)).astype(np.int64)


def tile_origin(tile: int) -> tuple[int, int]:
    """(column, row) of a UDIM tile, 1001 → (0, 0), 1012 → (1, 1)."""
    tile = int(tile)
    if not FIRST_TILE <= tile < FIRST_TILE + 100:
        raise ValueError(f"{tile} is not a UDIM tile (1001 to 1100).")
    k = tile - FIRST_TILE
    return k % 10, k // 10


def tile_local(uv, tile: int) -> np.ndarray:
    """glTF UVs (..., 2) in the tile's own [0, 1]² (v still down): (u - column, v + row)."""
    col, row = tile_origin(tile)
    uv = np.asarray(uv, np.float64)
    return np.stack([uv[..., 0] - col, uv[..., 1] + row], axis=-1)


def face_tiles(uv, faces) -> np.ndarray:
    """(F,) the tile of each face, from its UV centroid."""
    centre = np.asarray(uv, np.float64)[np.asarray(faces, np.int64)].mean(axis=1)
    return udim_tile(centre[:, 0], centre[:, 1])


def texel_mm(positions, faces, uv_local, size: int) -> float:
    """The median texel width in mm over the faces (metres in, the tile's local UVs at `size` texels)."""
    tri = np.asarray(positions, np.float64)[np.asarray(faces, np.int64)] * 1000.0
    t = np.asarray(uv_local, np.float64)[np.asarray(faces, np.int64)] * float(size)
    area3 = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area_uv = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    ok = area_uv > 1e-9
    if not ok.any():
        return 1.0
    return max(float(np.median(np.sqrt(area3[ok] / area_uv[ok]))), 1e-3)


# ---------------------------------------------------------------- lights, displacement, blending

def _coefficients(value: Any, camera: str) -> np.ndarray:
    a = np.asarray(value, np.float64)
    if a.size != 27:
        raise ValueError(f"The light of view {camera!r} has {a.size} numbers; an SH light has 9 × 3.")
    a = a.reshape(9, 3)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"The light of view {camera!r} is not finite.")
    return a


def _entry_value(entry: Mapping[str, Any]) -> Any:
    for key in ("sh", "coeffs", "coefficients", "light"):
        if key in entry:
            return entry[key]
    raise ValueError(f"A light entry for {entry.get('camera')!r} has no coefficients (sh).")


def light_table(doc: Any) -> dict[str, np.ndarray]:
    """lights.json as {camera id: (9, 3) SH coefficients} (the accepted shapes are in the module docstring)."""
    if isinstance(doc, Mapping) and "cameras" in doc:
        doc = doc["cameras"]
    elif isinstance(doc, Mapping) and "views" in doc:
        doc = doc["views"]
    elif isinstance(doc, Mapping) and "lights" in doc:
        doc = doc["lights"]
    out: dict[str, np.ndarray] = {}
    if isinstance(doc, list):
        for entry in doc:
            if not isinstance(entry, Mapping) or "camera" not in entry:
                raise ValueError("Every light in lights.json needs its camera.")
            camera = str(entry["camera"])
            out[camera] = _coefficients(_entry_value(entry), camera)
        return out
    if isinstance(doc, Mapping):
        for camera, value in doc.items():
            if camera == "schema":
                continue
            value = _entry_value(value) if isinstance(value, Mapping) else value
            out[str(camera)] = _coefficients(value, str(camera))
        return out
    raise ValueError("lights.json is neither a list nor a table of lights.")


def nudged_cameras(doc: Any) -> dict[str, list[float]]:
    """{camera id: toWorld (16 numbers, row-major)} of the cameras surface_fit nudged (its lights.json `cameras`); none otherwise."""
    rows = doc.get("cameras") if isinstance(doc, Mapping) else None
    out: dict[str, list[float]] = {}
    for entry in rows if isinstance(rows, list) else []:
        if not isinstance(entry, Mapping) or "camera" not in entry:
            continue
        m = np.asarray(entry.get("toWorld") if entry.get("toWorld") is not None else [], np.float64).reshape(-1)
        if m.size == 16 and np.all(np.isfinite(m)):
            out[str(entry["camera"])] = m.tolist()
    return out


def displacement_scale(d_mm) -> float:
    """mm per 32767 steps: the 99.9th percentile of |d|, at least DISPLACEMENT_FLOOR_MM, rounded up to 0.001 mm."""
    d = np.abs(np.asarray(d_mm, np.float64).reshape(-1))
    d = d[np.isfinite(d)]
    top = float(np.percentile(d, DISPLACEMENT_PERCENTILE)) if len(d) else 0.0
    return math.ceil(max(top, DISPLACEMENT_FLOOR_MM) * 1000.0) / 1000.0


def encode_displacement(d_mm, scale_mm: float) -> np.ndarray:
    """Signed mm → uint16: 32768 the surface, ±32767 steps at ±scale_mm (clipped beyond)."""
    d = np.nan_to_num(np.asarray(d_mm, np.float64))
    return np.clip(np.round(32768.0 + d / float(scale_mm) * 32767.0), 0, 65535).astype(np.uint16)


def blend_fit(view_colour, inliers, fit_colour, fit_ok):
    """Per texel the views' robust colour (N, 3) with `inliers` (N,) agreeing samples and the fit's atlas colour (N, 3), valid
    where `fit_ok` (N,): the views weigh min(inliers / AGREE, 1), the fit the rest; a texel no view saw takes the fit's colour.
    Returns (colour (N, 3), known (N,) bool). Works on torch tensors."""
    import torch
    share = (inliers.float() / AGREE).clamp(0, 1)[:, None]
    seen = inliers > 0
    mixed = share * view_colour + (1 - share) * fit_colour
    colour = torch.where(fit_ok[:, None], mixed, view_colour)
    colour = torch.where((~seen & ~fit_ok)[:, None], torch.zeros_like(colour), colour)
    return colour, seen | fit_ok


def pore_height(points_mm, cell_mm: float, salt: int = PORE_SALT) -> np.ndarray:
    """Height in mm (≤ 0) of procedural pores at body points (n, 3) mm: skin_texture's cellular bowls at its default dials."""
    from anatomy.plan import skin_texture
    p = np.asarray(points_mm, np.float32)
    if not len(p):
        return np.zeros(0, np.float32)
    dist, ident = skin_texture.cellular(p, float(cell_mm), np.full(len(p), PORE_PRESENCE, np.float32), int(salt))
    bowl = np.exp(-(dist / (0.25 * cell_mm)) ** 2)
    return (-PORE_DEPTH_MM * bowl * (0.6 + 0.8 * ident)).astype(np.float32)


# ---------------------------------------------------------------- surfaces

def welded_normals(positions, faces) -> np.ndarray:
    """Area-weighted unit vertex normals with vertices at the same place counted as one (UV seams split vertices; the normal
    must not split with them)."""
    V = np.asarray(positions, np.float64)
    Fc = np.asarray(faces, np.int64)
    _, inverse = np.unique(np.round(V * 1e7).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    tri = V[Fc]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    acc = np.zeros((int(inverse.max()) + 1 if len(inverse) else 0, 3))
    for k in range(3):
        np.add.at(acc, inverse[Fc[:, k]], fn)
    acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return acc[inverse]


@dataclass
class Surface:
    positions: np.ndarray       # (V, 3) metres
    faces: np.ndarray           # (F, 3)
    uv: np.ndarray | None       # (V, 2) glTF (v down) or None
    normals: np.ndarray         # (V, 3) welded unit normals


def read_surface(path) -> Surface:
    """Every triangle mesh of a GLB in world space (as mesh.load_mesh), with TEXCOORD_0 back in glTF's convention (trimesh
    flips v to point up on load) when every mesh has one."""
    import trimesh
    scene = trimesh.load_scene(str(path), process=False)
    vertices, faces, uvs = [], [], []
    have_uv = True
    offset = 0
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        geometry = scene.geometry.get(name)
        if not isinstance(geometry, trimesh.Trimesh) or len(geometry.faces) == 0:
            continue
        v = trimesh.transform_points(np.asarray(geometry.vertices, np.float64), transform)
        uv = getattr(geometry.visual, "uv", None)
        if uv is None or len(uv) != len(v):
            have_uv = False
        else:
            uv = np.asarray(uv, np.float64)
            uvs.append(np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1))
        vertices.append(v)
        faces.append(np.asarray(geometry.faces, np.int64) + offset)
        offset += len(v)
    if not faces:
        raise ValueError(f"{getattr(path, 'name', path)} has no triangles.")
    V = np.concatenate(vertices)
    Fc = np.concatenate(faces)
    return Surface(V, Fc, np.concatenate(uvs) if have_uv and uvs else None, welded_normals(V, Fc))


class DetailCaster:
    """detail.glb as an Open3D ray-casting scene: body points cast along their normals onto it."""

    def __init__(self, detail: Surface):
        import open3d as o3d
        self.o3d = o3d
        self.detail = detail
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(detail.positions.astype(np.float32)),
                                 o3d.core.Tensor(detail.faces.astype(np.uint32)))

    def offsets(self, points: np.ndarray, normals: np.ndarray):
        """(signed distance m (n,), detail normal (n, 3), detail uv (n, 2) or None) for body points and unit normals."""
        o3d = self.o3d
        P = np.asarray(points, np.float32)
        N = np.asarray(normals, np.float32)
        n = len(P)
        best = np.full(n, np.inf, np.float64)
        signed = np.zeros(n, np.float64)
        prim = np.full(n, -1, np.int64)
        bary = np.zeros((n, 2), np.float64)
        for sign in (1.0, -1.0):
            d = N * sign
            rays = np.concatenate([P - d * RAY_EPS_M, d], axis=1).astype(np.float32)
            ans = self.scene.cast_rays(o3d.core.Tensor(rays))
            t = ans["t_hit"].numpy().astype(np.float64) - RAY_EPS_M
            t = np.where(np.isfinite(t), np.maximum(t, 0.0), np.inf)
            better = (t <= REACH_M) & (t < best)
            best = np.where(better, t, best)
            signed = np.where(better, sign * t, signed)
            prim = np.where(better, ans["primitive_ids"].numpy().astype(np.int64), prim)
            bary = np.where(better[:, None], ans["primitive_uvs"].numpy().astype(np.float64), bary)
        miss = ~np.isfinite(best)
        if miss.any():
            ans = self.scene.compute_closest_points(o3d.core.Tensor(P[miss]))
            q = ans["points"].numpy().astype(np.float64)
            signed[miss] = np.einsum("ij,ij->i", q - P[miss], N[miss])
            prim[miss] = ans["primitive_ids"].numpy().astype(np.int64)
            bary[miss] = ans["primitive_uvs"].numpy().astype(np.float64)
        tri = self.detail.faces[np.clip(prim, 0, len(self.detail.faces) - 1)]
        w = np.stack([1.0 - bary[:, 0] - bary[:, 1], bary[:, 0], bary[:, 1]], axis=1)
        nd = np.einsum("nk,nkc->nc", w, self.detail.normals[tri])
        nd /= np.maximum(np.linalg.norm(nd, axis=1, keepdims=True), 1e-12)
        uv = None if self.detail.uv is None else np.einsum("nk,nkc->nc", w, self.detail.uv[tri])
        return signed, nd, uv


# ---------------------------------------------------------------- params

def _params(job: Job) -> dict[str, Any]:
    p = job.params or {}
    size = p.get("size", 4096)
    if isinstance(size, bool) or size not in SIZES:
        raise ValueError(f"size must be one of {', '.join(map(str, SIZES))}.")
    micro = p.get("micro", True)
    if not isinstance(micro, bool):
        raise ValueError("micro must be true or false.")
    names = {}
    for key in ("body", "detail", "albedo", "lights"):
        name = p.get(key)
        if not isinstance(name, str) or not name:
            raise ValueError(f"texture_bake needs {key} (a scratch file name).")
        job.input(name)
        names[key] = name
    views = p.get("views")
    if not isinstance(views, list) or not views:
        raise ValueError("texture_bake needs at least one view.")
    from anatomy.gpu import camera as cameras
    checked = []
    for i, view in enumerate(views):
        if not isinstance(view, Mapping) or not isinstance(view.get("camera"), Mapping):
            raise ValueError(f"View {i + 1} has no camera.")
        cam = view["camera"]
        cameras.focal_px(cam)
        cameras.to_world(cam)
        for key in ("picture", "mask"):
            if not isinstance(view.get(key), str):
                raise ValueError(f"View {cam.get('id')!r} has no {key}.")
            job.input(view[key])
        if view.get("normal") is not None:
            job.input(view["normal"])
        weight = view.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not weight >= 0:
            raise ValueError(f"View {cam.get('id')!r} has a weight that is not a number of at least 0.")
        checked.append({**view, "weight": float(weight)})
    return {"size": int(size), "micro": micro, **names, "views": checked}


def _image(path, mode: str) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert(mode))


def _resized(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    if mask.shape[1] == width and mask.shape[0] == height:
        return mask
    from PIL import Image
    return np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST))


def _scaled_focal(cam: Mapping[str, Any], width: int, height: int) -> float:
    """The camera's focal in the pixels of an image `width` × `height` drawn from it (same aspect)."""
    from anatomy.gpu import camera as cameras
    cw, ch = float(cam["width"]), float(cam["height"])
    if abs(height / width - ch / cw) > 0.01 * (ch / cw):
        raise ValueError(f"An image of view {cam.get('id')!r} is {width} × {height}; its camera is {int(cw)} × {int(ch)}.")
    return cameras.focal_px(cam) * width / cw


def _save(path, array: np.ndarray) -> None:
    from PIL import Image
    Image.fromarray(array).save(path, format="PNG", compress_level=3)


# ---------------------------------------------------------------- the bake

def run(job: Job) -> dict[str, Any]:
    import torch

    from anatomy.gpu import bake
    from anatomy.gpu import camera as cameras
    from anatomy.gpu import device as gpu_device
    from anatomy.gpu.raster import Rasterizer
    from anatomy.live import Feed

    params = _params(job)
    started = time.monotonic()
    if not gpu_device.has_nvdiffrast():
        raise ValueError("texture_bake draws with nvdiffrast, which this worker does not have.")
    feed = Feed(job)
    dev = gpu_device.device()
    size = params["size"]
    feed.step("read", "Reading the body, the detail and the views", 0, 1)
    body = read_surface(job.input(params["body"]))
    if body.uv is None:
        raise ValueError(f"{params['body']} has no UVs: the topology's body must carry its UDIM layout.")
    detail = read_surface(job.input(params["detail"]))
    caster = DetailCaster(detail)
    lights_doc = json.loads(job.input(params["lights"]).read_text())
    lights = light_table(lights_doc)
    nudged = nudged_cameras(lights_doc)
    atlas = torch.as_tensor(_image(job.input(params["albedo"]), "RGB"), device=dev).float() / 255.0
    if detail.uv is None:
        feed.log(f"{params['detail']} has no UVs: the fit's albedo cannot stand in where the views do not agree.")
    views = []
    for view in params["views"]:
        cam = view["camera"]
        if str(cam["id"]) in nudged:
            cam = {**cam, "toWorld": nudged[str(cam["id"])]}
        picture = _image(job.input(view["picture"]), "RGB")
        mask = _image(job.input(view["mask"]), "L")
        normal = _image(job.input(view["normal"]), "RGB") if params["micro"] and view.get("normal") else None
        coeffs = lights.get(str(cam["id"]))
        if coeffs is None:
            feed.log(f"{cam['id']}: lights.json has no light for it; its colours are used as drawn.")
        views.append({"camera": cam, "picture": picture, "mask": mask, "normal": normal, "coeffs": coeffs,
                      "weight": view["weight"]})
    feed.log(f"{len(views)} views, {sum(v['normal'] is not None for v in views)} with normal maps; "
             f"body {len(body.faces)} faces, detail {len(detail.faces)} faces")

    tiles_of_face = face_tiles(body.uv, body.faces)
    tiles = sorted(int(t) for t in np.unique(tiles_of_face))
    for t in tiles:
        tile_origin(t)
    rasterizer = Rasterizer(dev)
    verts = torch.as_tensor(body.positions, dtype=torch.float32, device=dev)
    smooth_n = torch.as_tensor(body.normals, dtype=torch.float32, device=dev)
    faces_all = torch.as_tensor(body.faces, dtype=torch.int64, device=dev)
    per_view = []
    for view in views:
        cam = view["camera"]
        h, w = view["picture"].shape[:2]
        entry = {
            "id": str(cam["id"]),
            "verts": cameras.raster_points(cam, verts),
            "normals": cameras.raster_directions(cam, smooth_n),
            "focal": _scaled_focal(cam, w, h),
            "picture": torch.as_tensor(view["picture"]),
            "mask": torch.as_tensor(_resized(view["mask"], w, h).astype(np.float32) / 255.0),
            "rotation": torch.as_tensor(np.diag([1.0, -1.0, -1.0]) @ cameras.to_camera(cam)[:3, :3], dtype=torch.float32),
            "coeffs": None if view["coeffs"] is None else torch.as_tensor(view["coeffs"], dtype=torch.float32, device=dev),
            "weight": view["weight"],
            "normal": None,
        }
        if view["normal"] is not None:
            nh, nw = view["normal"].shape[:2]
            entry["normal"] = torch.as_tensor(view["normal"])
            entry["normal_focal"] = _scaled_focal(cam, nw, nh)
            entry["normal_mask"] = torch.as_tensor(_resized(view["mask"], nw, nh).astype(np.float32) / 255.0)
            entry["to_world"] = torch.as_tensor(cameras.to_world(cam)[:3, :3], dtype=torch.float32)
        per_view.append(entry)

    report_tiles: dict[str, Any] = {}
    previews = []
    island_total = known_total = 0
    with torch.no_grad():
        for k, tile in enumerate(tiles):
            job.progress("texture", k, len(tiles))
            made = _bake_tile(job, feed, tile, k, len(tiles), size, params["micro"], body, tiles_of_face, caster, atlas,
                              per_view, rasterizer, verts, smooth_n, faces_all, dev)
            report_tiles[str(tile)] = made["report"]
            previews.append(made["preview"])
            island_total += made["island"]
            known_total += made["known"]
            feed.picture(f"albedo_{tile}.png", "tile", None)
            feed.measured([{"id": "coverage", "on": str(tile), "value": made["report"]["coverage"]},
                           {"id": "viewCoverage", "on": str(tile), "value": made["report"]["viewCoverage"]}]
                          + ([{"id": "microCoverage", "on": str(tile), "value": made["report"]["microCoverage"]}]
                             if params["micro"] else []))
            if dev.type == "cuda":
                torch.cuda.empty_cache()

    coverage = round(known_total / max(island_total, 1), 5)
    _save(job.output("preview.png"), np.concatenate(previews, axis=1))
    feed.picture("preview.png", "tile", None)
    feed.measured([{"id": "coverage", "on": None, "value": coverage}])
    seconds = round(time.monotonic() - started, 2)
    job.output("report.json").write_text(json.dumps({
        "schema": "aistudio.texture-bake/1",
        "tiles": tiles,
        "size": size,
        "micro": params["micro"],
        "coverage": coverage,
        "perTile": report_tiles,
        "seconds": seconds,
    }, indent=1))
    feed.step("done", "Skin maps baked", 1, 1)
    feed.log(f"{len(tiles)} tiles at {size}: coverage {100 * coverage:.2f} %, {seconds:.1f} s")
    feed.flush()
    job.progress("texture", len(tiles), len(tiles))
    return {"tiles": tiles, "coverage": coverage, "seconds": seconds}


def _bake_tile(job, feed, tile, k, count, size, micro, body, tiles_of_face, caster, atlas, per_view, rasterizer, verts,
               smooth_n, faces_all, dev) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from anatomy.gpu import bake

    label = f"Tile {tile} ({k + 1} of {count})"
    mine = np.nonzero(tiles_of_face == tile)[0]
    uv_local = tile_local(body.uv, tile)
    tmm = texel_mm(body.positions, body.faces[mine], uv_local, size)
    faces_t = faces_all[torch.as_tensor(mine, device=dev)]
    uv_t = torch.as_tensor(uv_local, dtype=torch.float32, device=dev)
    table = bake.texel_table(rasterizer, uv_t, faces_t, size)
    n_texels = int(table.index.shape[0])
    covered = table.covered
    feed.log(f"tile {tile}: {len(mine)} faces, {n_texels} texels, {tmm:.3f} mm per texel")

    # geometry: displacement, detailed normal and the fit's colour per texel
    feed.step(f"geometry:{tile}", f"{label}: casting onto the detail", 0, n_texels)
    disp = torch.zeros(n_texels, dtype=torch.float32, device=dev)
    nd = torch.zeros(n_texels, 3, dtype=torch.float16, device=dev)
    fit_colour = torch.zeros(n_texels, 3, dtype=torch.float32, device=dev)
    fit_ok = torch.zeros(n_texels, dtype=torch.bool, device=dev)
    for start in range(0, n_texels, CAST_CHUNK):
        end = min(start + CAST_CHUNK, n_texels)
        p = bake.texel_attribute(table, verts, faces_t, start, end)
        n = F.normalize(bake.texel_attribute(table, smooth_n, faces_t, start, end), dim=-1)
        d, normal, uv = caster.offsets(p.cpu().numpy(), n.cpu().numpy())
        disp[start:end] = torch.as_tensor(d * 1000.0, dtype=torch.float32, device=dev)
        nd[start:end] = torch.as_tensor(normal, dtype=torch.float16, device=dev)
        if uv is not None:
            uvd = torch.as_tensor(uv, dtype=torch.float32, device=dev)
            inside = (uvd >= 0).all(1) & (uvd <= 1).all(1)
            a = atlas.shape[0]
            fit_colour[start:end] = bake._bilinear(atlas, uvd[:, 0] * atlas.shape[1], uvd[:, 1] * a)
            fit_ok[start:end] = inside
        feed.step(f"geometry:{tile}", f"{label}: casting onto the detail", end, n_texels)
        job.check()

    # albedo and micro samples from every view
    top = bake.TopK(n_texels, SAMPLES_PER_TEXEL, dev)
    best = bake.BestSample(n_texels, dev) if micro else None
    for i, view in enumerate(per_view):
        feed.step(f"views:{tile}", f"{label}: gathering view {view['id']}", i, len(per_view))
        seen = bake.gather_frame(rasterizer, table, top, view["verts"], view["normals"], faces_all, view["focal"],
                                 view["picture"], view["mask"], texel_faces=faces_t, texel_normals=nd,
                                 rotation=view["rotation"], coeffs=view["coeffs"], scale=view["weight"])
        line = f"tile {tile}: {view['id']} saw {seen} texels"
        if best is not None and view["normal"] is not None:
            got = bake.gather_best(rasterizer, table, best, view["verts"], view["normals"], faces_all, view["normal_focal"],
                                   view["normal"], view["normal_mask"], view["to_world"], texel_faces=faces_t,
                                   scale=view["weight"])
            line += f", its normal map {got}"
        feed.log(line)
        job.check()
    feed.step(f"views:{tile}", f"{label}: views gathered", len(per_view), len(per_view))

    # albedo
    feed.step(f"albedo:{tile}", f"{label}: albedo", 0, 1)
    colour, inliers = top.reduce()
    del top
    colour, known = blend_fit(colour, inliers, fit_colour, fit_ok)
    texels = size * size
    albedo = torch.zeros(texels, 3, device=dev)
    albedo[table.index] = colour
    known_map = torch.zeros(texels, dtype=torch.bool, device=dev)
    known_map[table.index] = known
    known_map = known_map.view(size, size)
    albedo = bake.fill(albedo.view(size, size, 3), known_map, iterations=FILL_ITERATIONS).clamp(0, 1)
    island = n_texels
    known_count = int(known.sum())
    view_count = int((inliers > 0).sum())
    del colour, fit_colour

    # normal: the detailed surface over the body, micro detail laid on it
    feed.step(f"normal:{tile}", f"{label}: normal", 0, 1)
    du, dv = bake.uv_tangents(verts, faces_t, uv_t, faces_t)
    base = torch.zeros(texels, 3, device=dev)
    base[:, 2] = 1.0
    close = torch.zeros(texels, 3, device=dev)
    close[:, 2] = 1.0
    for start in range(0, n_texels, bake.CHUNK):
        end = min(start + bake.CHUNK, n_texels)
        ns = bake.texel_attribute(table, smooth_n, faces_t, start, end)
        tu = bake.texel_attribute(table, du, faces_t, start, end)
        tv = bake.texel_attribute(table, dv, faces_t, start, end)
        nd_chunk = nd[start:end].float()
        rows = table.index[start:end]
        base[rows] = bake.tangent_space(nd_chunk, ns, tu, tv)
        if best is not None:
            close[rows] = bake.tangent_space(best.values[start:end].float(), nd_chunk, tu, tv)
    base = base.view(size, size, 3)
    micro_share = 0.0
    if best is not None:
        seen_map = torch.zeros(texels, dtype=torch.bool, device=dev)
        seen_map[table.index] = best.seen
        seen_map = seen_map.view(size, size)
        micro_share = float(best.seen.sum()) / max(n_texels, 1)
        radius = max(1, int(round(HIGHPASS_MM / tmm)))
        close = bake.highpass(bake.fill(close.view(size, size, 3), seen_map, iterations=NORMAL_FILL_ITERATIONS), radius)
        alpha = seen_map.float()[None, None]
        alpha = F.avg_pool2d(F.pad(alpha, (FEATHER_TEXELS,) * 4, mode="replicate"), 2 * FEATHER_TEXELS + 1, stride=1)[0, 0]
        pores = _pore_normals(table, verts, faces_t, size, tmm, (alpha < 1.0).view(-1)[table.index], dev, feed, label, tile)
        mixed = F.normalize(alpha[..., None] * close + (1 - alpha[..., None]) * pores, dim=-1)
        normal = bake.reoriented(base, mixed)
        del close, pores, mixed, best
    else:
        normal = base
    normal = bake.fill(normal, covered, iterations=NORMAL_FILL_ITERATIONS)
    normal = bake.encode_normals(F.normalize(normal, dim=-1))

    # displacement
    feed.step(f"maps:{tile}", f"{label}: displacement, roughness, subsurface", 0, 1)
    height = torch.zeros(texels, 1, device=dev)
    height[table.index, 0] = disp
    height = bake.fill(height.view(size, size, 1), covered, iterations=NORMAL_FILL_ITERATIONS)[..., 0]
    scale = displacement_scale(disp.cpu().numpy())
    displacement = encode_displacement(height.cpu().numpy(), scale)

    roughness = bake.roughness_map(albedo, known_map)
    strength = bake.subsurface_map(albedo)
    scatter = torch.tensor(SCATTER, device=dev)[None, None] * strength[..., None]

    def u8(t):
        return (t.clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)

    albedo_u8 = u8(albedo)
    _save(job.output(f"albedo_{tile}.png"), albedo_u8)
    _save(job.output(f"normal_{tile}.png"), u8(normal))
    _save(job.output(f"displacement_{tile}.png"), displacement)
    _save(job.output(f"roughness_{tile}.png"), u8(roughness))
    _save(job.output(f"subsurface_{tile}.png"), u8(scatter))
    feed.step(f"maps:{tile}", f"{label}: written", 1, 1)

    from PIL import Image
    preview = np.asarray(Image.fromarray(albedo_u8).resize((PREVIEW, PREVIEW), Image.Resampling.BOX))
    report = {
        "faces": int(len(mine)),
        "texels": island,
        "texelMm": round(tmm, 4),
        "coverage": round(known_count / max(island, 1), 5),
        "viewCoverage": round(view_count / max(island, 1), 5),
        "microCoverage": round(micro_share, 5),
        "displacementScaleMm": scale,
        "displacementRangeMm": [round(float(disp.min()), 4), round(float(disp.max()), 4)] if n_texels else [0.0, 0.0],
    }
    return {"report": report, "preview": preview, "island": island, "known": known_count}


def _pore_normals(table, verts, faces_t, size, tmm, need, dev, feed, label, tile):
    """(size, size, 3) tangent-space normals of the procedural pores, at the texels `need` (N,) marks; flat elsewhere."""
    import torch

    from anatomy.gpu import bake

    cell = max(PORE_CELL_MM, 4.0 * tmm)
    height = torch.zeros(size * size, device=dev)
    rows = torch.nonzero(need).squeeze(1)
    total = int(rows.numel())
    feed.step(f"pores:{tile}", f"{label}: procedural pores", 0, max(total, 1))
    for start in range(0, total, CAST_CHUNK):
        pick = rows[start:start + CAST_CHUNK]
        tri = faces_t.long()[table.face[pick]]
        p = (verts[tri] * table.bary[pick][..., None]).sum(1) * 1000.0
        h = pore_height(p.cpu().numpy(), cell)
        height[table.index[pick]] = torch.as_tensor(h, device=dev)
        feed.step(f"pores:{tile}", f"{label}: procedural pores", min(start + CAST_CHUNK, total), max(total, 1))
    return bake.height_normals(height.view(size, size), tmm, PORE_GAIN)
