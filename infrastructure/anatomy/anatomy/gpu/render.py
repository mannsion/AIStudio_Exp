"""A mesh seen from an engine camera (`CameraSpec`, gpu/camera.py): per pixel centre whether the body is there, its planar depth and
its normal in OpenGL camera space, and the guide passes drawn from that (`render_views` and every op that needs a guide).

`Renderer(vertices, faces)` draws with nvdiffrast (gpu/raster.py) at the camera's exact intrinsics when CUDA and nvdiffrast are
there, else with Open3D's Embree ray caster through the same pixel centres; both sample each pixel at its centre, so they agree
but for the odd edge pixel. Shading normals are per triangle corner: the area-weighted normals of the faces around the corner's
position (welded across split vertices) that turn less than `CREASE_DEG` from the corner's own face, so a smooth body shades
smooth and a hard edge stays a crease. A normal is turned to face the camera (the side a viewer sees).

The passes (each an image array for `raycast.png_bytes`):
- `clay`: a light matte grey body (Lambert from a light just above left of the camera, plus ambient) on flat mid grey 0.5, RGB;
- `depth`: planar depth in whole millimetres, 16 bits, background 65535;
- `control_depth`: inverse depth normalised over the body's own range with 5 % headroom, near white, background 0, 8 bits;
- `normal`: OpenGL camera space (+x right, +y up, +z toward the camera) as (n + 1) / 2, RGB, background (0.5, 0.5, 1);
- `mask`: 8 bits, 255 the body;
- `lines`: black lines on white, 8 bits: the silhouette and depth jumps (occluding contour) and normal jumps (creases), about
  2 px wide and softened by a 1-2-1 blur (the mold rig's lines, inverted);
- `color`: the body in the colours of the pictures it was seen in (`painted`: each pixel's surface point projected into the
  `PAINT_SOURCES` pictures whose cameras look most nearly the same way, kept where that picture's own depth says it sees the point
  and the surface faces it, taken from the one it faces most squarely; a point no picture sees takes its nearest painted
  neighbour's colour) on the clay's mid grey, RGB. A view model given a coarse render of the person to turn toward expects one in
  her colours (QI 2.1 AnyAngle was trained on renders of splats made from the pictures): grey clay made her come out bald.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from anatomy.gpu.camera import focal_px, to_camera, to_world

PASSES = ("clay", "depth", "control_depth", "normal", "mask", "lines", "color")
NEAR = 0.01   # metres; raster.py's clip planes
FAR = 100.0
CREASE_DEG = 45.0
DEPTH_BACKGROUND = 65535
CLAY_BACKGROUND = 0.5
CLAY_AMBIENT = 0.18
CLAY_DIFFUSE = 0.72
CLAY_LIGHT = (-0.25, 0.3)          # camera-space x, y added to the direction toward the camera: the light's offset
CONTROL_HEADROOM = 0.05            # of the body's inverse-depth range, each side
LINE_DEPTH_JUMP = 0.02             # of the body's depth range: a neighbour this much nearer or farther is a contour
LINE_CREASE = 0.18                 # 1 - cos of the angle between neighbouring normals (about 35 degrees)
PAIR_CHUNK = 4_000_000
PAINT_SOURCES = 4                  # the pictures a painted pixel may come from: those whose cameras look most nearly the same way
PAINT_MIN_FACING = 0.2             # a picture paints a point only where the surface faces its camera at least this much (cosine)
PAINT_DEPTH_TOL = 0.01             # metres, plus PAINT_DEPTH_SHARE of the depth: how near the picture's own depth a seen point is
PAINT_DEPTH_SHARE = 0.01


@dataclass
class Frame:
    """One camera's view: `hit` (H, W) bool, planar `depth` (H, W) metres (NaN off the body), unit `normal` (H, W, 3) in OpenGL
    camera space facing the camera (zero off the body) and `ray` (H, W, 3) each pixel centre's camera-space direction (z = -1)."""
    camera: Mapping[str, Any]
    hit: np.ndarray
    depth: np.ndarray
    normal: np.ndarray
    ray: np.ndarray


def corner_normals(vertices: np.ndarray, faces: np.ndarray, crease_deg: float = CREASE_DEG) -> np.ndarray:
    """(F * 3, 3) unit shading normals, corner k of face f at row 3 f + k (see the module docstring)."""
    V = np.asarray(vertices, np.float64).reshape(-1, 3)
    F = np.asarray(faces, np.int64).reshape(-1, 3)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    length = np.linalg.norm(fn, axis=1, keepdims=True)
    unit = np.divide(fn, length, out=np.zeros_like(fn), where=length > 0)
    diagonal = float(np.linalg.norm(V.max(0) - V.min(0))) if len(V) else 0.0
    tolerance = max(diagonal * 1e-6, 1e-12)
    _, group = np.unique(np.round(V / tolerance).astype(np.int64), axis=0, return_inverse=True)
    corner_group = group.reshape(-1)[F].reshape(-1)
    count = len(corner_group)
    order = np.argsort(corner_group, kind="stable")
    sizes = np.bincount(corner_group)
    starts = np.cumsum(sizes) - sizes
    sorted_group = corner_group[order]
    partners = sizes[sorted_group]                   # pairs each sorted corner makes
    ends = np.cumsum(partners)
    cosine = math.cos(math.radians(crease_deg))
    out = np.zeros((count, 3))
    lo = 0
    while lo < count:
        before = int(ends[lo - 1]) if lo else 0
        hi = max(int(np.searchsorted(ends, before + PAIR_CHUNK, side="right")), lo + 1)
        n = partners[lo:hi]
        rep = np.repeat(np.arange(lo, hi), n)
        within = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        corner = order[rep]
        partner = order[starts[sorted_group[rep]] + within]
        fc, fp = corner // 3, partner // 3
        keep = np.einsum("ij,ij->i", unit[fc], unit[fp]) >= cosine
        for k in range(3):
            out[:, k] += np.bincount(corner[keep], weights=fn[fp[keep], k], minlength=count)
        lo = hi
    norm = np.linalg.norm(out, axis=1, keepdims=True)
    own = np.repeat(unit, 3, axis=0)
    return np.where(norm > 1e-20, out / np.maximum(norm, 1e-20), own)


def pixel_rays(camera: Mapping[str, Any]) -> np.ndarray:
    """(H, W, 3) camera-space (OpenGL) directions through each pixel centre, z = -1."""
    w, h = int(camera["width"]), int(camera["height"])
    f = focal_px(camera)
    j, i = np.mgrid[0:h, 0:w].astype(np.float64)
    return np.stack([(i + 0.5 - 0.5 * w) / f, -(j + 0.5 - 0.5 * h) / f, -np.ones((h, w))], axis=-1)


def gpu_available() -> bool:
    """CUDA through the worker's device choice (gpu/device.py) with nvdiffrast importable."""
    try:
        import torch
        import nvdiffrast.torch  # noqa: F401
    except ImportError:
        return False
    try:
        from anatomy.gpu.device import device
    except ImportError:
        return bool(torch.cuda.is_available())
    return torch.device(device()).type == "cuda"


class Renderer:
    """Draws one mesh (world metres) from any number of cameras; `backend` is "cuda" or "cpu" (None: CUDA when available)."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, backend: str | None = None):
        self.vertices = np.ascontiguousarray(vertices, np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(faces, np.int64).reshape(-1, 3)
        if not len(self.faces):
            raise ValueError("The mesh has no triangles to draw.")
        self.backend = backend or ("cuda" if gpu_available() else "cpu")
        if self.backend not in ("cuda", "cpu"):
            raise ValueError(f"There is no render backend {self.backend!r}; backends are cuda and cpu.")
        self.normals = corner_normals(self.vertices, self.faces)
        self._gpu: dict[str, Any] | None = None
        self._scene: Any = None

    @property
    def label(self) -> str:
        return "CUDA (nvdiffrast)" if self.backend == "cuda" else "the CPU (Open3D ray caster)"

    def draw(self, camera: Mapping[str, Any]) -> Frame:
        hit, depth, normal = (self._draw_cuda if self.backend == "cuda" else self._draw_cpu)(camera)
        ray = pixel_rays(camera)
        hit = hit & np.isfinite(depth) & (depth >= NEAR) & (depth <= FAR)
        length = np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 1e-12)
        away = np.einsum("hwc,hwc->hw", normal, ray) > 0
        normal = np.where(away[..., None], -normal, normal)
        return Frame(camera, hit, np.where(hit, depth, np.nan), np.where(hit[..., None], normal, 0.0), ray)

    def _draw_cuda(self, camera):
        import torch

        from anatomy.gpu.camera import raster_points
        from anatomy.gpu.raster import Rasterizer

        if self._gpu is None:
            dev = torch.device("cuda")
            self._gpu = {
                "device": dev,
                "rasterizer": Rasterizer(dev),
                "vertices": torch.as_tensor(self.vertices, dtype=torch.float32, device=dev),
                "faces": torch.as_tensor(self.faces, dtype=torch.int32, device=dev),
                "corners": torch.arange(len(self.faces) * 3, dtype=torch.int32, device=dev).reshape(-1, 3),
            }
        g = self._gpu
        w, h = int(camera["width"]), int(camera["height"])
        rotation = to_camera(camera)[:3, :3]
        with torch.no_grad():
            points = raster_points(camera, g["vertices"])
            raster = g["rasterizer"].perspective(points[None], g["faces"], focal_px(camera), w, h)
            z = Rasterizer.interpolate(points[None, :, 2:3].contiguous(), raster, g["faces"])[0, ..., 0]
            normals = torch.as_tensor(self.normals @ rotation.T, dtype=torch.float32, device=g["device"])
            n = Rasterizer.interpolate(normals[None], raster, g["corners"])[0]
            covered = raster.covered[0]
        return covered.cpu().numpy(), z.double().cpu().numpy(), n.double().cpu().numpy()

    def _draw_cpu(self, camera):
        import open3d as o3d

        if self._scene is None:
            self._scene = o3d.t.geometry.RaycastingScene()
            self._scene.add_triangles(o3d.core.Tensor(self.vertices.astype(np.float32)),
                                      o3d.core.Tensor(self.faces.astype(np.uint32)))
        w, h = int(camera["width"]), int(camera["height"])
        c2w = to_world(camera)
        ray = pixel_rays(camera).reshape(-1, 3)
        direction = ray @ c2w[:3, :3].T
        length = np.linalg.norm(direction, axis=1, keepdims=True)
        origins = np.broadcast_to(c2w[:3, 3], direction.shape)
        rays = np.concatenate([origins, direction / length], axis=1).astype(np.float32)
        answer = self._scene.cast_rays(o3d.core.Tensor(rays))
        t = answer["t_hit"].numpy().astype(np.float64)
        ids = answer["primitive_ids"].numpy().astype(np.int64)
        uv = answer["primitive_uvs"].numpy().astype(np.float64)
        hit = np.isfinite(t) & (ids >= 0) & (ids < len(self.faces))
        # the unit ray's distance over the camera-space ray's length (its z is -1) is the planar depth
        depth = np.where(hit, t / length[:, 0], np.nan)
        rotation = to_camera(camera)[:3, :3]
        corners = (self.normals @ rotation.T).reshape(-1, 3, 3)
        normal = np.zeros((h * w, 3))
        k = ids[hit]
        u, v = uv[hit, 0:1], uv[hit, 1:2]
        normal[hit] = (1.0 - u - v) * corners[k, 0] + u * corners[k, 1] + v * corners[k, 2]
        return hit.reshape(h, w), depth.reshape(h, w), normal.reshape(h, w, 3)


def clay(frame: Frame) -> np.ndarray:
    ray = frame.ray / np.linalg.norm(frame.ray, axis=-1, keepdims=True)
    light = -ray + np.array([CLAY_LIGHT[0], CLAY_LIGHT[1], 0.0])
    light /= np.linalg.norm(light, axis=-1, keepdims=True)
    lambert = np.clip(np.einsum("hwc,hwc->hw", frame.normal, light), 0.0, None)
    shade = np.where(frame.hit, CLAY_AMBIENT + CLAY_DIFFUSE * lambert, CLAY_BACKGROUND)
    grey = np.clip(np.rint(shade * 255.0), 0, 255).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=-1)


def depth_mm(frame: Frame) -> np.ndarray:
    mm = np.rint(np.nan_to_num(frame.depth, nan=0.0) * 1000.0)
    return np.where(frame.hit, np.clip(mm, 0, DEPTH_BACKGROUND - 1), DEPTH_BACKGROUND).astype(np.uint16)


def control_depth(frame: Frame) -> np.ndarray:
    if not frame.hit.any():
        return np.zeros(frame.hit.shape, np.uint8)
    inverse = np.where(frame.hit, 1.0 / np.where(frame.hit, frame.depth, 1.0), 0.0)
    lo, hi = float(inverse[frame.hit].min()), float(inverse[frame.hit].max())
    margin = max((hi - lo) * CONTROL_HEADROOM, 1e-9)
    lo, hi = lo - margin, hi + margin
    value = 255.0 * (inverse - lo) / (hi - lo)
    return np.where(frame.hit, np.clip(np.rint(value), 1, 255), 0).astype(np.uint8)


def normal_rgb(frame: Frame) -> np.ndarray:
    encoded = np.where(frame.hit[..., None], (frame.normal + 1.0) / 2.0, np.array([0.5, 0.5, 1.0]))
    return np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)


def mask(frame: Frame) -> np.ndarray:
    return np.where(frame.hit, 255, 0).astype(np.uint8)


def lines(frame: Frame) -> np.ndarray:
    covered = frame.hit
    if not covered.any():
        return np.full(covered.shape, 255, np.uint8)
    millimetres = np.where(covered, frame.depth * 1000.0, 0.0)
    span = float(millimetres[covered].max() - millimetres[covered].min())
    threshold = max(span * LINE_DEPTH_JUMP, 1.0)
    n = frame.normal
    edges = np.zeros(covered.shape, bool)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        pair = covered[a] & covered[b]
        contour = pair & ((np.abs(millimetres[a] - millimetres[b]) > threshold)
                          | ((1.0 - np.einsum("hwc,hwc->hw", n[a], n[b])) > LINE_CREASE))
        outline = covered[a] != covered[b]
        edges[a] |= contour | outline
        edges[b] |= contour | outline
    padded = np.pad(edges.astype(np.float64), 1, mode="edge")
    soft = (padded[:-2, 1:-1] + 2 * padded[1:-1, 1:-1] + padded[2:, 1:-1]) / 4.0
    padded = np.pad(soft, 1, mode="edge")
    soft = (padded[1:-1, :-2] + 2 * padded[1:-1, 1:-1] + padded[1:-1, 2:]) / 4.0
    return (255 - np.clip(np.rint(soft * 255.0 * 1.6), 0, 255)).astype(np.uint8)


DRAW = {"clay": clay, "depth": depth_mm, "control_depth": control_depth, "normal": normal_rgb, "mask": mask, "lines": lines}


@dataclass
class Source:
    """A picture the body was seen in: its camera, its pixels (H, W, 3) uint8 and the body's planar depth from that camera (H, W),
    NaN where the body is not."""
    camera: Mapping[str, Any]
    image: np.ndarray
    depth: np.ndarray


def _bilinear(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The image's colour at continuous pixel coordinates (pixel centres at half-integers), clamped to the edge, as floats."""
    h, w = image.shape[:2]
    x = np.clip(uv[:, 0] - 0.5, 0.0, w - 1.0)
    y = np.clip(uv[:, 1] - 0.5, 0.0, h - 1.0)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    img = image.astype(np.float64)
    top = img[y0, x0] * (1.0 - fx) + img[y0, x1] * fx
    bottom = img[y1, x0] * (1.0 - fx) + img[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def painted(frame: Frame, sources: list[Source], top: int = PAINT_SOURCES) -> np.ndarray:
    """The `color` pass (see the module docstring); with no source it is the clay."""
    from anatomy.gpu.camera import project

    hit = frame.hit
    if not sources or not hit.any():
        return clay(frame)
    c2w = to_world(frame.camera)
    rotation, origin = c2w[:3, :3], c2w[:3, 3]
    rows, cols = np.nonzero(hit)
    # the ray has z = -1, so the ray times the planar depth is the camera-space point
    world = (frame.ray[rows, cols] * frame.depth[rows, cols][:, None]) @ rotation.T + origin
    normal = frame.normal[rows, cols] @ rotation.T
    forward = -rotation[:, 2]
    ranked = sorted(sources, key=lambda one: -float(np.dot(forward, -to_world(one.camera)[:3, 2])))[:max(1, top)]
    best = np.full(len(world), -np.inf)
    colour = np.zeros((len(world), 3))
    for source in ranked:
        uv, z = project(source.camera, world)
        h, w = source.depth.shape
        col, row = np.floor(uv[:, 0]).astype(np.int64), np.floor(uv[:, 1]).astype(np.int64)
        inside = (z > 0) & (col >= 0) & (row >= 0) & (col < w) & (row < h)
        seen_depth = np.full(len(world), np.nan)
        seen_depth[inside] = source.depth[row[inside], col[inside]]
        visible = inside & np.isfinite(seen_depth) & (np.abs(seen_depth - z) < PAINT_DEPTH_TOL + PAINT_DEPTH_SHARE * np.abs(z))
        eye = to_world(source.camera)[:3, 3]
        toward = eye - world
        toward /= np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-12)
        facing = np.einsum("ij,ij->i", normal, toward)
        score = np.where(visible & (facing > PAINT_MIN_FACING), facing, -np.inf)
        better = score > best
        if better.any():
            colour[better] = _bilinear(source.image, uv[better])
            best[better] = score[better]
    done = np.isfinite(best)
    if not done.any():
        return clay(frame)
    image = np.zeros(hit.shape + (3,))
    known = np.zeros(hit.shape, bool)
    image[rows[done], cols[done]] = colour[done]
    known[rows[done], cols[done]] = True
    if (~done).any():
        from scipy import ndimage

        _, (near_r, near_c) = ndimage.distance_transform_edt(~known, return_indices=True)
        miss_r, miss_c = rows[~done], cols[~done]
        image[miss_r, miss_c] = image[near_r[miss_r, miss_c], near_c[miss_r, miss_c]]
    out = np.full(hit.shape + (3,), int(round(CLAY_BACKGROUND * 255.0)), np.uint8)
    out[hit] = np.clip(np.rint(image[hit]), 0, 255).astype(np.uint8)
    return out


def draw_pass(frame: Frame, kind: str, sources: list[Source] | None = None) -> np.ndarray:
    """One pass of a frame as an image array (uint8, or uint16 for `depth`); `color` paints from `sources`."""
    if kind == "color":
        return painted(frame, sources or [])
    if kind not in DRAW:
        raise ValueError(f"There is no render pass {kind!r}; passes are {', '.join(PASSES)}.")
    return DRAW[kind](frame)
