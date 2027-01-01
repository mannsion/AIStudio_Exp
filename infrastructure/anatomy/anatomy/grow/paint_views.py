"""The drawn views of a character as the paint stage reads them: their cameras, their mattes and their small 2D alignment.

`cameras.json` is a JSON list, one entry per view, in the generator's frame:

    [{"id": "view00", "file": "view00.png", "azimuthDeg": 0, "elevationDeg": 0, "fovDeg": 20,
      "distance": 3.1192049980163574, "width": 1024, "height": 1024}, ...]

- `id`: a unique name for the view (reported back in the metrics); `file`: the picture, one of the job's flat input names
  (PNG, RGB or RGBA, 8 or 16 bit).
- The generator's frame is the frame the views and the sculpt share (infrastructure/engines/common/view_cameras.py and the
  espalier GLB): +Y up, the subject's front toward +Z, +X the subject's left (the image's right in the front view), the subject
  centred on the origin and normalised so its longest side is about 1 unit (it fills 1/1.1 of the frame of a 20° camera at
  3.1192 units). This is Pixal3D's world (Z up, front -Y) turned by glTF's (x, y, z) -> (x, z, -y).
- Every camera looks at the origin. Its centre is `distance` × (sin a cos e, sin e, cos a cos e) with a = `azimuthDeg`,
  e = `elevationDeg`: azimuth 0 is the front (+Z), 90 the subject's left (+X), 180 the back, 270 the subject's right; positive
  elevation is above, looking down. Its up is world +Y as near as the view allows (the image's right is (cos a, 0, -sin a)),
  exactly view_cameras.camera_transform. The view file names of that rig (`view00_azim000.png` ... `view09_azim315_elev020.png`)
  are copied to flat names; the names do not matter here, the angles in cameras.json do.
- `fovDeg` is the horizontal field of view in degrees (Pixal3D's `camera_angle_x`); the principal point is the image centre,
  square pixels; pixel (i, j) is centred at (i + 1/2, j + 1/2), origin top-left.
- `width` / `height` are the picture's size the camera was made for. A picture of another size with the same aspect is read on
  the same camera (a uniform rescale); another aspect is refused.

`mold.json`'s `transform` (4 × 4, row-major, generator frame to character frame, a similarity: scale × rotation + translation)
places each camera in the character frame (metres): the eye is moved by the whole transform, the axes by its rotation only, the
field of view is unchanged, so a skin point projects exactly as the matching sculpt point projected in the generator's frame.
The cameras come out as `anatomy.gpu.camera` dicts (`toWorld`, `fovX`, `width`, `height`) and project with its `project`.

Matte: the picture's alpha when it has a real one; otherwise its plain background (the median of the four corners, black,
white or any flat colour) flooded in from the border within BG_TOLERANCE.

Alignment: the picture is not exactly the sculpt, so each view gets a small similarity in pixels, q = c + k (p - c) + d (c the
image centre, p where the character frame projects, q where to read the picture). `align` measures it from a reference
silhouette (the mold's from the same camera: the sculpt is what the picture shows) against the matte, robustly (see its
docstring), over |d| <= MAX_SHIFT_PX and |k - 1| <= MAX_SCALE, coarse then fine. grow_skeleton measures it once and writes it
to landmarks.json (`views: {id: {shiftPx: [dx, dy], scale, head: {shiftPx, scale}}}`, `head` the same fit kept to the
silhouette above the shoulders) so the keypoints, the skin's face and the paint all read the pictures through the same
alignment; `shared_alignment` and `shared_head_alignment` read it back.

Hair: `hair_matte` finds the pixels of a picture that show hair (hair-coloured pieces touching where the hair solid stands in
front of the skin), so no skin behind the hair takes its colour.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy import ndimage

from anatomy.gpu import camera as cam

BG_TOLERANCE = 0.09          # largest channel difference from the corner colour that is still background (0..1)
MAX_SHIFT_PX = 8.0           # per 1024 px of picture width
MAX_SCALE = 0.04
CONTOUR_CAP_PX = 12.0        # the reported contour distances are truncated here
FIT_CAP_PX = 2.0             # while searching, a contour point counts at most this far (per 1024 px): parts posed otherwise do not pull
THIN_PX = 6.0                # contour on parts thinner than twice this (per 1024 px) never drives an alignment
HAIR_SHARE = 0.3             # a hair-coloured piece of a picture is hair when this share of it lies where the hair solid shows
FIELDS = ("id", "file", "azimuthDeg", "elevationDeg", "fovDeg", "distance", "width", "height")


@dataclass(frozen=True)
class ViewSpec:
    id: str
    file: str
    azimuth_deg: float
    elevation_deg: float
    fov_deg: float
    distance: float
    width: int
    height: int


def read_cameras(path: Path) -> list[ViewSpec]:
    """cameras.json (the module docstring's schema), checked."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or not data:
        raise ValueError("cameras.json must be a non-empty list of views.")
    out: list[ViewSpec] = []
    for k, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"cameras.json entry {k} is not an object.")
        missing = [f for f in FIELDS if f not in row]
        if missing:
            raise ValueError(f"cameras.json entry {k} has no {', '.join(missing)}.")
        spec = ViewSpec(str(row["id"]), str(row["file"]), float(row["azimuthDeg"]), float(row["elevationDeg"]),
                        float(row["fovDeg"]), float(row["distance"]), int(row["width"]), int(row["height"]))
        if not 0.0 < spec.fov_deg < 179.0:
            raise ValueError(f"View {spec.id}: fovDeg {spec.fov_deg} is outside (0, 179).")
        if not spec.distance > 0.0 or spec.width <= 0 or spec.height <= 0:
            raise ValueError(f"View {spec.id}: distance, width and height must be positive.")
        if not -89.0 <= spec.elevation_deg <= 89.0:
            raise ValueError(f"View {spec.id}: elevationDeg {spec.elevation_deg} is outside [-89, 89].")
        out.append(spec)
    ids = [v.id for v in out]
    if len(set(ids)) != len(ids):
        raise ValueError("cameras.json has two views with the same id.")
    return out


def generator_to_world(spec: ViewSpec) -> np.ndarray:
    """The view's camera-to-world matrix in the generator's frame (OpenGL: columns right, up, back; it looks down -Z)."""
    a, e = math.radians(spec.azimuth_deg), math.radians(spec.elevation_deg)
    sa, ca, se, ce = math.sin(a), math.cos(a), math.sin(e), math.cos(e)
    m = np.eye(4)
    m[:3, 0] = (ca, 0.0, -sa)
    m[:3, 1] = (-sa * se, ce, -ca * se)
    m[:3, 2] = (sa * ce, se, ca * ce)
    m[:3, 3] = spec.distance * np.array([sa * ce, se, ca * ce])
    return m


def similarity(transform: Any) -> tuple[float, np.ndarray, np.ndarray]:
    """(scale, rotation, translation) of a 4 × 4 generator-to-character similarity (row-major, nested or flat)."""
    m = np.asarray(transform, np.float64).reshape(4, 4)
    if not np.all(np.isfinite(m)) or not np.allclose(m[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError("mold.json's transform is not a finite affine 4 x 4 matrix.")
    linear = m[:3, :3]
    det = float(np.linalg.det(linear))
    if det <= 0:
        raise ValueError("mold.json's transform mirrors or collapses the frame.")
    scale = det ** (1.0 / 3.0)
    rotation = linear / scale
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError("mold.json's transform is not a similarity (scale, rotation, translation).")
    return scale, rotation, m[:3, 3].copy()


def mold_transform(mold: dict[str, Any]) -> np.ndarray:
    """The generator-to-character 4 × 4 from mold.json (`transform`)."""
    if "transform" not in mold:
        raise ValueError("mold.json has no transform from the generator's frame.")
    return np.asarray(mold["transform"], np.float64).reshape(4, 4)


def character_camera(spec: ViewSpec, transform: np.ndarray, width: int, height: int) -> dict[str, Any]:
    """The view's camera in the character frame as an anatomy.gpu.camera dict, for a picture of `width` × `height`."""
    if abs(width * spec.height - height * spec.width) > max(width, height) * 0.002 * spec.height:
        raise ValueError(f"View {spec.id}: the picture is {width} x {height}, the camera is {spec.width} x {spec.height} "
                         "(another aspect).")
    scale, rotation, translation = similarity(transform)
    gen = generator_to_world(spec)
    world = np.eye(4)
    world[:3, :3] = rotation @ gen[:3, :3]
    world[:3, 3] = scale * (rotation @ gen[:3, 3]) + translation
    return {"id": spec.id, "toWorld": world.reshape(-1).tolist(), "fovX": math.radians(spec.fov_deg),
            "width": int(width), "height": int(height)}


def pixel_rays(camera: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(H*W, 6) float32 rays through every pixel centre (origin, unit direction) and (H*W,) the cosine of each ray to the view
    axis (depth along the axis = hit distance × that cosine)."""
    w, h = int(camera["width"]), int(camera["height"])
    f = cam.focal_px(camera)
    world = cam.to_world(camera)
    i, j = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    local = np.stack([(i - 0.5 * w) / f, -(j - 0.5 * h) / f, -np.ones_like(i)], axis=-1).reshape(-1, 3)
    norm = np.linalg.norm(local, axis=1)
    direction = (local / norm[:, None]) @ world[:3, :3].T
    rays = np.empty((len(direction), 6), np.float32)
    rays[:, :3] = world[:3, 3]
    rays[:, 3:] = direction
    return rays, (1.0 / norm)


def depth_map(scene, camera: dict[str, Any], rays: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(H, W) depth along the view axis of the first hit (inf where nothing) and (H, W) the hit triangle (-1 where nothing).
    `rays`: the camera's `pixel_rays`, when several scenes are cast from it."""
    import open3d as o3d

    rays, cosine = pixel_rays(camera) if rays is None else rays
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    t = hit["t_hit"].numpy().astype(np.float64)
    tri = hit["primitive_ids"].numpy().astype(np.int64)
    ok = np.isfinite(t)
    depth = np.where(ok, t * cosine, np.inf)
    tri = np.where(ok, tri, -1)
    h, w = int(camera["height"]), int(camera["width"])
    return depth.reshape(h, w), tri.reshape(h, w)


def read_picture(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """(H, W, 3) float32 RGB in 0..1 and (H, W) float32 alpha, or None when the picture has no real alpha."""
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        mode = image.mode
        if mode in ("I;16", "I;16B", "I"):
            arr = np.asarray(image, np.float64) / 65535.0
            rgb = np.repeat(arr[..., None], 3, axis=2)
            return rgb.astype(np.float32), None
        has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in image.info)
        rgba = np.asarray(image.convert("RGBA"), np.float32) / 255.0
    alpha = rgba[..., 3] if has_alpha and float(rgba[..., 3].min()) < 0.98 else None
    return rgba[..., :3].copy(), alpha


def matte(rgb: np.ndarray, alpha: np.ndarray | None) -> tuple[np.ndarray, str, list[float]]:
    """(H, W) bool foreground, how it was found ("alpha" or "background") and the background colour (0..1)."""
    if alpha is not None:
        return alpha >= 0.5, "alpha", [0.0, 0.0, 0.0]
    h, w = rgb.shape[:2]
    p = max(2, min(h, w) // 64)
    corners = np.concatenate([rgb[:p, :p].reshape(-1, 3), rgb[:p, -p:].reshape(-1, 3), rgb[-p:, :p].reshape(-1, 3),
                              rgb[-p:, -p:].reshape(-1, 3)])
    background = np.median(corners, axis=0)
    near = np.abs(rgb - background[None, None]).max(axis=2) <= BG_TOLERANCE
    labels, _ = ndimage.label(near)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border > 0]
    bg = np.isin(labels, border)
    fg = ~bg
    # A pixel or two of the background's colour bleeding into the edge is not the subject.
    fg = ndimage.binary_opening(fg, iterations=1)
    return fg, "background", [float(c) for c in background]


def contour(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def silhouette(V: np.ndarray, F: np.ndarray, camera: dict[str, Any]) -> np.ndarray:
    """(H, W) bool: where the mesh (character frame) covers the camera's pixels (ray cast)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
    return np.isfinite(depth_map(scene, camera)[0])


def core_contour(reference: np.ndarray, keep: np.ndarray | None = None) -> np.ndarray:
    """(n, 2) pixel centres of the reference's contour that may drive an alignment: not on a thin part (fingers, toes, a strand:
    whatever an opening of radius THIN_PX removes) and, given `keep`, inside it (a caller's mask of trusted parts)."""
    h, w = reference.shape
    radius = max(1, int(round(THIN_PX * w / 1024.0)))
    disk = np.hypot(*np.mgrid[-radius:radius + 1, -radius:radius + 1]) <= radius
    thick = ndimage.binary_opening(reference, structure=disk)
    edge = contour(reference) & ndimage.binary_dilation(thick, iterations=2)
    if keep is not None:
        edge &= keep
    return np.argwhere(edge)[:, ::-1].astype(np.float64) + 0.5


def align(reference: np.ndarray, picture: np.ndarray, keep: np.ndarray | None = None) -> dict[str, float]:
    """The similarity q = c + k (p - c) + d taking a reference silhouette (where geometry projects through the view's own camera:
    the mold's, or the skin's) onto the picture's matte: {dx, dy, scale, before, after} in pixels of the picture.

    Robust by construction: only the reference's core contour counts (`core_contour`: no fingers or strands, and only inside
    `keep` when given), and each point's distance to the picture's contour is capped at FIT_CAP_PX while searching, so a part
    whose pose differs (an arm drawn higher, a bun) costs the same at every candidate and the trunk, legs and head decide.
    `before` / `after` are the mean distances capped at CONTOUR_CAP_PX, measured on the same points. Shared with grow_skeleton,
    which measures it once per view against the mold and writes it to landmarks.json for every later stage."""
    h, w = reference.shape
    unit = w / 1024.0
    ref_pts = core_contour(reference, keep)
    pic_edges = contour(picture)
    if len(ref_pts) < 16 or not pic_edges.any():
        return {"dx": 0.0, "dy": 0.0, "scale": 1.0, "before": float("nan"), "after": float("nan")}
    dist = ndimage.distance_transform_edt(~pic_edges)
    if len(ref_pts) > 8000:
        ref_pts = ref_pts[np.random.default_rng(0).choice(len(ref_pts), 8000, replace=False)]
    centre = np.array([0.5 * w, 0.5 * h])

    def cost(k: np.ndarray, d: np.ndarray, cap: float) -> np.ndarray:
        # k (n,), d (n, 2) -> (n,) mean capped distance of the moved reference contour to the picture's contour
        q = centre + k[:, None, None] * (ref_pts[None] - centre) + d[:, None, :]
        i = np.clip(q[..., 0].astype(np.int64), 0, w - 1)
        j = np.clip(q[..., 1].astype(np.int64), 0, h - 1)
        inside = (q[..., 0] >= 0) & (q[..., 0] < w) & (q[..., 1] >= 0) & (q[..., 1] < h)
        return np.where(inside, np.minimum(dist[j, i], cap), cap).mean(axis=1)

    shift = MAX_SHIFT_PX * unit
    fit_cap = FIT_CAP_PX * unit
    best_k, best_d = 1.0, np.zeros(2)
    for step_d, step_k, span_d, span_k in ((1.0 * unit, 0.005, shift, MAX_SCALE), (0.25 * unit, 0.00125, 1.0 * unit, 0.005)):
        ds = np.arange(-span_d, span_d + 1e-9, step_d)
        ks = np.arange(-span_k, span_k + 1e-9, step_k)
        K, X, Y = np.meshgrid(ks + best_k, ds + best_d[0], ds + best_d[1], indexing="ij")
        K, X, Y = K.ravel(), X.ravel(), Y.ravel()
        ok = (np.abs(K - 1) <= MAX_SCALE + 1e-9) & (np.abs(X) <= shift + 1e-9) & (np.abs(Y) <= shift + 1e-9)
        K, X, Y = K[ok], X[ok], Y[ok]
        costs = np.concatenate([cost(K[s:s + 128], np.stack([X[s:s + 128], Y[s:s + 128]], 1), fit_cap)
                                for s in range(0, len(K), 128)])
        # ties (a flat optimum) go to the smallest move
        move = np.hypot(X, Y) / unit + 100.0 * np.abs(K - 1.0)
        b = int(np.lexsort((move, np.round(costs, 6)))[0])
        best_k, best_d = float(K[b]), np.array([X[b], Y[b]])
    cap = CONTOUR_CAP_PX * unit
    fit_before = float(cost(np.array([1.0]), np.zeros((1, 2)), fit_cap)[0])
    fit_after = float(cost(np.array([best_k]), best_d[None], fit_cap)[0])
    before = float(cost(np.array([1.0]), np.zeros((1, 2)), cap)[0])
    if fit_after >= fit_before:
        return {"dx": 0.0, "dy": 0.0, "scale": 1.0, "before": before / unit, "after": before / unit}
    after = float(cost(np.array([best_k]), best_d[None], cap)[0])
    return {"dx": float(best_d[0]), "dy": float(best_d[1]), "scale": best_k, "before": before / unit, "after": after / unit}


def polygon_mask(points: np.ndarray, width: int, height: int) -> np.ndarray:
    """(H, W) bool: the pixels inside the closed polygon (n, 2) in pixel coordinates (centres at half-integers)."""
    from skimage.draw import polygon

    p = np.asarray(points, np.float64) - 0.5
    mask = np.zeros((height, width), bool)
    rr, cc = polygon(p[:, 1], p[:, 0], shape=(height, width))
    mask[rr, cc] = True
    return mask


def shared_alignment(landmarks: dict[str, Any], view_id: str) -> dict[str, float] | None:
    """The view's alignment as grow_skeleton measured it (landmarks.json `views: {id: {shiftPx: [x, y], scale}}`), or None."""
    entry = (landmarks.get("views") or {}).get(view_id)
    if entry is None:
        return None
    shift = entry.get("shiftPx")
    scale = entry.get("scale", 1.0)
    if not (isinstance(shift, (list, tuple)) and len(shift) == 2 and all(isinstance(x, (int, float)) for x in shift)
            and isinstance(scale, (int, float)) and 0.5 < float(scale) < 2.0):
        raise ValueError(f"landmarks.json's alignment of view {view_id} is not {{shiftPx: [x, y], scale}}.")
    return {"dx": float(shift[0]), "dy": float(shift[1]), "scale": float(scale), "before": float("nan"), "after": float("nan")}


def shared_head_alignment(landmarks: dict[str, Any], view_id: str) -> dict[str, float] | None:
    """The view's head alignment (landmarks.json `views[id].head`: the same fit kept to the silhouette above the shoulders, as
    grow_skeleton measures it and grow_skin places the face by), or None."""
    entry = ((landmarks.get("views") or {}).get(view_id) or {}).get("head")
    if entry is None:
        return None
    shift = entry.get("shiftPx")
    scale = entry.get("scale", 1.0)
    if not (isinstance(shift, (list, tuple)) and len(shift) == 2 and all(isinstance(x, (int, float)) for x in shift)
            and isinstance(scale, (int, float)) and 0.5 < float(scale) < 2.0):
        raise ValueError(f"landmarks.json's head alignment of view {view_id} is not {{shiftPx: [x, y], scale}}.")
    return {"dx": float(shift[0]), "dy": float(shift[1]), "scale": float(scale), "before": float("nan"), "after": float("nan")}


def apply_alignment(pixels: np.ndarray, alignment: dict[str, float], width: int, height: int) -> np.ndarray:
    centre = np.array([0.5 * width, 0.5 * height])
    return centre + alignment["scale"] * (pixels - centre) + np.array([alignment["dx"], alignment["dy"]])


def bilinear(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Samples (H, W[, C]) at continuous pixel coordinates (n, 2) (centres at half-integers), clamped at the border."""
    h, w = image.shape[:2]
    x = np.clip(pixels[:, 0] - 0.5, 0, w - 1)
    y = np.clip(pixels[:, 1] - 0.5, 0, h - 1)
    x0 = np.minimum(x.astype(np.int64), w - 2) if w > 1 else np.zeros(len(x), np.int64)
    y0 = np.minimum(y.astype(np.int64), h - 2) if h > 1 else np.zeros(len(y), np.int64)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    if image.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
    top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def scatter_mask(mask: np.ndarray, mapping, width: int, height: int, grow: int = 1) -> np.ndarray:
    """(height, width) bool: the true pixels of `mask` (camera pixels) carried to the picture by `mapping` (pixel centres
    (n, 2) -> picture coordinates (n, 2)), grown by `grow` pixels so the carried pixels close up."""
    out = np.zeros((height, width), bool)
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return out
    q = mapping(np.stack([cols + 0.5, rows + 0.5], axis=1).astype(np.float64))
    i = np.clip(q[:, 0].astype(np.int64), 0, width - 1)
    j = np.clip(q[:, 1].astype(np.int64), 0, height - 1)
    out[j, i] = True
    return ndimage.binary_dilation(out, iterations=grow) if grow > 0 else out


def hair_matte(rgb: np.ndarray, fg: np.ndarray, seeds: np.ndarray, skin_lab: np.ndarray, hair_lab: np.ndarray,
               touch_px: float) -> np.ndarray:
    """(H, W) bool: the picture's pixels that show hair. A pixel is hair-like when its CIELAB colour lies nearer `hair_lab`
    than `skin_lab`; the hair is every connected piece of hair-like pixels (inside the matte) of which at least HAIR_SHARE lies
    within `touch_px` of `seeds` (where the hair solid stands in front of the skin, carried into the picture), together with
    the seeds themselves. A brow or a lash line is hair-like too, but a piece of its own that at most grazes the hair: it
    stays."""
    from anatomy.grow.paint import srgb_to_lab

    h, w = fg.shape
    if not seeds.any():
        return seeds
    reach = int(math.ceil(touch_px))
    rows, cols = np.nonzero(seeds)
    pad = max(4 * reach + 8, int(0.25 * max(h, w)))   # hair hangs past the solid: the pieces are looked for this far out
    r0, r1 = max(int(rows.min()) - pad, 0), min(int(rows.max()) + pad + 1, h)
    c0, c1 = max(int(cols.min()) - pad, 0), min(int(cols.max()) + pad + 1, w)
    lab = srgb_to_lab(rgb[r0:r1, c0:c1])
    like = (np.linalg.norm(lab - hair_lab, axis=-1) < np.linalg.norm(lab - skin_lab, axis=-1)) & fg[r0:r1, c0:c1]
    near = ndimage.distance_transform_edt(~seeds[r0:r1, c0:c1]) <= max(touch_px, 1.0)
    labels, count = ndimage.label(like)
    out = seeds.copy()
    if count:
        size = np.bincount(labels.ravel(), minlength=count + 1)
        over = np.bincount(labels[near], minlength=count + 1)
        keep = over >= HAIR_SHARE * np.maximum(size, 1)
        keep[0] = False
        out[r0:r1, c0:c1] |= keep[labels]
    # the anti-aliased fringe of the hair is half hair
    return ndimage.binary_dilation(out, iterations=max(1, int(round(w / 1024.0))))


def sharpness(rgb: np.ndarray, mask: np.ndarray) -> float:
    """The variance of the Laplacian of the picture's luminance inside its matte (a blurred view reads lower)."""
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    lap = ndimage.laplace(lum)
    inner = ndimage.binary_erosion(mask, iterations=2)
    return float(lap[inner].var()) if inner.any() else 0.0

