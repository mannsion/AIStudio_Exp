"""The skin bake: albedo from every view by a view-weighted median, hole and seam fill, a tangent-space normal map
from the displaced surface, and roughness and subsurface maps derived from the albedo. Restored from the 31 Oct
human_fit pack (3d-plan.md W0.4); a "frame" below is one view of the person from a known camera.

Gather. The UV atlas is drawn once into the texture (`texel_table`): each covered texel knows its triangle and
barycentrics on the fine mesh. Per frame the texel's point and normal come from those barycentrics, the point
is projected with the view's focal, and the frame's colour there is one sample with weight
    cos(view angle) × (f / z)²  (the texel's footprint in the frame's pixels)
when the point is visible: inside the frame, on the mesh's own depth (|z - zbuffer| < 1.5 cm + 1 % of z), inside
the frame's mask and facing the camera. Each texel keeps its K heaviest samples (`TopK`), so the most frontal,
sharpest views win and the memory stays bounded (K × texels, uint8 colours, half-float weights).

Reduce (`robust_colour`). Per texel: the weighted median by luminance (the sample whose cumulative weight crosses
half, colour kept whole so no channel mixing), then the weighted mean of the inliers, the samples within
max(INLIER_FLOOR, INLIER_SCALE × weighted median distance) of the median. A specular highlight, a mask bleed or a
mis-posed frame lands outside and drops out.

Fill (`fill`). Texels no frame saw (inside islands) and the gutter outside them are filled by pull-push (a weighted
mip pyramid of the known texels, each unknown texel taking the next coarser level), then relaxed toward the harmonic
(membrane) solution with the known texels fixed: the zero-guidance gradient-domain fill, smooth across UV seams and
exact on linear gradients.

Normal map (`tangent_space`). The detail normal (displaced mesh) in the frame of the smooth surface (undisplaced
mesh): T along +u, B along -v (glTF's v runs down, the normal map's green is up), N the smooth normal, Gram-Schmidt
orthonormalized; encoded rgb = (n + 1) / 2.

Roughness and subsurface (`roughness_map`, `subsurface_map`), from albedo luminance Y (Rec. 709 weights on the
stored values) and redness q = (R - max(G, B)) / R, relative to the covered texels' medians Yref, qref:
    roughness = clip(0.5 + 0.25 (Yref - Y) / Yref - 0.5 (q - qref), 0.25, 0.85)
skin's measured specular lobe sits near 0.5; darker texels (hair, brows, creases) read rougher, redder ones (lips,
mucosa) wetter;
    subsurface = clip(0.25 + 1.5 q, 0, 1), 0 where Y < 0.05
red, blood-rich skin scatters most, near-black hair hardly at all.

Delighting (`delight`). A frame's colour is the albedo times its spherical-harmonic shading at the surface normal
(light.py, raster camera space), so the frame's sample divided by shade(n) at the detailed normal is its albedo:
    albedo = colour / max(shade(n), SHADE_FLOOR)
per channel; the floor keeps grazing, unlit texels from blowing up (their weight is small anyway).

Best sample (`BestSample`, `gather_best`). For values that must not be averaged (a normal map: a mean of differently
tilted normals is a blurred normal), each texel keeps only the frame with the highest confidence, the same
cos × footprint weight as the gather, so the closest, most frontal close-up wins.

Detail on detail (`reoriented`, `highpass`, `height_normals`). Reoriented normal mapping (Barré-Brisebois and Hill,
"Blending in detail", 2012) lays a detail tangent-space normal on a base one by rotating the detail's frame onto the
base normal: t = b + (0, 0, 1), u = d (-1, -1, 1), r = t (t · u) / t_z - u; it is exact for a flat base or a flat
detail. `highpass` keeps only what a normal map adds above a box of (2r + 1)² texels (its xy less the box mean), so a
close-up's low-frequency tilt, already in the mesh, is not counted twice. `height_normals` is the tangent-space normal
of a height field in millimetres (as skin_texture.py makes it: +x along the columns, +y up the image).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

INLIER_FLOOR = 0.05
INLIER_SCALE = 2.5
DEPTH_TOLERANCE = 0.015
DEPTH_RELATIVE = 0.01
CHUNK = 1 << 22
FOOTPRINT_UNIT = 1000.0   # pixels per metre the footprint weight is measured in (keeps it inside float16)
SHADE_FLOOR = 0.05


# ---------------------------------------------------------------- reduce

def luminance(colours: torch.Tensor) -> torch.Tensor:
    return colours[..., 0] * 0.2126 + colours[..., 1] * 0.7152 + colours[..., 2] * 0.0722


def _weighted_median_index(keys: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Per row, the index of the sample at the weighted median of `keys` (N, K) under `weights` (N, K)."""
    order = torch.argsort(keys, dim=1)
    w = torch.gather(weights, 1, order)
    cum = torch.cumsum(w, dim=1)
    half = 0.5 * cum[:, -1:]
    pick = (cum < half).sum(dim=1, keepdim=True).clamp(max=keys.shape[1] - 1)
    return torch.gather(order, 1, pick).squeeze(1)


def weighted_median(colours: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """(N, K, 3) colours, (N, K) weights → (N, 3): the sample at the weighted median of luminance."""
    index = _weighted_median_index(luminance(colours), weights)
    return colours[torch.arange(colours.shape[0], device=colours.device), index]


def robust_colour(colours: torch.Tensor, weights: torch.Tensor):
    """(N, K, 3), (N, K) → (mean of inliers (N, 3), median (N, 3), inlier count (N,)). Rows with no weight read 0."""
    weights = weights.float()
    colours = colours.float()
    median = weighted_median(colours, weights)
    distance = (colours - median[:, None]).norm(dim=-1)
    spread = torch.gather(distance, 1, _weighted_median_index(distance, weights)[:, None]).squeeze(1)
    limit = torch.clamp(INLIER_SCALE * spread, min=INLIER_FLOOR)
    inlier = (distance <= limit[:, None]) & (weights > 0)
    w = weights * inlier
    total = w.sum(1, keepdim=True)
    mean = (colours * w[..., None]).sum(1) / total.clamp(min=1e-12)
    mean = torch.where(total > 0, mean, median)
    return mean, median, inlier.sum(1)


class TopK:
    """The K heaviest samples per texel: colours uint8 (N, K, 3), weights float16 (N, K)."""

    def __init__(self, texels: int, k: int, device):
        self.colours = torch.zeros(texels, k, 3, dtype=torch.uint8, device=device)
        self.weights = torch.zeros(texels, k, dtype=torch.float16, device=device)

    def add(self, index: torch.Tensor, colours: torch.Tensor, weights: torch.Tensor):
        """One frame's samples: table row `index` (M,) unique, colours (M, 3) in [0, 1], weights (M,) > 0."""
        if index.numel() == 0:
            return
        slot_w, slot = self.weights[index].min(dim=1)
        better = weights.to(torch.float16) > slot_w
        index, slot = index[better], slot[better]
        self.weights[index, slot] = weights[better].to(torch.float16)
        self.colours[index, slot] = (colours[better].clamp(0, 1) * 255.0 + 0.5).to(torch.uint8)

    def reduce(self):
        means, counts = [], []
        for start in range(0, self.weights.shape[0], CHUNK):
            c = self.colours[start:start + CHUNK].float() / 255.0
            w = self.weights[start:start + CHUNK].float()
            mean, _, count = robust_colour(c, w)
            means.append(mean)
            counts.append(count)
        return torch.cat(means), torch.cat(counts)


# ---------------------------------------------------------------- fill

def _down(colour: torch.Tensor, weight: torch.Tensor):
    h, w = weight.shape[-2:]
    pad = (0, w % 2, 0, h % 2)
    colour = F.pad(colour, pad)
    weight = F.pad(weight, pad)
    wsum = F.avg_pool2d(weight, 2) * 4.0
    csum = F.avg_pool2d(colour * weight, 2) * 4.0
    return csum / wsum.clamp(min=1e-12), wsum.clamp(max=1.0)


def pull_push(texture: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """(H, W, C) texture, (H, W) bool known → every unknown texel from the next coarser level of a weighted
    pyramid of the known ones. Known texels are unchanged."""
    colour = texture.permute(2, 0, 1)[None].float()
    weight = known[None, None].float()
    levels = [(colour, weight)]
    while min(levels[-1][1].shape[-2:]) > 1 and levels[-1][1].max() > 0:
        levels.append(_down(*levels[-1]))
    filled = levels[-1][0]
    for colour_l, weight_l in reversed(levels[:-1]):
        up = F.interpolate(filled, scale_factor=2, mode="bilinear", align_corners=False)
        up = up[..., :colour_l.shape[-2], :colour_l.shape[-1]]
        filled = weight_l * colour_l + (1 - weight_l) * up
    out = filled[0].permute(1, 2, 0)
    return torch.where(known[..., None], texture.float(), out)


def harmonic_relax(texture: torch.Tensor, known: torch.Tensor, iterations: int) -> torch.Tensor:
    """Jacobi steps of the membrane (Laplace) equation on the unknown texels, the known ones fixed."""
    x = texture.permute(2, 0, 1)[None].float()
    fixed = known[None, None]
    original = x
    kernel = torch.tensor([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], device=x.device)
    kernel = kernel.expand(x.shape[1], 1, 3, 3)
    for _ in range(int(iterations)):
        neighbours = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), kernel, groups=x.shape[1])
        x = torch.where(fixed, original, neighbours)
    return x[0].permute(1, 2, 0)


def fill(texture: torch.Tensor, known: torch.Tensor, iterations: int = 64) -> torch.Tensor:
    return harmonic_relax(pull_push(texture, known), known, iterations)


# ---------------------------------------------------------------- normal map

def _unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def tangent_space(detail: torch.Tensor, smooth: torch.Tensor, dp_du: torch.Tensor, dp_dv: torch.Tensor):
    """Detail normals in the smooth surface's tangent frame. All (..., 3); dp_dv is ∂P/∂v of glTF's v (down).
    Returns (..., 3) unit tangent-space normals (z toward the surface's outside)."""
    n = _unit(smooth)
    t = _unit(dp_du - n * (n * dp_du).sum(-1, keepdim=True))
    b = torch.cross(n, t, dim=-1)
    up = -dp_dv
    sign = torch.where((b * up).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    b = b * sign
    d = _unit(detail)
    return _unit(torch.stack([(d * t).sum(-1), (d * b).sum(-1), (d * n).sum(-1)], dim=-1))


def encode_normals(normals: torch.Tensor) -> torch.Tensor:
    return (normals * 0.5 + 0.5).clamp(0, 1)


def decode_normals(encoded: torch.Tensor) -> torch.Tensor:
    """(..., 3) colours in [0, 1] ((n + 1) / 2) → unit normals."""
    return _unit(encoded.float() * 2.0 - 1.0)


def reoriented(base: torch.Tensor, detail: torch.Tensor) -> torch.Tensor:
    """Reoriented normal mapping: the unit tangent-space normal `detail` (..., 3) laid on the unit `base` (..., 3), z out."""
    flip = torch.tensor([-1.0, -1.0, 1.0], device=base.device, dtype=base.dtype)
    t = base.clone()
    t[..., 2] = t[..., 2] + 1.0
    u = detail.to(base.dtype) * flip
    tz = t[..., 2:3].clamp(min=1e-6)
    return _unit(t * (t * u).sum(-1, keepdim=True) / tz - u)


def highpass(normals: torch.Tensor, radius: int) -> torch.Tensor:
    """(H, W, 3) unit tangent-space normals with their xy less the mean xy over a (2 radius + 1)² box, z from unit length."""
    radius = int(radius)
    if radius < 1:
        return _unit(normals)
    xy = normals[..., :2].permute(2, 0, 1)[None].float()
    mean = F.avg_pool2d(F.pad(xy, (radius,) * 4, mode="replicate"), 2 * radius + 1, stride=1)
    hp = (xy - mean)[0].permute(1, 2, 0)
    z = (1.0 - (hp * hp).sum(-1, keepdim=True)).clamp(min=0.0).sqrt()
    return _unit(torch.cat([hp, z], dim=-1))


def height_normals(height: torch.Tensor, texel_mm: float, gain: float = 1.0) -> torch.Tensor:
    """(H, W) height in mm, texels `texel_mm` wide → (H, W, 3) unit tangent-space normals (+x the columns, +y up)."""
    d_row, d_col = torch.gradient(height.float())
    scale = gain / max(float(texel_mm), 1e-6)
    n = torch.stack([-scale * d_col, scale * d_row, torch.ones_like(d_col)], dim=-1)
    return _unit(n)


def uv_tangents(positions: torch.Tensor, faces: torch.Tensor, uv: torch.Tensor, corner_uv: torch.Tensor):
    """Per UV entry, ∂P/∂u and ∂P/∂v accumulated over its triangles (positions (V, 3), faces and corner_uv (F, 3),
    uv (U, 2)) → two (U, 3) tensors."""
    faces = faces.long()
    corner_uv = corner_uv.long()
    p = positions[faces]
    t = uv[corner_uv]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = torch.where(det.abs() > 1e-12, 1.0 / det, torch.zeros_like(det))[:, None]
    du = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    dv = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    out_u = torch.zeros(uv.shape[0], 3, device=positions.device, dtype=positions.dtype)
    out_v = torch.zeros_like(out_u)
    for k in range(3):
        out_u.index_add_(0, corner_uv[:, k], du)
        out_v.index_add_(0, corner_uv[:, k], dv)
    return out_u, out_v


# ---------------------------------------------------------------- roughness, subsurface

def _redness(albedo: torch.Tensor) -> torch.Tensor:
    r = albedo[..., 0]
    return ((r - torch.maximum(albedo[..., 1], albedo[..., 2])) / r.clamp(min=1e-3)).clamp(0, 1)


def roughness_map(albedo: torch.Tensor, covered: torch.Tensor) -> torch.Tensor:
    """(H, W, 3) albedo, (H, W) bool covered → (H, W) roughness."""
    y = luminance(albedo)
    q = _redness(albedo)
    if covered.any():
        y_ref = y[covered].median().clamp(min=1e-3)
        q_ref = q[covered].median()
    else:
        y_ref, q_ref = torch.tensor(0.5, device=albedo.device), torch.tensor(0.0, device=albedo.device)
    return (0.5 + 0.25 * (y_ref - y) / y_ref - 0.5 * (q - q_ref)).clamp(0.25, 0.85)


def subsurface_map(albedo: torch.Tensor) -> torch.Tensor:
    """(H, W, 3) albedo → (H, W) subsurface strength."""
    s = (0.25 + 1.5 * _redness(albedo)).clamp(0, 1)
    return torch.where(luminance(albedo) < 0.05, torch.zeros_like(s), s)


# ---------------------------------------------------------------- delight

def delight(colours: torch.Tensor, normals: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
    """Colours (M, 3) seen under the SH light `coeffs` (9, 3) at unit normals (M, 3) in the light's camera frame → the
    colours under an even light of shade 1."""
    from anatomy.gpu import light
    shading = light.shade(normals.float(), coeffs.to(device=normals.device, dtype=torch.float32))
    return colours.float() / shading.clamp(min=SHADE_FLOOR)


class BestSample:
    """Per texel the one sample with the highest confidence: values float16 (N, 3), weights float32 (N,) (0: none)."""

    def __init__(self, texels: int, device):
        self.values = torch.zeros(texels, 3, dtype=torch.float16, device=device)
        self.weights = torch.zeros(texels, dtype=torch.float32, device=device)

    def add(self, index: torch.Tensor, values: torch.Tensor, weights: torch.Tensor):
        """Samples at table rows `index` (M,) unique, values (M, 3), weights (M,) > 0."""
        if index.numel() == 0:
            return
        better = weights.float() > self.weights[index]
        index = index[better]
        self.weights[index] = weights[better].float()
        self.values[index] = values[better].to(torch.float16)

    @property
    def seen(self) -> torch.Tensor:
        return self.weights > 0


# ---------------------------------------------------------------- gather

@dataclass
class TexelTable:
    size: int
    index: torch.Tensor     # (N,) row * size + col of every covered texel
    face: torch.Tensor      # (N,) triangle of the fine mesh
    bary: torch.Tensor      # (N, 3) barycentrics of its three corners

    @property
    def covered(self) -> torch.Tensor:
        mask = torch.zeros(self.size * self.size, dtype=torch.bool, device=self.index.device)
        mask[self.index] = True
        return mask.view(self.size, self.size)


def texel_table(rasterizer, uv: torch.Tensor, corner_uv: torch.Tensor, size: int) -> TexelTable:
    raster = rasterizer.uv_space(uv, corner_uv, size)
    rast = raster.rast[0].reshape(-1, 4)
    index = torch.nonzero(rast[:, 3] > 0).squeeze(1)
    # nvdiffrast's (u, v) weigh a triangle's first and second corners, 1 - u - v its third (as its own interpolate does)
    b0, b1 = rast[index, 0], rast[index, 1]
    bary = torch.stack([b0, b1, 1.0 - b0 - b1], dim=1)
    face = rast[index, 3].long() - 1
    del raster, rast
    return TexelTable(int(size), index, face, bary)


def texel_attribute(table: TexelTable, values: torch.Tensor, faces: torch.Tensor, start: int, end: int):
    """Per-vertex values (V, C) at texels start..end of the table → (n, C)."""
    tri = faces.long()[table.face[start:end]]
    bary = table.bary[start:end]
    return (values[tri] * bary[..., None]).sum(1)


def _bilinear(image: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """(H, W, C) image at continuous pixel coordinates (centres at half-integers) → (n, C)."""
    h, w = image.shape[:2]
    grid = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1).view(1, 1, -1, 2)
    out = F.grid_sample(image.permute(2, 0, 1)[None].float(), grid, mode="bilinear", padding_mode="border",
                        align_corners=False)
    return out[0, :, 0].T


def frame_samples(rasterizer, table: TexelTable, verts: torch.Tensor, normals: torch.Tensor, faces: torch.Tensor,
                  focal: float, width: int, height: int, mask: torch.Tensor | None, texel_faces: torch.Tensor | None = None):
    """The texels one frame sees, chunk by chunk: yields (start, pick (M,) chunk rows, u (M,), v (M,) pixel coordinates,
    weight (M,) cos × footprint). verts and normals (V, 3) camera space; `faces` draw the depth buffer (the whole mesh,
    so other parts occlude), `texel_faces` (default `faces`) are the triangles the table indexes; mask (H, W) or None."""
    w, h = int(width), int(height)
    device = verts.device
    texel_faces = faces if texel_faces is None else texel_faces
    raster = rasterizer.perspective(verts[None], faces, float(focal), w, h)
    zbuf = rasterizer.interpolate(verts[None, :, 2:3], raster, faces)[0, ..., 0]
    zbuf = torch.where(raster.covered[0], zbuf, torch.full_like(zbuf, float("inf")))
    del raster
    keep = mask.to(device).float() > 0.5 if mask is not None else None
    for start in range(0, table.index.shape[0], CHUNK):
        end = min(start + CHUNK, table.index.shape[0])
        p = texel_attribute(table, verts, texel_faces, start, end)
        n = _unit(texel_attribute(table, normals, texel_faces, start, end))
        z = p[:, 2]
        front = z > 1e-3
        zs = torch.where(front, z, torch.ones_like(z))
        u = focal * p[:, 0] / zs + 0.5 * w
        v = focal * p[:, 1] / zs + 0.5 * h
        col, row = u.floor().long(), v.floor().long()
        inside = front & (col >= 0) & (col < w) & (row >= 0) & (row < h)
        col, row = col.clamp(0, w - 1), row.clamp(0, h - 1)
        depth_ok = (z - zbuf[row, col]).abs() < DEPTH_TOLERANCE + DEPTH_RELATIVE * z
        cos = -(n * p).sum(-1) / p.norm(dim=-1).clamp(min=1e-6)
        ok = inside & depth_ok & (cos > 0.05)
        if keep is not None:
            ok &= keep[row, col]
        pick = torch.nonzero(ok).squeeze(1)
        if pick.numel() == 0:
            continue
        weight = cos[pick] * (focal / z[pick] / FOOTPRINT_UNIT) ** 2
        yield start, pick, u[pick], v[pick], weight


def _as_float_image(image: torch.Tensor, device) -> torch.Tensor:
    image = image.to(device)
    return image.float() / 255.0 if image.dtype == torch.uint8 else image.float()


def gather_frame(rasterizer, table: TexelTable, top: TopK, verts: torch.Tensor, normals: torch.Tensor,
                 faces: torch.Tensor, focal: float, image: torch.Tensor, mask: torch.Tensor | None, *,
                 texel_faces: torch.Tensor | None = None, texel_normals: torch.Tensor | None = None,
                 rotation: torch.Tensor | None = None, coeffs: torch.Tensor | None = None, scale: float = 1.0) -> int:
    """One frame's samples into `top`. verts and normals (V, 3) camera space; image (H, W, 3) uint8 or float;
    mask (H, W) in [0, 1] or None. With `texel_normals` (N, 3, world), `rotation` (3, 3, world to this camera space)
    and `coeffs` (9, 3, the frame's SH light) every sample is delit at its texel's normal first. `scale` multiplies
    the weights (the view's own confidence). Returns the number of texels that got a sample from this frame."""
    h, w = image.shape[:2]
    image = _as_float_image(image, verts.device)
    lit = texel_normals is not None and rotation is not None and coeffs is not None
    seen = 0
    for start, pick, u, v, weight in frame_samples(rasterizer, table, verts, normals, faces, focal, w, h, mask, texel_faces):
        colours = _bilinear(image, u, v)
        if lit:
            n = _unit(texel_normals[start + pick].float() @ rotation.to(verts.device, torch.float32).T)
            colours = delight(colours, n, coeffs)
        top.add(pick + start, colours, weight * float(scale))
        seen += int(pick.numel())
    return seen


def gather_best(rasterizer, table: TexelTable, best: BestSample, verts: torch.Tensor, normals: torch.Tensor,
                faces: torch.Tensor, focal: float, normal_image: torch.Tensor, mask: torch.Tensor | None,
                to_world: torch.Tensor, *, texel_faces: torch.Tensor | None = None, scale: float = 1.0) -> int:
    """One frame's normal map (H, W, 3, (n + 1) / 2 in its OpenGL camera space) into `best`, each sample turned to world
    space by `to_world` (3, 3, the camera's camera-to-world rotation). Returns the texels it sampled."""
    h, w = normal_image.shape[:2]
    image = _as_float_image(normal_image, verts.device)
    rotate = to_world.to(verts.device, torch.float32)
    seen = 0
    for start, pick, u, v, weight in frame_samples(rasterizer, table, verts, normals, faces, focal, w, h, mask, texel_faces):
        n = decode_normals(_bilinear(image, u, v)) @ rotate.T
        best.add(pick + start, n, weight * float(scale))
        seen += int(pick.numel())
    return seen
