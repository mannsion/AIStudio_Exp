"""nvdiffrast rasterization in a pinhole camera space with +x right, +y down, +z away from the camera, the focal length
in pixels and the principal point at the image centre (pixel (u, v) = (W/2 + f x / z, H/2 + f y / z), pixel centres at
half-integers). The engine's cameras (`CameraSpec`: OpenGL, +y up, looking down -z) map into it as (x, y, z) -> (x, -y,
-z), with f = (W / 2) / tan(fovX / 2). Restored from the 31 Oct human_fit pack (3d-plan.md W0.4).

nvdiffrast's NDC y = -1 is its first output row, so +y down needs no flip. Large images are drawn in tiles of at
most `TILE` pixels a side (each tile its own shifted projection, built from camera-space points so clipping stays
exact), and the per-pixel results are joined; gradients flow through every tile. UV space is drawn the same way
with u right and v down (glTF), row 0 at v = 0, so a texture's texel (row, col) sits at uv ((col + .5)/S, (row + .5)/S).

`rast[..., 3]` is the triangle index + 1 (0: nothing), `rast[..., :2]` the barycentric weights of the triangle's first and second vertices (the third's is 1 - u - v).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

TILE = 2048
NEAR = 0.01
FAR = 100.0


def _dr():
    import nvdiffrast.torch as dr
    return dr


@dataclass
class Raster:
    rast: torch.Tensor                       # (B, H, W, 4)
    tiles: list = field(default_factory=list)  # (x0, y0, w, h, clip (B, V, 4))

    @property
    def triangle(self) -> torch.Tensor:
        """(B, H, W) int64 triangle index, -1 where nothing was drawn."""
        return self.rast[..., 3].long() - 1

    @property
    def covered(self) -> torch.Tensor:
        return self.rast[..., 3] > 0


def _tiles(width: int, height: int, tile: int):
    for y0 in range(0, height, tile):
        for x0 in range(0, width, tile):
            yield x0, y0, min(tile, width - x0), min(tile, height - y0)


class Rasterizer:
    def __init__(self, device):
        self.device = torch.device(device)
        self._ctx = None

    @property
    def ctx(self):
        if self._ctx is None:
            self._ctx = _dr().RasterizeCudaContext(device=self.device)
        return self._ctx

    def _draw(self, clip_of_tile, faces: torch.Tensor, width: int, height: int, tile: int) -> Raster:
        dr = _dr()
        faces = faces.to(device=self.device, dtype=torch.int32).contiguous()
        rows, tiles = [], []
        for y0 in range(0, height, tile):
            row = []
            for x0 in range(0, width, tile):
                tw, th = min(tile, width - x0), min(tile, height - y0)
                clip = clip_of_tile(x0, y0, tw, th).contiguous()
                rast, _ = dr.rasterize(self.ctx, clip, faces, resolution=[th, tw])
                row.append(rast)
                tiles.append((x0, y0, tw, th, clip))
            rows.append(torch.cat(row, dim=2) if len(row) > 1 else row[0])
        rast = torch.cat(rows, dim=1) if len(rows) > 1 else rows[0]
        return Raster(rast, tiles)

    def perspective(self, points: torch.Tensor, faces: torch.Tensor, focal, width: int, height: int,
                    tile: int = TILE) -> Raster:
        """Camera-space points (B, V, 3), metres; focal a float or (B,) tensor of pixels."""
        focal = torch.as_tensor(focal, dtype=points.dtype, device=points.device).reshape(-1, 1)
        x, y, z = points[..., 0], points[..., 1], points[..., 2]
        depth = (z * (FAR + NEAR) - 2.0 * FAR * NEAR) / (FAR - NEAR)

        def clip(x0, y0, tw, th):
            # ndc * w with w = z: 2 (f x + (c - x0) z) / tw - z
            cx = (2.0 * (focal * x + (0.5 * width - x0) * z)) / tw - z
            cy = (2.0 * (focal * y + (0.5 * height - y0) * z)) / th - z
            return torch.stack([cx, cy, depth, z], dim=-1)

        return self._draw(clip, faces, width, height, tile)

    def uv_space(self, uv: torch.Tensor, corner_uv: torch.Tensor, size: int, tile: int = TILE) -> Raster:
        """The UV atlas (uv (U, 2), triangles `corner_uv` (F, 3)) drawn into a size × size texture."""
        uv = uv.to(self.device, torch.float32)
        ones = torch.ones_like(uv[:, 0])

        def clip(x0, y0, tw, th):
            cx = 2.0 * (uv[:, 0] * size - x0) / tw - 1.0
            cy = 2.0 * (uv[:, 1] * size - y0) / th - 1.0
            return torch.stack([cx, cy, ones * 0.0, ones], dim=-1)[None]

        return self._draw(clip, corner_uv, size, size, tile)

    @staticmethod
    def interpolate(attr: torch.Tensor, raster: Raster, faces: torch.Tensor) -> torch.Tensor:
        """Per-vertex attributes (B, V, C) or (V, C) → (B, H, W, C)."""
        faces = faces.to(device=raster.rast.device, dtype=torch.int32).contiguous()
        out, _ = _dr().interpolate(attr.contiguous(), raster.rast, faces)
        return out

    @staticmethod
    def antialias(color: torch.Tensor, raster: Raster, faces: torch.Tensor) -> torch.Tensor:
        """Edge antialiasing (gradients reach the silhouette), tile by tile with each tile's own projection."""
        dr = _dr()
        faces = faces.to(device=raster.rast.device, dtype=torch.int32).contiguous()
        if len(raster.tiles) == 1:
            return dr.antialias(color.contiguous(), raster.rast, raster.tiles[0][4], faces)
        rows, row, last_y = [], [], None
        for x0, y0, tw, th, clip in raster.tiles:
            if last_y is not None and y0 != last_y:
                rows.append(torch.cat(row, dim=2))
                row = []
            last_y = y0
            part = color[:, y0:y0 + th, x0:x0 + tw].contiguous()
            row.append(dr.antialias(part, raster.rast[:, y0:y0 + th, x0:x0 + tw].contiguous(), clip, faces))
        rows.append(torch.cat(row, dim=2))
        return torch.cat(rows, dim=1)


def sample_texture(texture: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of a (S, S, C) texture at (B, H, W, 2) glTF UVs (v down) → (B, H, W, C); differentiable in
    both. One shared texture for every frame (grid_sample on a batch of one), so it is never copied per frame."""
    import torch.nn.functional as F
    b, h, w, _ = uv.shape
    grid = (uv * 2.0 - 1.0).reshape(1, b * h, w, 2)
    out = F.grid_sample(texture.permute(2, 0, 1)[None], grid, mode="bilinear", padding_mode="border",
                        align_corners=False)
    return out[0].permute(1, 2, 0).reshape(b, h, w, -1)


def vertex_normals(verts: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Area-weighted unit vertex normals of (..., V, 3) vertices."""
    faces = faces.to(device=verts.device, dtype=torch.long)
    v0 = verts.index_select(-2, faces[:, 0])
    v1 = verts.index_select(-2, faces[:, 1])
    v2 = verts.index_select(-2, faces[:, 2])
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    out = torch.zeros_like(verts)
    for k in range(3):
        out = out.index_add(-2, faces[:, k], fn)
    return out / out.norm(dim=-1, keepdim=True).clamp(min=1e-12)
