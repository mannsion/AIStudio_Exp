"""Contact sheets on the CPU: what an op made, drawn from fixed views so a person, Bit and a test can see it without a 3D viewer.

`contact_sheet(parts, path, views, size, mode)` ray casts every part (Open3D's RaycastingScene) with orthographic cameras and
writes one PNG of labelled tiles. Views: `front`, `side` (from the subject's left), `back`, `threeQuarter` (front left), each
framing the whole body at one shared scale, and the close-ups `face`, `hand`, `palm`, `handBack`, `foot`, framed by `focus[name] = (centre, radius)`
or `(centre, radius, direction)` (the direction the camera looks from; default the front, and from above for `hand`).

Modes: `clay` (each part its style's colour, lit), `color` (the part's vertex colours or its texture through its UVs, sampled
bilinearly, or their product when it has both, under a light with a high ambient share so the colour can be judged), `heat`
(a per-vertex value of the style through a blue-white-red ramp over `heat_range`, with a legend). A part's style also sets its
opacity: parts are composited front to back by depth (`closeups` frames them from landmarks; `contact_rows` puts several
part sets in one sheet), so a skin at 0.35 shows the bones inside. Faces seen from behind (inside
out, or a hole) are drawn dark magenta so a flipped triangle shows. A part with a normal map (`Part.normal_map` and its
`tangents`) is shaded with it in `clay` and `color`, in the frame a glTF viewer rebuilds (`grow/relief.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from anatomy.grow.meshio import Part

VIEWS = ("front", "side", "back", "threeQuarter")
CLOSE = ("face", "hand", "palm", "handBack", "foot")
DIRECTIONS = {  # where the camera is, seen from the subject
    "front": (0.0, 0.0, 1.0),
    "side": (1.0, 0.0, 0.0),
    "back": (0.0, 0.0, -1.0),
    "threeQuarter": (0.7071, 0.0, 0.7071),
    "face": (0.0, 0.0, 1.0),
    "hand": (0.0, 1.0, 0.0),
    "palm": (0.0, 0.0, 1.0),
    "handBack": (0.0, 0.0, -1.0),
    "foot": (0.5, 0.35, 0.8),
}
BACKGROUND = np.array([0.93, 0.93, 0.94])
BACKFACE = np.array([0.45, 0.05, 0.4])
PALETTE = ((0.82, 0.78, 0.74), (0.55, 0.7, 0.85), (0.85, 0.55, 0.5), (0.6, 0.8, 0.6), (0.85, 0.75, 0.45), (0.7, 0.6, 0.85))


@dataclass
class Style:
    color: tuple[float, float, float] | None = None
    opacity: float = 1.0
    heat: np.ndarray | None = None  # (n,) a value per vertex for `heat`
    heat_range: tuple[float, float] | None = None
    double_sided: bool = False  # a one-sided surface seen from behind (hair cards) is drawn in its own colour, lit from that side, not in BACKFACE


def _normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.maximum(length, 1e-20)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-20)


def sample(image: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """The image (h, w, c) at UVs (k, 2) (v up, repeating), bilinear between texel centres, as float 0..1 (k, c)."""
    img = np.asarray(image)
    scale = 255.0 if img.dtype == np.uint8 else 1.0
    hh, ww = img.shape[:2]
    x = (np.asarray(uv[:, 0], np.float64) % 1.0) * ww - 0.5
    y = (1.0 - np.asarray(uv[:, 1], np.float64) % 1.0) * hh - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    xa, xb, ya, yb = x0 % ww, (x0 + 1) % ww, y0 % hh, (y0 + 1) % hh
    flat = img.reshape(hh, ww, -1).astype(np.float64)
    top = flat[ya, xa] * (1 - fx) + flat[ya, xb] * fx
    bottom = flat[yb, xa] * (1 - fx) + flat[yb, xb] * fx
    return (top * (1 - fy) + bottom * fy) / scale


def mapped_normals(p: Part, prim: np.ndarray, w: np.ndarray, vertex_normals: np.ndarray) -> np.ndarray:
    """The normals a glTF viewer shades a part with its normal map by at hits (triangle `prim`, barycentrics `w`): per corner
    the normal, the tangent and cross(normal, tangent) × w, each interpolated and normalised, the map's (x, y, z) in them."""
    f = np.asarray(p.faces, np.int64)[prim]
    fu = np.asarray(p.face_uv if p.face_uv is not None else p.faces, np.int64)[prim]
    cn = _unit_rows(vertex_normals[f])
    ct = np.asarray(p.tangents, np.float64)[fu]
    tx = _unit_rows(ct[..., :3])
    cb = np.cross(cn, tx) * ct[..., 3:4]
    n = _unit_rows(np.einsum("ij,ijk->ik", w, cn))
    t = _unit_rows(np.einsum("ij,ijk->ik", w, tx))
    b = _unit_rows(np.einsum("ij,ijk->ik", w, cb))
    uv = np.einsum("ij,ijk->ik", w, np.asarray(p.uv, np.float64)[fu])
    m = sample(p.normal_map, uv)[:, :3] * 2.0 - 1.0
    return _unit_rows(t * m[:, 0:1] + b * m[:, 1:2] + n * m[:, 2:3])


def _basis(direction: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera axes: forward (into the scene), right, up."""
    d = np.asarray(direction, np.float64)
    d = d / np.linalg.norm(d)
    forward = -d
    up0 = np.array([0.0, 1.0, 0.0]) if abs(d[1]) < 0.95 else np.array([0.0, 0.0, -1.0])
    right = np.cross(forward, up0)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return forward, right, up


def _ramp(t: np.ndarray) -> np.ndarray:
    """Blue (0) - white (0.5) - red (1)."""
    t = np.clip(t, 0.0, 1.0)[:, None]
    blue, white, red = np.array([0.15, 0.3, 0.85]), np.array([0.96, 0.96, 0.96]), np.array([0.85, 0.15, 0.12])
    return np.where(t < 0.5, blue + (white - blue) * (t / 0.5), white + (red - white) * ((t - 0.5) / 0.5))


class _Scene:
    def __init__(self, parts: list[Part], styles: dict[str, Style], mode: str):
        import open3d as o3d

        self.items = []
        for k, p in enumerate(parts):
            v = np.asarray(p.vertices, np.float64)
            f = np.asarray(p.faces, np.int64)
            if not len(f):
                continue
            scene = o3d.t.geometry.RaycastingScene()
            scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
            style = styles.get(p.name, Style())
            color = np.asarray(style.color if style.color is not None else PALETTE[k % len(PALETTE)], np.float64)
            vn = _normals(v, f) if p.normals is None else _unit_rows(np.asarray(p.normals, np.float64))
            self.items.append((p, scene, v, f, vn, style, color))
        self.mode = mode

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pts = np.concatenate([it[2] for it in self.items if it[5].opacity > 0.05] or [it[2] for it in self.items])
        return pts.min(axis=0), pts.max(axis=0)

    def render(self, centre: np.ndarray, half: float, direction: Sequence[float], size: int) -> np.ndarray:
        import open3d as o3d

        forward, right, up = _basis(direction)
        span = np.linspace(-half, half, size)
        gx, gy = np.meshgrid(span, -span)
        origin = centre[None, None, :] - forward * (4.0 * half + 10.0) + gx[..., None] * right + gy[..., None] * up
        rays = np.concatenate([origin.reshape(-1, 3), np.broadcast_to(forward, (size * size, 3))], axis=1).astype(np.float32)
        layers = []  # per part: depth, rgb, alpha
        key = _unit(-forward + 0.6 * up - 0.4 * right)
        fill = _unit(-forward - 0.3 * up + 0.7 * right)
        for p, scene, v, f, vn, style, color in self.items:
            hit = scene.cast_rays(o3d.core.Tensor(rays))
            t = hit["t_hit"].numpy()
            ok = np.isfinite(t)
            depth = np.where(ok, t, np.inf)
            rgb = np.tile(BACKGROUND, (len(t), 1))
            idx = np.where(ok)[0]
            if len(idx):
                prim = hit["primitive_ids"].numpy()[idx].astype(np.int64)
                buv = hit["primitive_uvs"].numpy()[idx]
                w = np.stack([1.0 - buv[:, 0] - buv[:, 1], buv[:, 0], buv[:, 1]], axis=1)
                tri = f[prim]
                n = np.einsum("ij,ijk->ik", w, vn[tri])
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
                if self.mode != "heat" and p.normal_map is not None and p.tangents is not None and p.uv is not None:
                    n = mapped_normals(p, prim, w, vn)
                fn = hit["primitive_normals"].numpy()[idx].astype(np.float64)
                back = fn @ forward > 0
                if style.double_sided:
                    n = np.where(back[:, None], -n, n)
                if self.mode == "heat" and style.heat is not None:
                    h = np.asarray(style.heat, np.float64)
                    lo, hi = style.heat_range or (float(h.min()), float(h.max()))
                    base = _ramp((np.einsum("ij,ij->i", w, h[tri]) - lo) / max(hi - lo, 1e-12))
                elif self.mode == "color" and (p.colors is not None or (p.texture is not None and p.uv is not None)):
                    base = np.ones((len(idx), 3))
                    if p.colors is not None:
                        c = np.asarray(p.colors, np.float64)
                        c = c / 255.0 if np.asarray(p.colors).dtype == np.uint8 else c
                        base = base * np.einsum("ij,ijk->ik", w, c[tri][..., :3])
                    if p.texture is not None and p.uv is not None:
                        fu = np.asarray(p.face_uv if p.face_uv is not None else f, np.int64)[prim]
                        uv = np.einsum("ij,ijk->ik", w, np.asarray(p.uv, np.float64)[fu])
                        base = base * sample(p.texture, uv)[:, :3]
                else:
                    base = np.tile(color, (len(idx), 1))
                if self.mode == "color":
                    # colour is judged under a light that hardly shades it: a high ambient share and a soft key
                    light = 0.72 + 0.24 * np.clip(n @ key, 0, 1) + 0.08 * np.clip(n @ fill, 0, 1)
                else:
                    light = 0.28 + 0.62 * np.clip(n @ key, 0, 1) + 0.18 * np.clip(n @ fill, 0, 1)
                shade = base * light[:, None]
                if not style.double_sided:
                    shade[back] = BACKFACE * (0.6 + 0.4 * np.abs(n[back] @ key))[:, None]
                rgb[idx] = np.clip(shade, 0, 1)
            layers.append((depth, rgb, np.where(ok, float(style.opacity), 0.0)))
        out = np.tile(BACKGROUND, (size * size, 1))
        if layers:
            depth = np.stack([l[0] for l in layers])  # (P, R)
            order = np.argsort(depth, axis=0)[::-1]  # far to near
            rgb = np.stack([l[1] for l in layers])
            alpha = np.stack([l[2] for l in layers])
            cols = np.arange(depth.shape[1])
            for k in range(depth.shape[0]):
                o = order[k]
                a = alpha[o, cols][:, None]
                out = out * (1 - a) + rgb[o, cols] * a
        return (np.clip(out, 0, 1).reshape(size, size, 3) * 255).astype(np.uint8)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def render(parts: list[Part], view: str, size: int = 512, mode: str = "clay", *, styles: dict[str, Style] | None = None,
           focus: dict[str, tuple] | None = None) -> np.ndarray:
    """One view as an (size, size, 3) uint8 image."""
    scene = _Scene(parts, styles or {}, mode)
    return _tile(scene, view, size, focus or {}, None)


def _tile(scene: _Scene, view: str, size: int, focus: dict[str, tuple], body: tuple[np.ndarray, float] | None) -> np.ndarray:
    if view in focus:
        spec = focus[view]
        centre, radius = np.asarray(spec[0], np.float64), float(spec[1])
        direction = spec[2] if len(spec) > 2 else DIRECTIONS.get(view, DIRECTIONS["front"])
        return scene.render(centre, radius, direction, size)
    if view not in DIRECTIONS or view in CLOSE:
        raise ValueError(f"The view {view!r} needs a focus (centre, radius); views are {', '.join(VIEWS)}.")
    centre, half = body
    return scene.render(centre, half, DIRECTIONS[view], size)


def contact_sheet(parts: Iterable[Part], path: str | Path, views: Sequence[str] = VIEWS, size: int = 384, mode: str = "clay", *,
                  styles: dict[str, Style] | None = None, focus: dict[str, tuple] | None = None, title: str | None = None,
                  columns: int | None = None) -> Path:
    """Draws the parts from each view into one labelled PNG at `path`."""
    from PIL import Image, ImageDraw

    if mode not in ("clay", "color", "heat"):
        raise ValueError(f"The mode must be clay, color or heat, not {mode!r}.")
    parts = list(parts)
    styles = styles or {}
    scene = _Scene(parts, styles, mode)
    if not scene.items:
        raise ValueError("Nothing to draw: no part has faces.")
    lo, hi = scene.bounds()
    centre = (lo + hi) / 2
    half = 0.53 * float(np.max(hi - lo))
    tiles = [_tile(scene, v, size, focus or {}, (centre, half)) for v in views]
    columns = columns or min(len(tiles), 4)
    rows = (len(tiles) + columns - 1) // columns
    top = 22 if title else 0
    legend = 26 if mode == "heat" else 0
    sheet = Image.new("RGB", (columns * size, rows * (size + 18) + top + legend), tuple(int(c * 255) for c in BACKGROUND))
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((6, 4), title, fill=(30, 30, 30))
    for k, (tile, name) in enumerate(zip(tiles, views)):
        x, y = (k % columns) * size, top + (k // columns) * (size + 18)
        sheet.paste(Image.fromarray(tile), (x, y + 18))
        draw.text((x + 6, y + 3), name, fill=(40, 40, 40))
    if mode == "heat":
        ranges = [(p.name, s.heat_range) for p in parts for s in [styles.get(p.name)] if s is not None and s.heat is not None]
        if ranges:
            name, rng = ranges[0]
            h = np.asarray(styles[name].heat)
            lo_h, hi_h = rng or (float(h.min()), float(h.max()))
            y0 = sheet.height - legend + 4
            bar = (_ramp(np.linspace(0, 1, 256)) * 255).astype(np.uint8)
            strip = Image.fromarray(np.repeat(bar[None], 12, axis=0)).resize((min(sheet.width - 160, 512), 12))
            sheet.paste(strip, (80, y0))
            draw.text((6, y0), f"{lo_h:g}", fill=(30, 30, 30))
            draw.text((86 + strip.width, y0), f"{hi_h:g}", fill=(30, 30, 30))
    path = Path(path)
    sheet.save(path)
    return path


def contact_rows(rows: Sequence[tuple[str, list[Part], Sequence[str], dict[str, Style] | None]], path: str | Path, size: int = 384,
                 mode: str = "clay", *, focus: dict[str, tuple] | None = None, title: str | None = None) -> Path:
    """Several rows in one PNG, each its own parts and views: (label, parts, views, styles). The body views of every row share
    the first row's framing, so the rows compare one to one."""
    from PIL import Image, ImageDraw

    tiles: list[list[np.ndarray]] = []
    frame = None
    for label, parts, views, styles in rows:
        scene = _Scene(list(parts), styles or {}, mode)
        if frame is None:
            lo, hi = scene.bounds()
            frame = ((lo + hi) / 2, 0.53 * float(np.max(hi - lo)))
        tiles.append([_tile(scene, v, size, focus or {}, frame) for v in views])
    columns = max(len(r) for r in tiles)
    top = 22 if title else 0
    sheet = Image.new("RGB", (columns * size, top + len(tiles) * (size + 18)), tuple(int(c * 255) for c in BACKGROUND))
    draw = ImageDraw.Draw(sheet)
    if title:
        draw.text((6, 4), title, fill=(30, 30, 30))
    for r, (row, (label, _, views, _)) in enumerate(zip(tiles, rows)):
        for k, (tile, name) in enumerate(zip(row, views)):
            x, y = k * size, top + r * (size + 18)
            sheet.paste(Image.fromarray(tile), (x, y + 18))
            draw.text((x + 6, y + 3), f"{label}: {name}" if label else name, fill=(40, 40, 40))
    path = Path(path)
    sheet.save(path)
    return path


def closeups(points: dict, frames: dict | None = None, side: str = "L") -> dict[str, tuple]:
    """Close-up framings from landmarks.json's points: `face` (chin to the top of the face), `palm` and `handBack` (the hand from
    its palm's side and from the back), `foot` (ankle to toe tip, from the front and outside)."""
    p = {k: np.asarray(v["p"] if isinstance(v, dict) else v, np.float64) for k, v in points.items()}
    out: dict[str, tuple] = {}
    if "chin" in p and "nasion" in p:
        span = float(p["nasion"][1] - p["chin"][1])
        out["face"] = (0.5 * (p["chin"] + p["nasion"]) + np.array([0.0, 0.3 * span, -0.2 * span]), max(1.6 * span, 0.07))
    if f"wrist_{side}" in p and f"fingertip_{side}" in p:
        w, t = p[f"wrist_{side}"], p[f"fingertip_{side}"]
        palm = np.asarray(((frames or {}).get(f"hand_{side}") or {}).get("palm", (0.0, -1.0, 0.0)), np.float64)
        centre, radius = 0.5 * (w + t), 0.6 * float(np.linalg.norm(t - w)) + 0.01
        out["palm"] = (centre, radius, palm)
        out["handBack"] = (centre, radius, -palm)
    if f"ankle_{side}" in p and f"toe_tip_{side}" in p:
        a, t = p[f"ankle_{side}"], p[f"toe_tip_{side}"]
        out["foot"] = (0.5 * (a + t) + np.array([0.0, -0.01, 0.0]), 0.6 * float(np.linalg.norm(t - a)) + 0.02,
                       (0.55 if side == "L" else -0.55, 0.3, 0.8))
    return out
