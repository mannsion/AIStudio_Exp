"""`orbit_cameras` (CPU): where the camera stood for every frame of a 360° orbit filmed around the person (MiniMax H3 with the
360 orbit LoRA, first and last frame the hero): its azimuth about the body, measured from the frames' silhouettes against the
shell's (`OrbitCamerasParams` / `OrbitCamerasResult`).

The orbit keeps the hero camera's height, distance and lens and turns it about the body's vertical axis, so each frame is the
hero camera turned by one angle. Every frame is matted from its backdrop row by row (each row's backdrop is the colour at its
two ends, so a floor, a horizon or a lighter wall stays backdrop), by CIE Lab distance with lightness weighed down (a shadow on
the floor is only darker; skin, even unlit, has its colour), keeping the largest piece and every piece of a size beside it, holes
filled. The shell's silhouette is cast every `step` degrees through the turned hero camera. Both are
compared at the person's own scale (each cropped to its outline and set to one height), so a camera that drifts nearer or
further, or a person a little off centre, still matches. A body's outline cannot tell the front from the back (nor, beside
a profile, 80° from 100°), so the whole turn is solved at once (Viterbi over the angle grid): each frame's outline IoU
within `window` degrees of where an even orbit would be by then, the first frame at the hero's own angle, and a smooth turn
(each step costs `smooth` times its squared difference from the even orbit's step, in steps; a step back costs like a jump).
Both ways round are solved; the way whose frames match better is the orbit's (the margin says by how much). Angles are
refined between grid steps and reported in the engine's convention (the camera at (sin a, ., cos a): 90 sees the person's
left). A contact sheet (`orbit.sheet.png`: each frame with its own outline in magenta and the fitted shell's in cyan)
is announced as it is written.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from anatomy.gpu.camera import focal_px, to_world
from anatomy.job import Job
from anatomy.live import Feed
from anatomy.mesh import load_mesh
from anatomy.ops.raycast import make_scene, png_bytes

OP = "orbit_cameras"

STEP_DEG = 2.0
WINDOW_DEG = 40.0
SMOOTH = 0.08                # the cost of a step one even step away from the even orbit's (an IoU is 0 to 1)
CAST_LONGEST = 192           # px: the longest side the silhouettes are cast and compared at
CANON = 128                  # px: every outline is set to this height (and this width of canvas) to be compared
BORDER = 8                   # px at each end of a row that tell the backdrop's colour there
MATTE_DE = 10.0              # the least (lightness-weighed) CIE Lab distance from the backdrop that is the person
MATTE_LIGHTNESS = 0.4        # how much a lightness difference counts against a colour difference
MATTE_KEEP = 0.02            # pieces at least this share of the largest stay (a hand or a head the outline cut off), specks go
SHEET_TILE = 120
SHEET_COLUMNS = 12


def _check(params: dict[str, Any]) -> tuple[str, dict[str, Any], list[str], float, float]:
    mesh = params.get("mesh")
    if not isinstance(mesh, str):
        raise ValueError("The orbit_cameras params need mesh, the uploaded GLB's name.")
    camera = params.get("camera")
    if not isinstance(camera, dict) or not isinstance(camera.get("toWorld"), list) or len(camera["toWorld"]) != 16:
        raise ValueError("The orbit_cameras params need camera, the hero camera the orbit starts from.")
    fov = camera.get("fovX")
    if not isinstance(fov, (int, float)) or not 0.0 < fov < math.pi:
        raise ValueError("The orbit camera needs fovX in (0, pi) radians.")
    frames = params.get("frames")
    if not isinstance(frames, list) or len(frames) < 8 or not all(isinstance(name, str) for name in frames):
        raise ValueError("The orbit_cameras params need at least eight frames, by their uploaded names.")
    step = float(params.get("step", STEP_DEG))
    window = float(params.get("window", WINDOW_DEG))
    smooth = float(params.get("smooth", SMOOTH))
    if not 0.25 <= step <= 10.0 or not step < window <= 90.0:
        raise ValueError("step must be 0.25 to 10 degrees and window more than step, at most 90.")
    if not 0.0 <= smooth <= 10.0:
        raise ValueError("smooth must be 0 to 10.")
    return mesh, camera, list(frames), step, window, smooth


def _rgb(path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), np.uint8)


def matte(rgb: np.ndarray) -> np.ndarray:
    """The person in a frame (bool): pixels far from their row's backdrop (the median of the row's two ends) in CIE Lab with lightness
    weighed down, the largest piece and every piece at least MATTE_KEEP of it, holes filled."""
    from scipy import ndimage
    from skimage.color import rgb2lab

    lab = rgb2lab(rgb)
    ends = np.concatenate([lab[:, :BORDER], lab[:, -BORDER:]], axis=1)
    backdrop = np.median(ends, axis=1)[:, None, :]
    weight = np.array([MATTE_LIGHTNESS, 1.0, 1.0])
    distance = np.linalg.norm((lab - backdrop) * weight, axis=-1)
    edge = np.linalg.norm((ends - backdrop) * weight, axis=-1)
    spread = float(np.median(np.abs(edge - np.median(edge)))) * 1.4826
    person = distance > max(MATTE_DE, float(np.median(edge)) + 4.0 * spread)
    person = ndimage.binary_opening(person, iterations=1)
    labels, count = ndimage.label(person)
    if count == 0:
        return person
    sizes = np.asarray(ndimage.sum(person, labels, index=np.arange(1, count + 1)))
    kept = 1 + np.flatnonzero(sizes >= MATTE_KEEP * sizes.max())
    return ndimage.binary_fill_holes(np.isin(labels, kept))


def turned(camera: dict[str, Any], azimuth_deg: float, pivot: np.ndarray, width: int, height: int) -> dict[str, Any]:
    """The camera turned by `azimuth_deg` about the vertical axis through `pivot`, at another image size (same field of view)."""
    a = math.radians(azimuth_deg)
    c, s = math.cos(a), math.sin(a)
    turn = np.eye(4)
    turn[:3, :3] = [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
    move, back = np.eye(4), np.eye(4)
    move[:3, 3] = pivot
    back[:3, 3] = -pivot
    matrix = move @ turn @ back @ to_world(camera)
    return {**camera, "toWorld": matrix.reshape(-1).tolist(), "width": int(width), "height": int(height)}


def silhouette(scene: Any, camera: dict[str, Any]) -> np.ndarray:
    import open3d as o3d

    w, h = int(camera["width"]), int(camera["height"])
    f = focal_px(camera)
    j, i = np.mgrid[0:h, 0:w].astype(np.float64)
    local = np.stack([(i + 0.5 - 0.5 * w) / f, -(j + 0.5 - 0.5 * h) / f, -np.ones((h, w))], axis=-1).reshape(-1, 3)
    c2w = to_world(camera)
    direction = local @ c2w[:3, :3].T
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    rays = np.concatenate([np.broadcast_to(c2w[:3, 3], direction.shape), direction], axis=1).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    return np.isfinite(t).reshape(h, w)


def resample(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = mask.shape
    ys = np.minimum(h - 1, ((np.arange(height) + 0.5) * h / height).astype(np.int64))
    xs = np.minimum(w - 1, ((np.arange(width) + 0.5) * w / width).astype(np.int64))
    return mask[np.ix_(ys, xs)]


def canonical(mask: np.ndarray) -> np.ndarray:
    """The outline cropped to its rows and set to CANON rows high (aspect kept), its centre of area at the middle of a CANON-wide
    canvas (the hands, which reach furthest out, would move a box's middle), grown by a pixel so a limb a pixel off still overlaps;
    empty stays empty."""
    from scipy import ndimage

    out = np.zeros((CANON, CANON), bool)
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return out
    top, bottom = rows[0], rows[-1] + 1
    k = CANON / (bottom - top)
    width = max(1, int(round(mask.shape[1] * k)))
    piece = resample(mask[top:bottom], width, CANON)
    middle = float(np.nonzero(piece)[1].mean())
    x0 = int(round(CANON / 2 - middle))
    lo, hi = max(0, x0), min(CANON, x0 + width)
    if hi > lo:
        out[:, lo:hi] = piece[:, lo - x0:hi - x0]
    return ndimage.binary_dilation(out)


def ious(frames: np.ndarray, shells: np.ndarray) -> np.ndarray:
    """(frames, angles) IoU of canonical outlines."""
    a = frames.reshape(len(frames), -1).astype(np.float32)
    b = shells.reshape(len(shells), -1).astype(np.float32)
    both = a @ b.T
    either = a.sum(1)[:, None] + b.sum(1)[None, :] - both
    return np.where(either > 0, both / np.maximum(either, 1.0), 0.0)


def follow(table: np.ndarray, angles: np.ndarray, direction: int, window: float, smooth: float = SMOOTH) -> tuple[np.ndarray, np.ndarray]:
    """The whole turn going `direction` round (Viterbi): each frame's angle and its IoU (see the module docstring)."""
    count, size = table.shape
    even = 360.0 / (count - 1)
    unary = 1.0 - table.astype(np.float64)
    for index in range(count):
        expected = (direction * 360.0 * index / (count - 1)) % 360.0
        gap = np.abs((angles - expected + 180.0) % 360.0 - 180.0)
        unary[index, gap > window] = np.inf
    unary[0, np.abs((angles + 180.0) % 360.0 - 180.0) > 1e-9] = np.inf  # the first frame is the hero
    delta = ((angles[None, :] - angles[:, None]) * direction) % 360.0
    delta = np.where(delta > 180.0, delta - 360.0, delta)
    turn = smooth * ((delta - even) / even) ** 2
    cost = unary[0].copy()
    back = np.zeros((count, size), np.int64)
    for index in range(1, count):
        total = cost[:, None] + turn
        back[index] = np.argmin(total, axis=0)
        cost = total[back[index], np.arange(size)] + unary[index]
    path = [int(np.argmin(cost))]
    for index in range(count - 1, 0, -1):
        path.append(int(back[index, path[-1]]))
    path.reverse()
    best = np.array([_refined(table[index], angles, pick) for index, pick in enumerate(path)])
    value = np.array([table[index, pick] for index, pick in enumerate(path)])
    return best, value


def _refined(row: np.ndarray, angles: np.ndarray, pick: int) -> float:
    """The peak between grid angles (a parabola through the best angle and its two neighbours)."""
    n = len(angles)
    step = float(angles[1] - angles[0])
    y0, y1, y2 = row[(pick - 1) % n], row[pick], row[(pick + 1) % n]
    bend = y0 - 2.0 * y1 + y2
    shift = 0.0 if bend >= 0 else float(np.clip(0.5 * (y0 - y2) / bend, -0.5, 0.5))
    return float((angles[pick] + shift * step) % 360.0)


def _edge(mask: np.ndarray) -> np.ndarray:
    inside = np.pad(mask, 1)
    core = inside[1:-1, 1:-1]
    return core & ~(inside[:-2, 1:-1] & inside[2:, 1:-1] & inside[1:-1, :-2] & inside[1:-1, 2:])


def sheet(frames: list[np.ndarray], masks: list[np.ndarray], fits: list[np.ndarray]) -> np.ndarray:
    """Every frame small, its own outline in magenta and the fitted shell's in cyan."""
    rows = math.ceil(len(frames) / SHEET_COLUMNS)
    out = np.full((rows * SHEET_TILE, SHEET_COLUMNS * SHEET_TILE, 3), 40, np.uint8)
    for index, (rgb, own, fit) in enumerate(zip(frames, masks, fits)):
        h, w = rgb.shape[:2]
        k = SHEET_TILE / max(h, w)
        tw, th = max(1, int(w * k)), max(1, int(h * k))
        ys = np.minimum(h - 1, ((np.arange(th) + 0.5) / k).astype(np.int64))
        xs = np.minimum(w - 1, ((np.arange(tw) + 0.5) / k).astype(np.int64))
        tile = rgb[np.ix_(ys, xs)].copy()
        tile[_edge(resample(own, tw, th))] = (255, 0, 170)
        tile[_edge(resample(fit, tw, th))] = (0, 200, 255)
        r, c = divmod(index, SHEET_COLUMNS)
        out[r * SHEET_TILE:r * SHEET_TILE + th, c * SHEET_TILE:c * SHEET_TILE + tw] = tile
    return out


def run(job: Job) -> dict[str, Any]:
    started = time.monotonic()
    mesh, camera, names, step, window, smooth = _check(job.params)
    feed = Feed(job)
    feed.step("orbit", "Reading the frames", 0, len(names))
    frames = [_rgb(job.input(name)) for name in names]
    height, width = frames[0].shape[:2]
    if any(frame.shape[:2] != (height, width) for frame in frames):
        raise ValueError("Every frame of the orbit must be the same size.")
    masks = []
    for index, frame in enumerate(frames):
        masks.append(matte(frame))
        job.progress("matte", index + 1, len(frames))
    empty = [names[i] for i, mask in enumerate(masks) if mask.sum() < 0.002 * mask.size]
    if empty:
        raise ValueError(f"No person stands out from the backdrop in {', '.join(empty[:4])}.")

    vertices, faces = load_mesh(job.input(mesh))
    scene = make_scene(vertices, faces)
    pivot = np.array([0.5 * (vertices[:, 0].min() + vertices[:, 0].max()), 0.0, 0.5 * (vertices[:, 2].min() + vertices[:, 2].max())])
    k = CAST_LONGEST / max(width, height)
    cw, ch = max(8, int(round(width * k))), max(8, int(round(height * k)))
    angles = np.arange(0.0, 360.0, step)
    feed.step("orbit", "Casting the shell all the way round", 0, len(angles))
    shells = []
    for index, angle in enumerate(angles):
        shells.append(canonical(silhouette(scene, turned(camera, float(angle), pivot, cw, ch))))
        if index % 10 == 0:
            job.progress("silhouettes", index + 1, len(angles))
    table = ious(np.stack([canonical(resample(mask, cw, ch)) for mask in masks]), np.stack(shells))

    feed.step("orbit", "Following the turn", 0, 2)
    ways = {d: follow(table, angles, d, window, smooth) for d in (1, -1)}
    score = {d: float(ways[d][1].mean()) for d in (1, -1)}
    direction = 1 if score[1] >= score[-1] else -1
    azimuths, value = ways[direction]
    margin = abs(score[1] - score[-1])
    feed.log(f"{len(names)} frames; the camera goes {'left' if direction == 1 else 'right'} round (IoU {score[direction]:.3f} against "
             f"{score[-direction]:.3f} the other way); worst frame IoU {value.min():.3f}")

    fits = [resample(silhouette(scene, turned(camera, float(a), pivot, cw, ch)), width, height) for a in azimuths]
    job.output("orbit.sheet.png").write_bytes(png_bytes(sheet(frames, masks, fits)))
    feed.picture("orbit.sheet.png", "orbit", None)
    feed.measured([{"id": "orbitIou", "on": None, "value": float(value.mean())}, {"id": "orbitMargin", "on": None, "value": margin}])
    feed.step("orbit", "Fitted", 2, 2)
    feed.flush()
    return {
        "frames": [{"index": i, "name": names[i], "azimuthDeg": round(float(azimuths[i]), 2), "iou": round(float(value[i]), 4)} for i in range(len(names))],
        "direction": direction, "meanIou": round(score[direction], 4), "margin": round(margin, 4), "sheet": "orbit.sheet.png",
        "pivot": [round(float(pivot[0]), 5), 0.0, round(float(pivot[2]), 5)],
        "seconds": round(time.monotonic() - started, 3),
    }
