"""Muscle packing: the muscles fill the space between the bones, the organs and the deep fascia, as a real cross-section does.

Each muscle is routed as a tube (`muscles.py`) with its data volume; between the tubes lie gaps the fat would fill, and the
muscle layer reads as strings. Packing grows every muscle from its own voxels (its tube field below zero) into the
compartment, the voxels inside the fascia (`domain`) and outside every bone and organ (`exclude`), within `max_grow` mm of a
seed: a compartment voxel takes the label of its nearest seed voxel (Euclidean distance transform with indices), so two
neighbours meet on their Voronoi face. A voxel two tubes claim goes to the one with the lower value; a seed outside the
compartment (a tube poking through bone or the fascia) is dropped. Each muscle's label mask becomes a smooth signed
distance (mm, negative inside, half-voxel corrected, lightly Gaussian-smoothed so interfaces are flat planes, not stairs) on
a `field.Grid` cropped to the mask's box. Measures: the voxel count × voxel volume of each muscle before (`seeds_mm3`, the
tube) and after (`volumes_mm3`) packing, and the seconds each stage took."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field as dc_field
from os import cpu_count
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from scipy import ndimage

from . import field as F

POINTS_PER_PASS = 1 << 22  # points handed to one field evaluation (bounds the memory of a block)
CROP_PAD = 3  # voxels around a muscle's box, so its signed distance is positive at the crop's edge
SMOOTH_SIGMA = 0.6  # voxels: the Gaussian on the signed distance


@dataclass
class Packed:
    nodes: dict[str, F.Node]  # muscle id → packed field (F.Grid, world, signed distance mm, smooth)
    volumes_mm3: dict[str, float]  # packed volume per muscle
    seeds_mm3: dict[str, float]  # the tube volume each started from
    grid: Any  # (labels int32 grid, lo, h): -1 none, else index into `order`; a list of them when packed in regions
    order: list[str]
    seconds: dict[str, float] = dc_field(default_factory=dict)


def _box(node: F.Node, lo: np.ndarray, h: float, shape: tuple[int, int, int], pad: float = 0.0):
    """The voxel index range [i0, i1) per axis a node's bounds cover (clipped to the grid), or None when it misses it."""
    blo, bhi = node.bounds()
    blo = blo.numpy().astype(np.float64) - pad
    bhi = bhi.numpy().astype(np.float64) + pad
    i0 = np.maximum(np.floor((blo - lo) / h).astype(np.int64), 0)
    i1 = np.minimum(np.ceil((bhi - lo) / h).astype(np.int64) + 1, np.asarray(shape))
    if np.any(i1 <= i0):
        return None
    return i0, i1


def _values(node: F.Node, lo: np.ndarray, h: float, i0: np.ndarray, i1: np.ndarray) -> np.ndarray:
    """The node's field on the voxel nodes of the box [i0, i1), in x-slabs so the points stay bounded."""
    n = i1 - i0
    out = np.empty(tuple(n), dtype=np.float32)
    ys = torch.arange(int(i0[1]), int(i1[1]), dtype=torch.float64) * h + float(lo[1])
    zs = torch.arange(int(i0[2]), int(i1[2]), dtype=torch.float64) * h + float(lo[2])
    Y, Z = torch.meshgrid(ys, zs, indexing="ij")
    yz = torch.stack([Y, Z], -1).reshape(-1, 2).to(torch.float32)
    step = max(1, POINTS_PER_PASS // max(1, yz.shape[0]))
    for a in range(0, int(n[0]), step):
        b = min(int(n[0]), a + step)
        xs = (torch.arange(int(i0[0]) + a, int(i0[0]) + b, dtype=torch.float64) * h + float(lo[0])).to(torch.float32)
        pts = torch.cat([
            xs[:, None, None].expand(-1, yz.shape[0], 1),
            yz[None].expand(xs.shape[0], -1, -1),
        ], -1).reshape(-1, 3)
        with torch.no_grad():
            v = F.evaluate(node, pts)
        out[a:b] = v.reshape(b - a, int(n[1]), int(n[2])).numpy()
    return out


def _inside(node: F.Node, lo: np.ndarray, h: float, i0: np.ndarray, i1: np.ndarray, block: int = 4, lip: float = 1.6) -> np.ndarray:
    """Where the node is negative on the voxel nodes of the box [i0, i1): a `block`³ group of voxels is decided by one value
    at its centre when that value is further from zero than the group's half diagonal (× `lip`, the field being only near
    1-Lipschitz); only the groups near the surface are evaluated voxel by voxel (a body's box is mostly deep tissue or air)."""
    n = (i1 - i0).astype(np.int64)
    nb = -(-n // block)
    out = np.zeros(tuple(n), dtype=bool)
    centre = lambda k, axis: (i0[axis] + k * block + (block - 1) / 2.0) * h + float(lo[axis])
    cx = torch.tensor([centre(k, 0) for k in range(nb[0])], dtype=torch.float64)
    cy = torch.tensor([centre(k, 1) for k in range(nb[1])], dtype=torch.float64)
    cz = torch.tensor([centre(k, 2) for k in range(nb[2])], dtype=torch.float64)
    X, Y, Z = torch.meshgrid(cx, cy, cz, indexing="ij")
    cpts = torch.stack([X, Y, Z], -1).reshape(-1, 3).to(torch.float32)
    margin = lip * 0.5 * math.sqrt(3.0) * block * h
    with torch.no_grad():
        d = torch.cat([F.evaluate(node, cpts[k:k + POINTS_PER_PASS], margin * 2.0) for k in range(0, cpts.shape[0], POINTS_PER_PASS)]).numpy()
    d = d.reshape(tuple(nb))
    sure_in = d < -margin
    unsure = np.abs(d) <= margin
    for bx, by, bz in np.argwhere(sure_in):
        out[bx * block:(bx + 1) * block, by * block:(by + 1) * block, bz * block:(bz + 1) * block] = True
    blocks = np.argwhere(unsure)
    if len(blocks):
        o = np.arange(block)
        ox, oy, oz = np.meshgrid(o, o, o, indexing="ij")
        offs = np.stack([ox, oy, oz], -1).reshape(-1, 3)
        for k in range(0, len(blocks), max(1, POINTS_PER_PASS // len(offs))):
            chunk = blocks[k:k + max(1, POINTS_PER_PASS // len(offs))]
            idx = (chunk[:, None, :] * block + offs[None]).reshape(-1, 3)
            idx = idx[(idx < n[None]).all(1)]
            pts = torch.from_numpy(((idx + i0[None]) * h + lo[None]).astype(np.float32))
            with torch.no_grad():
                v = F.evaluate(node, pts, 2.0 * h).numpy()
            out[idx[:, 0], idx[:, 1], idx[:, 2]] = v < 0
    return out


def _signed(mask: np.ndarray, h: float) -> np.ndarray:
    """A mask's signed distance in mm (negative inside, half-voxel corrected), lightly smoothed."""
    d_out = ndimage.distance_transform_edt(~mask, sampling=h)
    d_in = ndimage.distance_transform_edt(mask, sampling=h)
    sd = np.where(mask, -(d_in - h / 2.0), d_out - h / 2.0).astype(np.float32)
    return ndimage.gaussian_filter(sd, SMOOTH_SIGMA).astype(np.float32)


def _span(lo: np.ndarray, hi: np.ndarray, origin: np.ndarray, h: float, full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lattice nodes [i0, i1) a world box [lo, hi) holds: boxes sharing a face split its nodes without overlap or gap."""
    i0 = np.clip(np.ceil((np.asarray(lo, np.float64) - origin) / h - 1e-9).astype(np.int64), 0, full)
    i1 = np.clip(np.ceil((np.asarray(hi, np.float64) - origin) / h - 1e-9).astype(np.int64), 0, full)
    return i0, i1


def _region(muscles: Mapping[str, Any], order: list[str], domain: F.Node, exclude: Sequence[F.Node], lo: np.ndarray, h: float,
            shape: tuple[int, int, int], core: tuple[np.ndarray, np.ndarray], max_grow: float, seeds_mm3: dict[str, float],
            seconds: dict[str, float], progress, tag: str) -> np.ndarray:
    """One grid's labels: the compartment, the seeds (counted in `core`, the index box this grid owns) and the fill."""
    zero = np.zeros(3, dtype=np.int64)
    full = np.asarray(shape, dtype=np.int64)
    c0, c1 = core

    # the compartment: inside the fascia, outside bones and organs
    t0 = time.perf_counter()
    inside = _inside(domain, lo, h, zero, full)
    for node in exclude:
        box = _box(node, lo, h, shape)
        if box is None:
            continue
        i0, i1 = box
        sl = tuple(slice(int(a), int(b)) for a, b in zip(i0, i1))
        inside[sl] &= ~_inside(node, lo, h, i0, i1)
    seconds["compartment"] = seconds.get("compartment", 0.0) + time.perf_counter() - t0

    # the seeds: each muscle's own voxels inside the compartment; a doubly claimed voxel goes to the lower value
    t0 = time.perf_counter()
    labels = np.full(shape, -1, dtype=np.int32)
    n = len(order)
    for k, mid in enumerate(order):
        if progress:
            progress(f"packing{tag}: seeds", k, n)
        node = muscles[mid].node
        box = _box(node, lo, h, shape)
        if box is None:
            continue
        i0, i1 = box
        sl = tuple(slice(int(a), int(b)) for a, b in zip(i0, i1))
        vals = _values(node, lo, h, i0, i1)
        tube = vals < 0
        a0, a1 = np.maximum(i0, c0), np.minimum(i1, c1)
        if np.all(a1 > a0):
            own = tuple(slice(int(a - b), int(c - b)) for a, c, b in zip(a0, a1, i0))
            seeds_mm3[mid] = seeds_mm3.get(mid, 0.0) + float(tube[own].sum()) * h ** 3
        mine = tube & inside[sl]
        held = labels[sl]
        clash = mine & (held >= 0)
        if clash.any():
            idx = np.argwhere(clash)
            pts = torch.as_tensor((idx + i0) * h + lo, dtype=torch.float32)
            theirs = np.empty(len(idx), dtype=np.float32)
            owners = held[clash]
            for o in np.unique(owners):
                sel = owners == o
                with torch.no_grad():
                    theirs[sel] = F.evaluate(muscles[order[int(o)]].node, pts[torch.as_tensor(sel)]).numpy()
            win = vals[clash] < theirs
            mine[tuple(idx.T)] = win
        held[mine] = k
    if progress:
        progress(f"packing{tag}: seeds", n, n)
    seconds["seeds"] = seconds.get("seeds", 0.0) + time.perf_counter() - t0

    # the fill: every compartment voxel within `max_grow` of a seed takes its nearest seed's label
    t0 = time.perf_counter()
    if progress:
        progress(f"packing{tag}: fill", 0, 1)
    seed = labels >= 0
    if seed.any():
        dist, near = ndimage.distance_transform_edt(~seed, sampling=h, return_distances=True, return_indices=True)
        reach = inside & (dist <= max_grow)
        del dist
        flat = np.ravel_multi_index(tuple(near.astype(np.int64)), shape)
        del near
        filled = labels.reshape(-1)[flat]
        del flat
        labels = np.where(reach, filled, -1).astype(np.int32)
        del filled, reach
    if progress:
        progress(f"packing{tag}: fill", 1, 1)
    seconds["fill"] = seconds.get("fill", 0.0) + time.perf_counter() - t0
    return labels


def pack_muscles(muscles: Mapping[str, Any], domain: F.Node, exclude: Sequence[F.Node], *, voxel: float = 2.0,
                 max_grow: float = 30.0, regions: Sequence[tuple[Any, Any]] | None = None, overlap: float | None = None,
                 progress: Callable[[str, int, int], None] | None = None,
                 packed: Callable[[int, np.ndarray, np.ndarray, float], None] | None = None) -> Packed:
    """Pack `muscles` (id → Muscle) into the compartment: inside `domain`, outside every `exclude` node, within `max_grow` mm
    of a muscle's own tube.

    `regions` (world boxes (lo, hi) that tile the domain without overlap) split the work so no grid spans the whole body: each
    box is packed on its own grid of one shared lattice, widened by `overlap` mm (default `max_grow`) so the fill near its faces
    sees the seeds beyond them, and keeps only its own voxels; each muscle's mask is assembled from every box's voxels before
    its field is made, so a muscle crossing a face is one seamless field. `packed(r, labels, lo, h)` hears each region's labels
    (its widened grid, origin `lo`) as soon as they are filled."""
    h = float(voxel)
    seconds: dict[str, float] = {}
    order = list(muscles)
    n = len(order)
    dlo, dhi = domain.bounds()
    origin = dlo.numpy().astype(np.float64)
    top = dhi.numpy().astype(np.float64)
    full = np.asarray([int(math.ceil((top[i] - origin[i]) / h)) + 1 for i in range(3)], dtype=np.int64)
    margin = int(math.ceil((max_grow if overlap is None else overlap) / h))
    boxes_world = [(origin, origin + full * h)] if regions is None else regions
    seeds_mm3: dict[str, float] = {mid: 0.0 for mid in order}

    # every region's labels on its widened grid; `parts` keeps (labels, grid start, own start, own stop) in lattice indices
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for r, (blo, bhi) in enumerate(boxes_world):
        c0, c1 = _span(blo, bhi, origin, h, full)
        if np.any(c1 <= c0):
            continue
        g0 = np.maximum(c0 - margin, 0) if regions is not None else c0
        g1 = np.minimum(c1 + margin, full) if regions is not None else c1
        shape = tuple(int(v) for v in g1 - g0)
        tag = "" if regions is None else f" {r + 1}/{len(boxes_world)}"
        labels = _region(muscles, order, domain, exclude, origin + g0 * h, h, shape, (c0 - g0, c1 - g0), max_grow, seeds_mm3,
                         seconds, progress, tag)
        parts.append((labels, g0, c0, c1))
        if packed is not None:
            packed(r, labels, origin + g0 * h, h)

    # each muscle's lattice box over the voxels the regions own
    t0 = time.perf_counter()
    lo_k = np.full((n, 3), np.iinfo(np.int64).max, dtype=np.int64)
    hi_k = np.full((n, 3), np.iinfo(np.int64).min, dtype=np.int64)
    for labels, g0, c0, c1 in parts:
        own = labels[tuple(slice(int(a - g), int(b - g)) for a, b, g in zip(c0, c1, g0))]
        for k, sl in enumerate(ndimage.find_objects(own + 1, max_label=n)):
            if sl is None:
                continue
            lo_k[k] = np.minimum(lo_k[k], [s.start + int(c) for s, c in zip(sl, c0)])
            hi_k[k] = np.maximum(hi_k[k], [s.stop + int(c) for s, c in zip(sl, c0)])
    pad = CROP_PAD

    def one(k: int):
        if lo_k[k, 0] > hi_k[k, 0]:
            return None
        start, stop = lo_k[k] - pad, hi_k[k] + pad
        mask = np.zeros(tuple(int(v) for v in stop - start), dtype=bool)
        for labels, g0, c0, c1 in parts:
            a0, a1 = np.maximum(c0, start), np.minimum(c1, stop)
            if np.any(a1 <= a0):
                continue
            src = tuple(slice(int(a - g), int(b - g)) for a, b, g in zip(a0, a1, g0))
            dst = tuple(slice(int(a - s), int(b - s)) for a, b, s in zip(a0, a1, start))
            mask[dst] = labels[src] == k
        return mask, origin + start * h, int(mask.sum())

    workers = max(1, min(cpu_count() or 1, 16))
    with ThreadPoolExecutor(workers) as pool:
        crops = list(pool.map(one, range(n)))
        fields = list(pool.map(lambda c: None if c is None else _signed(c[0], h), crops))
    nodes: dict[str, F.Node] = {}
    volumes: dict[str, float] = {}
    for k, mid in enumerate(order):
        c = crops[k]
        if c is None:
            volumes[mid] = 0.0
            continue
        mask, at, count = c
        nodes[mid] = F.Grid(torch.as_tensor(fields[k]), at, h, name=mid)
        volumes[mid] = count * h ** 3
    seconds["fields"] = time.perf_counter() - t0

    grids = [(labels, origin + g0 * h, h) for labels, g0, _, _ in parts]
    return Packed(nodes=nodes, volumes_mm3=volumes, seeds_mm3=seeds_mm3, grid=grids[0] if len(grids) == 1 else grids,
                  order=order, seconds=seconds)
