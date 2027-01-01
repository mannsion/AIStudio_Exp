"""Hair as strands grown from follicles on the finished skin: the scalp, the brows, the lashes and the pubic hair. No groom, no template: every strand starts where a ray from the head's own chart
(or a surface sample) meets the skin, leaves along a field written from measured directions and falls under its own weight, kept outside the skin by a ray test.

Counts follow what a path tracer needs, not the real number of hairs (a scalp has about 100 000 hairs; children are interpolated around guides, as real hair clumps): about 120 000 scalp strands,
600 per brow, 140 upper and 65 lower lashes per eye. Brow and lash lengths and angles from the clinical literature on them (recalled, design values). Output is one set of polylines the Blender
tool draws as curves with a melanin hair shader: `points` (p, 3) mm, `counts` (s,), `radius` (p,) mm, `kind` (s,): 0 scalp, 1 brow, 2 lash, 3 pubic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

SCALP, BROW, LASH, PUBIC = 0, 1, 2, 3
R0 = 110.0
TRICHION_MM = 50.0     # the hairline above the glabella, at the midline
ON_HEAD, IN_TAIL = 18, 12
TIE_OFF_SKIN_MM = 12.0
TAIL_RADIUS_MM = 15.0
TAIL_FROM_MM = 60.0


@dataclass
class HeadPoints:
    """What the hair needs of the head, from the head stage."""
    center: np.ndarray
    y_g: float
    z_g: float
    y_n: float
    y_me: float
    eye_center: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    skull_top: float

    @property
    def crown_z(self) -> float:
        """Over the ears, front to back: the hair's plan is measured from the face, whatever the head's chart does."""
        return self.z_g - 96.0


class Skin:
    """Ray tests against the closed skin."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray) -> None:
        import open3d as o3d

        self.o3d = o3d
        self.vertices, self.faces = vertices, faces
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.core.Tensor(vertices.astype(np.float32)), o3d.core.Tensor(faces.astype(np.uint32)))

    def out_from(self, origin: np.ndarray, directions: np.ndarray) -> np.ndarray:
        """The first skin along each ray from an inside point; inf where nothing is hit."""
        rays = np.concatenate([np.broadcast_to(origin, directions.shape), directions], axis=1).astype(np.float32)
        return self.scene.cast_rays(self.o3d.core.Tensor(rays))["t_hit"].numpy().astype(np.float64)

    def nearest(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        found = self.scene.compute_closest_points(self.o3d.core.Tensor(points.astype(np.float32)))
        return found["points"].numpy().astype(np.float64), found["primitive_normals"].numpy().astype(np.float64)

    def depth(self, points: np.ndarray, normals_hint: np.ndarray | None = None) -> np.ndarray:
        """Signed distance by the nearest triangle's normal: negative inside."""
        closest, normal = self.nearest(points)
        d = points - closest
        return np.linalg.norm(d, axis=1) * np.where((d * normal).sum(axis=1) >= 0.0, 1.0, -1.0)


def _dirs(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    theta, phi = u / R0, v / R0
    c = np.cos(phi)
    return np.stack([c * np.sin(theta), np.sin(phi), c * np.cos(theta)], axis=1)


def _chart_of(p: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = p - center
    return R0 * np.arctan2(d[:, 0], d[:, 2]), R0 * np.arctan2(d[:, 1], np.hypot(d[:, 0], d[:, 2]))


def scalp_roots(skin: Skin, head: HeadPoints, guides: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Follicles over the scalp, even per area of skin: sampled uniform on the sphere of directions, kept above the hairline and the nape."""
    want = guides * 8
    want = want * 3
    z = rng.uniform(-0.5, 1.0, want)
    a = rng.uniform(-math.pi, math.pi, want)
    s = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    dirs = np.stack([s * np.sin(a), z, s * np.cos(a)], axis=1)
    t = skin.out_from(head.center, dirs)
    ok = np.isfinite(t)
    p = head.center + dirs[ok] * t[ok, None]
    x, y, zz = p[:, 0], p[:, 1], p[:, 2]
    # the hairline: the forehead's top at the trichion, rounding down over the temples to the sideburn, then in front of the ear and round behind it to the nape
    brow_side = np.abs(x)
    front = zz > head.crown_z + 25.0
    line = head.y_g + TRICHION_MM * (1.0 - (brow_side / 68.0) ** 3.2)
    keep = np.where(front, y > line, y > head.y_n - 8.0 - 0.45 * np.clip(head.crown_z + 25.0 - zz, 0.0, 120.0))
    # not on the ears
    ears = (np.abs(x) > 72.0) & (y < head.y_n + 8.0) & (y > head.y_n - 62.0) & (zz < head.crown_z + 32.0) & (zz > head.crown_z - 44.0)
    keep &= ~ears
    p, travel, along = p[keep], t[ok][keep], dirs[ok][keep]
    _, normal = skin.nearest(p)
    # even per area of skin: a ray's cone covers more skin the further it goes and the more slantingly it meets it, so without this the forehead's hairline is sparse and the crown dense
    area = travel ** 2 / np.maximum(np.abs((along * normal).sum(axis=1)), 0.2)
    chosen = rng.uniform(0.0, 1.0, len(p)) < area / float(np.percentile(area, 99.5))
    p, normal = p[chosen], normal[chosen]
    pick = rng.permutation(len(p))[:guides]
    return p[pick], normal[pick]


def _tie_point(skin: Skin, head: HeadPoints) -> np.ndarray:
    """Where the hair is gathered: on the back of the head, at the height of the ear's lobe."""
    y = head.y_n - 58.0
    origin = np.array([[0.0, y, head.crown_z - 400.0]], np.float64)
    rays = np.concatenate([origin, [[0.0, 0.0, 1.0]]], axis=1).astype(np.float32)
    t = float(skin.scene.cast_rays(skin.o3d.core.Tensor(rays))["t_hit"].numpy()[0])
    return np.array([0.0, y, head.crown_z - 400.0 + t - TIE_OFF_SKIN_MM])


def _grow_guides(skin: Skin, head: HeadPoints, roots: np.ndarray, normals: np.ndarray, length_mm: float, rng: np.random.Generator) -> np.ndarray:
    """Worn in a low tail, so nothing lies over the face, the neck or the shoulders: each guide runs over the skin to the tie, passing above and behind the ear, then falls with the others as one tail.
    A guide is (ON_HEAD + IN_TAIL, 3)."""
    tie = _tie_point(skin, head)
    n = len(roots)
    out = np.empty((n, ON_HEAD + IN_TAIL, 3))
    out[:, 0] = roots
    p = roots.copy()
    lift = rng.uniform(1.8, 7.0, n)  # the hair has depth: some strands lie on the skin, others over them
    side = np.sign(roots[:, 0]) + (roots[:, 0] == 0.0)
    # above and behind the ear: each at its own height, so the temple's hair spreads over the side of the head and does not gather into a cable
    past_ear = np.stack([side * 66.0, head.y_n + 6.0 + 0.55 * np.maximum(roots[:, 1] - head.y_n, 0.0), np.full(n, head.crown_z - 30.0)], axis=1)
    front_of_ear = (roots[:, 2] > head.crown_z - 20.0) & (np.abs(roots[:, 0]) > 34.0) & (roots[:, 1] < head.y_n + 40.0)
    # everything else from the front of the head goes up and over the crown first: a straight line to the tie would run down over the face
    over_crown = np.stack([0.55 * roots[:, 0], np.full(n, head.skull_top - 8.0), np.full(n, head.crown_z - 30.0)], axis=1)
    from_front = (roots[:, 2] > head.crown_z - 20.0) & ~front_of_ear
    way = np.where(front_of_ear[:, None], past_ear, np.where(from_front[:, None], over_crown, tie[None, :]))
    for k in range(1, ON_HEAD):
        passed = np.linalg.norm(p - way, axis=1) < 25.0
        way[passed] = tie
        left = ON_HEAD - k
        to = way - p
        remaining = np.linalg.norm(to, axis=1) + np.linalg.norm(tie - way, axis=1)
        # the same number of steps for every strand: a long way, long steps
        step = (remaining / max(left, 1))[:, None]
        d = to / (np.linalg.norm(to, axis=1, keepdims=True) + 1e-9)
        closest, normal = skin.nearest(p)
        d = d - (d * normal).sum(axis=1, keepdims=True).clip(max=0.0) * normal * (np.linalg.norm(p - closest, axis=1) < 16.0)[:, None]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        q = p + np.minimum(step, np.linalg.norm(to, axis=1, keepdims=True) + 2.0) * d
        depth = skin.depth(q)
        under = depth < lift
        if under.any():
            _, n_q = skin.nearest(q[under])
            q[under] = q[under] + (lift[under] - depth[under])[:, None] * n_q
        out[:, k] = q
        p = q
    # the tail: a bundle at the tie, fuller below it and narrowing to its ends
    angle = rng.uniform(0.0, 2.0 * math.pi, n)
    place = np.sqrt(rng.uniform(0.0, 1.0, n))
    across = np.stack([np.cos(angle), np.sin(angle)], axis=1) * place[:, None]
    fall = max(length_mm - TAIL_FROM_MM, 60.0)
    for j in range(IN_TAIL):
        s = (j + 1) / IN_TAIL
        radius = TAIL_RADIUS_MM * (0.62 + 1.05 * math.sin(min(s * 2.6, 1.0) * 0.5 * math.pi) - 0.95 * s ** 1.6)
        wave = 2.5 * np.sin(angle + 3.5 * s)
        q = np.stack([tie[0] + across[:, 0] * radius + wave * s, np.full(n, tie[1] - fall * s), tie[2] + across[:, 1] * radius - 6.0 * math.sin(s * math.pi) - 10.0 * s], axis=1)
        depth = skin.depth(q)
        under = depth < 3.0
        if under.any():
            _, n_q = skin.nearest(q[under])
            q[under] = q[under] + (3.0 - depth[under])[:, None] * n_q
        out[:, ON_HEAD + j] = q
    return out


def tie_band(tie: np.ndarray, rng: np.random.Generator) -> tuple[list[np.ndarray], list[int]]:
    """The band round the gathered hair: dark loops."""
    out = []
    for k in range(60):
        r = TAIL_RADIUS_MM * 0.66 + rng.uniform(0.0, 1.2)
        a = np.linspace(0.0, 2.0 * math.pi, 40) + rng.uniform(0.0, 6.0)
        y = tie[1] - 2.0 + rng.uniform(-2.5, 2.5)
        out.append(np.stack([tie[0] + r * np.cos(a), np.full_like(a, y), tie[2] + r * np.sin(a)], axis=1))
    return out, [LASH] * len(out)


def scalp(skin: Skin, head: HeadPoints, *, strands: int, length_mm: float, seed: int, guides: int = 3200) -> tuple[list[np.ndarray], list[int]]:
    """Children around guides: each child follows a guide with an offset that closes toward the tip (the strands of a lock meet) and a small wander of its own."""
    rng = np.random.default_rng(seed + 1001)
    roots, normals = scalp_roots(skin, head, guides, rng)
    guide = _grow_guides(skin, head, roots, normals, length_mm, rng)
    per = max(1, strands // max(1, len(guide)))
    n_g, pts = guide.shape[:2]
    which = np.repeat(np.arange(n_g), per)
    # offset around the root, in a disc the size of a guide's share of the scalp
    spread = rng.normal(0.0, 3.6, (len(which), 3))
    along = np.linspace(0.0, 1.0, pts)[None, :, None]
    clump = 1.0 - 0.45 * along ** 1.3
    wander = rng.normal(0.0, 0.8, (len(which), 1, 3)) * np.sin(np.pi * along * rng.uniform(0.8, 2.2, (len(which), 1, 1)))
    child = guide[which] + spread[:, None, :] * clump + wander
    # a child must not dive through the skin it lies on
    head_part = child[:, : ON_HEAD]
    flat = head_part.reshape(-1, 3)
    depth = skin.depth(flat)
    under = depth < 1.2
    if under.any():
        _, n_q = skin.nearest(flat[under])
        flat[under] = flat[under] + (1.2 - depth[under])[:, None] * n_q
    child[:, : ON_HEAD] = flat.reshape(head_part.shape)
    # the ends are uneven
    keep = ON_HEAD + (IN_TAIL * rng.uniform(0.45, 1.0, len(which)) ** 0.6).astype(int)
    band, band_kinds = tie_band(_tie_point(skin, head), rng)
    return [child[i, :keep[i]] for i in range(len(which))] + band, [SCALP] * len(which) + band_kinds


def brows(skin: Skin, head: HeadPoints, *, per_side: int, seed: int) -> tuple[list[np.ndarray], list[int]]:
    """A strip over each brow, wide at the inner end and thin at the tail, with the herringbone of real brows: upright medially, lying outward along the body, tilting down in the tail."""
    rng = np.random.default_rng(seed + 1002)
    out, kinds = [], []
    cx, cy, _ = head.eye_center
    for sign in (1.0, -1.0):
        s = rng.uniform(0.0, 1.0, per_side)
        x = 13.5 + 35.0 * s
        arch = cy + 12.5 + 5.0 * np.sin(np.pi * np.clip(s / 0.72, 0.0, 1.0) * 0.5) - 6.0 * np.clip((s - 0.72) / 0.28, 0.0, 1.0)
        width = 6.5 - 4.0 * s
        y = arch + np.clip(rng.normal(0.0, 0.3, per_side), -0.6, 0.6) * width  # densest along its middle, thinning to its edges: no hard strip
        rays_from = head.center
        target = np.stack([sign * x, y, np.full_like(x, head.crown_z + 200.0)], axis=1)
        dirs = target - rays_from
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        # find the skin at this x, y: straight back from in front of the face
        origin = np.stack([sign * x, y, np.full_like(x, 400.0)], axis=1)
        rays = np.concatenate([origin, np.tile([0.0, 0.0, -1.0], (per_side, 1))], axis=1).astype(np.float32)
        t = skin.scene.cast_rays(skin.o3d.core.Tensor(rays))["t_hit"].numpy()
        ok = np.isfinite(t)
        root = origin[ok] + np.array([0.0, 0.0, -1.0]) * t[ok, None]
        _, normal = skin.nearest(root)
        ss = s[ok]
        angle = np.radians(np.interp(ss, [0.0, 0.2, 0.7, 1.0], [80.0, 60.0, 18.0, -18.0])) + rng.normal(0.0, 0.14, len(ss))
        lie = np.stack([sign * np.cos(angle), np.sin(angle), np.zeros_like(ss)], axis=1)
        lie = lie - (lie * normal).sum(axis=1, keepdims=True) * normal
        lie /= np.linalg.norm(lie, axis=1, keepdims=True) + 1e-9
        length = rng.uniform(6.0, 9.0, len(ss))
        ts = np.linspace(0.0, 1.0, 6)[None, :]
        lift = 0.10 * normal[:, None, :] * (np.sin(np.pi * ts) * length[:, None])[:, :, None]  # brows lie close on the skin
        along = lie[:, None, :] * (ts * length[:, None])[:, :, None]
        strands = root[:, None, :] + along + lift
        out.extend(list(strands))
        kinds.extend([BROW] * len(strands))
    return out, kinds


def lashes(skin: Skin, head: HeadPoints, *, upper: int, lower: int, seed: int) -> tuple[list[np.ndarray], list[int]]:
    """Along each lid's margin: curving out and then up (upper) or down (lower)."""
    rng = np.random.default_rng(seed + 1003)
    out, kinds = [], []
    for sign in (1.0, -1.0):
        for margin, count, length, up in ((head.upper, upper, (7.0, 9.5), 1.0), (head.lower, lower, (4.0, 5.5), -1.0)):
            # in two or three uneven rows, gathered into small groups as real lashes are
            groups = rng.uniform(0.08, 0.98, count // 2 + 1)
            s = np.clip(groups[rng.integers(0, len(groups), count)] + rng.normal(0.0, 0.009, count), 0.06, 0.98)
            x = np.interp(s, np.linspace(0.0, 1.0, len(margin)), margin[:, 0])
            y = np.interp(s, np.linspace(0.0, 1.0, len(margin)), margin[:, 1])
            origin = np.stack([sign * x, y + up * rng.uniform(0.15, 0.85, count), np.full_like(x, 400.0)], axis=1)
            rays = np.concatenate([origin, np.tile([0.0, 0.0, -1.0], (count, 1))], axis=1).astype(np.float32)
            t = skin.scene.cast_rays(skin.o3d.core.Tensor(rays))["t_hit"].numpy()
            ok = np.isfinite(t)
            root = origin[ok] + np.array([0.0, 0.0, -1.0]) * t[ok, None]
            n = len(root)
            L = rng.uniform(length[0], length[1], n)
            ts = np.linspace(0.0, 1.0, 6)[None, :]
            fan = sign * (s[ok] - 0.45) * 0.55 + rng.normal(0.0, 0.03, n)
            strand = np.empty((n, 6, 3))
            strand[:, :, 0] = root[:, None, 0] + (ts * L[:, None]) * fan[:, None]
            # out from the lid and curling up: a quadratic in the sagittal plane
            strand[:, :, 2] = root[:, None, 2] + (ts * L[:, None]) * 0.75 - 0.12 * (ts ** 2 * L[:, None])
            strand[:, :, 1] = root[:, None, 1] + up * ((ts ** 2) * L[:, None] * 0.62 - 0.08 * ts * L[:, None])
            out.extend(list(strand))
            kinds.extend([LASH] * n)
    return out, kinds


def pubic(skin: Skin, commissure: np.ndarray, *, strands: int, seed: int) -> tuple[list[np.ndarray], list[int]]:
    """A soft triangle over the mons, its apex at the front of the cleft, of short curled strands: thinning toward its edges, with no line round it."""
    rng = np.random.default_rng(seed + 1004)
    t = np.sqrt(rng.uniform(0.0, 1.0, strands))
    across = rng.normal(0.0, 0.5, strands).clip(-1.25, 1.25)
    x = across * t * 46.0
    y = commissure[1] + t * 62.0 + rng.normal(0.0, 3.0, strands)
    origin = np.stack([x, y, np.full_like(x, 400.0)], axis=1)
    rays = np.concatenate([origin, np.tile([0.0, 0.0, -1.0], (strands, 1))], axis=1).astype(np.float32)
    hit = skin.scene.cast_rays(skin.o3d.core.Tensor(rays))["t_hit"].numpy()
    ok = np.isfinite(hit)
    root = origin[ok] + np.array([0.0, 0.0, -1.0]) * hit[ok, None]
    _, normal = skin.nearest(root)
    n = len(root)
    length = rng.uniform(10.0, 22.0, n)
    ts = np.linspace(0.0, 1.0, 10)[None, :]
    phase = rng.uniform(0.0, 2.0 * np.pi, n)[:, None]
    turns = rng.uniform(1.0, 2.2, n)[:, None]
    down = np.array([0.0, -1.0, 0.0])
    strand = root[:, None, :] + normal[:, None, :] * (ts * length[:, None] * 0.3)[:, :, None] + (down[None, None, :] * (ts * length[:, None] * 0.8)[:, :, None])
    curl = 2.2 * ts
    strand[:, :, 0] += curl * np.cos(phase + 2.0 * np.pi * turns * ts)
    strand[:, :, 2] += curl * np.sin(phase + 2.0 * np.pi * turns * ts) + 0.6
    return list(strand), [PUBIC] * n


def assemble(groups: list[tuple[list[np.ndarray], list[int]]]) -> dict[str, np.ndarray]:
    """One set of polylines; a strand narrows from root to tip."""
    strands = [s for g, _ in groups for s in g]
    kinds = np.array([k for _, ks in groups for k in ks], np.uint8)
    counts = np.array([len(s) for s in strands], np.int32)
    points = np.concatenate(strands).astype(np.float32) if strands else np.zeros((0, 3), np.float32)
    root_mm = np.array([0.035, 0.040, 0.045, 0.050], np.float32)[kinds] if len(kinds) else np.zeros(0, np.float32)
    tip = np.array([0.25, 0.1, 0.1, 0.25], np.float32)[kinds] if len(kinds) else np.zeros(0, np.float32)  # brows and lashes come to a fine point
    radius = np.concatenate([np.linspace(r, r * f, c, dtype=np.float32) for r, f, c in zip(root_mm, tip, counts)]) if len(counts) else np.zeros(0, np.float32)
    return {"points": points, "counts": counts, "radius": radius, "kind": kinds}


def grow(vertices: np.ndarray, faces: np.ndarray, head: HeadPoints, *, dials: Mapping[str, float], seed: int, sex: str, commissure: np.ndarray | None) -> dict[str, np.ndarray]:
    skin = Skin(vertices, faces)
    groups = []
    length = float(dials.get("length_mm", 300.0))
    count = int(dials.get("strands", 120000))
    if length > 0 and count > 0:
        groups.append(scalp(skin, head, strands=count, length_mm=length, seed=seed))
    groups.append(brows(skin, head, per_side=int(dials.get("brow", 600)), seed=seed))
    groups.append(lashes(skin, head, upper=140, lower=65, seed=seed))
    if sex == "female" and commissure is not None and float(dials.get("pubic", 1.0)) > 0:
        groups.append(pubic(skin, commissure, strands=int(4200 * float(dials.get("pubic", 1.0))), seed=seed))
    return assemble(groups)
