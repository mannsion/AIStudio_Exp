"""The 3D loose-mold shell term of `plan_mold` (docs/design.md §7.2 step 5).

A 3D guide mesh (`shell.glb`, reconstructed from the turnaround views by Pixal3D and refined by Hi3D) is aligned to our
current procedural skin mesh `(V, F_)` in the canonical millimetre frame (+Y up, +Z front, +X the subject's left) by:
  1. Metric bounding-box normalisation (stature scale + floor and mid-trunk centering),
  2. Umeyama similarity (`anatomy.math.procrustes.umeyama`) on canonical anatomical extents,
  3. Rigid Coherent Point Drift (`anatomy.math.cpd.rigid`) on deterministic surface subsamples.

Once aligned, the shell is sliced at the same 10 mm horizontal stations as our skin (`supports.Slicer`). At each station and
part (`trunk`, `thigh_L`, `thigh_R`, `shank_L`, `shank_R`, `neck`) and each of the 8 polar support directions:
  - Where 2D silhouettes could not see the part (occluded inner thighs, inner shanks, or arm-occluded trunk depths), the
    aligned shell's slice provides the missing support edge (`view="shell"`).
  - Where 2D silhouettes already measured the direction, the shell acts as a loose regularising mold (`SHELL_BLEND`), nudging
    the silhouette offset without overriding the orthographic contour.
The shell is then discarded: the procedural human grown from the solved DNA dials is the sole source of truth.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from anatomy.math import cpd, procrustes
from . import supports as S

SHELL_BLEND = 0.25  # weight of the 3D shell where 2D silhouette edges already exist
SHELL_OCCLUDED_WEIGHT = 0.65  # weight of the 3D shell where 2D silhouettes are occluded
CPD_SAMPLES = 600  # deterministic vertex subsample for rigid CPD refinement
MAX_TILT_COS = math.cos(math.radians(18.0))  # guard against a bad rotation flipping axes


def load_shell_glb(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Loads `(V, F)` from a GLB/mesh file; returns None if the mesh is empty."""
    import trimesh

    loaded = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            return None
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    V = np.asarray( getattr(loaded, "vertices", ()), dtype=np.float64)
    F = np.asarray(getattr(loaded, "faces", ()), dtype=np.int64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 4 or F.ndim != 2 or F.shape[1] != 3 or len(F) < 4:
        return None
    finite = np.isfinite(V).all(axis=1)
    if not finite.all():
        V = V[finite]
        if len(V) < 4:
            return None
    return V, F


def _band_extents(V: np.ndarray) -> np.ndarray:
    """8 canonical anatomical anchor points on a standing human mesh (crown, floor, and left/right/front/back at bust, hip, knee)."""
    lo, hi = V.min(0), V.max(0)
    h = max(float(hi[1] - lo[1]), 1e-6)
    anchors = [
        np.array([np.median(V[:, 0]), hi[1], np.median(V[:, 2])]),
        np.array([np.median(V[:, 0]), lo[1], np.median(V[:, 2])]),
    ]
    for frac in (0.72, 0.53, 0.28):
        y = lo[1] + frac * h
        band = V[np.abs(V[:, 1] - y) <= 0.04 * h]
        if len(band) < 4:
            band = V
        anchors.append(np.array([np.percentile(band[:, 0], 5), y, np.median(band[:, 2])]))
        anchors.append(np.array([np.percentile(band[:, 0], 95), y, np.median(band[:, 2])]))
    return np.stack(anchors, axis=0)


def align_shell(Vs: np.ndarray, V_ours: np.ndarray) -> tuple[np.ndarray, float]:
    """Aligns shell vertices `Vs` into the canonical millimetre frame of `V_ours` using metric normalisation + Umeyama + CPD."""
    W = np.asarray(Vs, dtype=np.float64).copy()
    span_s = W.max(0) - W.min(0)
    # If the generator wrote Z-up instead of Y-up, rotate +Z -> +Y, -Y -> +Z
    if span_s[2] > 1.35 * span_s[1] and span_s[2] > span_s[0]:
        W = np.stack([W[:, 0], W[:, 2], -W[:, 1]], axis=-1)
        span_s = W.max(0) - W.min(0)

    lo_o, hi_o = V_ours.min(0), V_ours.max(0)
    lo_s, hi_s = W.min(0), W.max(0)
    h_o = max(float(hi_o[1] - lo_o[1]), 1.0)
    h_s = max(float(hi_s[1] - lo_s[1]), 1e-6)
    s0 = h_o / h_s
    W = (W - lo_s) * s0 + lo_o
    # Center horizontally on the trunk median
    W[:, 0] += float(np.median(V_ours[:, 0]) - np.median(W[:, 0]))
    W[:, 2] += float(np.median(V_ours[:, 2]) - np.median(W[:, 2]))

    # Step 2: Rigid Umeyama alignment on canonical band extents (preserving stature scale s0)
    src_a = _band_extents(W)
    dst_a = _band_extents(V_ours)
    _, R_u, t_u = procrustes.umeyama(src_a, dst_a, scale=False)
    if R_u[0, 0] >= MAX_TILT_COS and R_u[1, 1] >= MAX_TILT_COS and R_u[2, 2] >= MAX_TILT_COS:
        W = W @ R_u.T + t_u

    # Step 3: Rigid CPD rotation + translation refinement (preserving stature scale s0 so width/depth differences stay intact)
    (s_c, R_c, t_c), _ = cpd.rigid(V_ours, W, w=0.05, max_iter=20, tol=1e-3, sample=CPD_SAMPLES, seed=0)
    if (
        np.isfinite(s_c)
        and 0.85 <= s_c <= 1.15
        and R_c[0, 0] >= MAX_TILT_COS
        and R_c[1, 1] >= MAX_TILT_COS
        and R_c[2, 2] >= MAX_TILT_COS
    ):
        mu_w = W.mean(axis=0)
        mu_moved = s_c * (mu_w @ R_c.T) + t_c
        W = (W - mu_w) @ R_c.T + mu_moved

    # Keep the floor within ±15 mm of our feet
    floor_diff = float(W[:, 1].min() - lo_o[1])
    if abs(floor_diff) > 15.0:
        W[:, 1] -= floor_diff
    return W, float(s0)


def _slice_xz(V: np.ndarray, F: np.ndarray, ymin: np.ndarray, ymax: np.ndarray, y: float) -> np.ndarray:
    """Horizontal (x, z) points where triangle edges of `(V, F)` cross height `y` (robust to non-watertight guide meshes)."""
    sel = np.flatnonzero((ymin <= y) & (ymax > y))
    if sel.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    vy = V[:, 1][F[sel]]
    above = vy > y
    cross = above != np.roll(above, -1, axis=1)
    r_idx, es = np.nonzero(cross)
    ea, eb = F[sel[r_idx], es], F[sel[r_idx], (es + 1) % 3]
    lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
    _, first = np.unique(lo * len(V) + hi, return_index=True)
    va, vb = V[lo[first]], V[hi[first]]
    t = (y - va[:, 1]) / (vb[:, 1] - va[:, 1])
    pts = va + t[:, None] * (vb - va)
    return pts[:, [0, 2]]


def apply_shell_supports(
    shell_V: np.ndarray,
    shell_F: np.ndarray,
    our_slicer: S.Slicer,
    axes: S.Axes,
    rows: Mapping[int, S.Row],
) -> dict[str, Any]:
    """Slices the aligned 3D shell at every row in `rows`, blending existing silhouette supports and adding occluded polar supports."""
    _ = our_slicer
    V = np.asarray(shell_V, dtype=np.float64)
    F = np.asarray(shell_F, dtype=np.int64).reshape(-1, 3)
    vy = V[:, 1][F]
    ymin, ymax = vy.min(1), vy.max(1)
    dirs = [(i, (math.cos(i * math.pi / 4.0), math.sin(i * math.pi / 4.0))) for i in range(8)]
    matched_loops = 0
    added = 0
    blended = 0
    for row in rows.values():
        if not row.loops:
            continue
        s_xz = _slice_xz(V, F, ymin, ymax, float(row.y))
        if len(s_xz) < S.MIN_LOOP_POINTS:
            continue
        d_loops = np.stack(
            [np.linalg.norm(s_xz[:, None, :] - o_loop.xz[None, :, :], axis=-1).min(axis=1) for o_loop in row.loops],
            axis=0,
        )
        nearest_li = np.argmin(d_loops, axis=0)
        min_d = d_loops[nearest_li, np.arange(len(s_xz))]
        blocker_pts = [axes.at(b, float(row.y)) for b in S.BLOCKERS]
        blocker_xz = [np.asarray(bp, dtype=np.float64) for bp in blocker_pts if bp is not None]

        for li, (o_loop, held) in enumerate(zip(row.loops, row.parts)):
            if not held or any(p in S.BLOCKERS for p in held):
                continue
            mask = (nearest_li == li) & (min_d <= S.MAX_DELTA_MM)
            if blocker_xz:
                part_pts = [axes.at(p, float(row.y)) for p in held]
                part_xz = [np.asarray(pp, dtype=np.float64) for pp in part_pts if pp is not None]
                if part_xz:
                    d_part = np.min([np.linalg.norm(s_xz - px[None, :], axis=1) for px in part_xz], axis=0)
                    d_blk = np.min([np.linalg.norm(s_xz - bx[None, :], axis=1) for bx in blocker_xz], axis=0)
                    mask = mask & (d_part <= d_blk)
            q_xz = s_xz[mask]
            if len(q_xz) < S.MIN_LOOP_POINTS:
                continue
            matched_loops += 1
            o_mid = 0.5 * (o_loop.xz.min(axis=0) + o_loop.xz.max(axis=0))
            q_mid = 0.5 * (q_xz.min(axis=0) + q_xz.max(axis=0))
            q_xz = q_xz - (q_mid - o_mid)
            c_xz = o_loop.xz.mean(axis=0)
            by_k: dict[int, list[int]] = {}
            for ei, e in enumerate(row.edges):
                if e.loop == li:
                    by_k.setdefault(e.k, []).append(ei)
            for k, (dx, dz) in dirs:
                d_vec = np.array([dx, dz], dtype=np.float64)
                if float(((q_xz - c_xz) @ d_vec).max()) <= 0.0:
                    continue
                h_ours = o_loop.support(dx, dz)
                h_shell = float((q_xz @ d_vec).max())
                delta_shell = float(np.clip(h_shell - h_ours, -S.MAX_DELTA_MM, S.MAX_DELTA_MM))
                if k in by_k:
                    for ei in by_k[k]:
                        e = row.edges[ei]
                        row.edges[ei] = replace(e, delta=float((1.0 - SHELL_BLEND) * e.delta + SHELL_BLEND * delta_shell))
                        blended += 1
                else:
                    row.edges.append(
                        S.Edge(
                            view="shell",
                            y=float(row.y),
                            loop=li,
                            dx=float(dx),
                            dz=float(dz),
                            h=h_ours,
                            delta=float(SHELL_OCCLUDED_WEIGHT * delta_shell),
                        )
                    )
                    added += 1
    return {"matchedLoops": matched_loops, "occludedEdges": added, "blendedEdges": blended}
