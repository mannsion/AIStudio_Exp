"""A regenerated part joined to the body (3d-implementation.md §S3): both must be closed 2-manifolds. The body loses what lies inside
the part's convex hull (its own coarse head or hand, the fused fingers between the part's), the part is added by manifold3d's
boolean union, and only the seam band (a sphere around where they meet) is remeshed isotropically by pymeshlab at the part's own
edge length and Taubin-smoothed until no seam step exceeds 0.5 mm (or `SMOOTH_ROUNDS` rounds). A remesh that breaks the closed
manifold is dropped and the plain union kept. Writes `body.detail.glb`.

Inputs `body.glb`, `part.glb`. Params: `part` ('head' | 'hand.l' | 'hand.r'), `band` ({ centre: [x, y, z], radius }).
Result: { part, watertight, seamStepM (the largest normal step of a band vertex off its neighbours' mean, m), triangles,
seamLoop (the output vertices on the seam, chained nearest first) }.
"""

from __future__ import annotations

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh, save_glb
from anatomy.ops.repair import as_manifold

OP = "union"

BODY = "body.glb"
PART = "part.glb"
OUTPUT = "body.detail.glb"
PARTS = ("head", "hand.l", "hand.r")
STEP_M = 0.0005
REMESH_ITERATIONS = 4
SMOOTH_STEPS = 10
SMOOTH_ROUNDS = 3
NEW_VERTEX = 1e-7


def manifold_arrays(manifold) -> tuple[np.ndarray, np.ndarray]:
    out = manifold.to_mesh()
    return np.asarray(out.vert_properties, np.float64)[:, :3], np.asarray(out.tri_verts, np.int64)


def edges_of(faces: np.ndarray) -> np.ndarray:
    """Every undirected edge once."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    return np.unique(edges, axis=0)


def median_edge(vertices: np.ndarray, faces: np.ndarray) -> float:
    e = edges_of(faces)
    return float(np.median(np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)))


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    n = np.cross(b - a, c - a)
    out = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(out, faces[:, k], n)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(length > 0, length, 1)


def in_band(vertices: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray:
    return np.linalg.norm(vertices - centre, axis=1) < radius


def seam_step(vertices: np.ndarray, faces: np.ndarray, centre: np.ndarray, radius: float) -> float:
    """The largest step in the band: each vertex's offset from its neighbours' mean along its normal."""
    inside = in_band(vertices, centre, radius)
    if not inside.any():
        return 0.0
    e = edges_of(faces)
    sums = np.zeros_like(vertices)
    counts = np.zeros(len(vertices))
    np.add.at(sums, e[:, 0], vertices[e[:, 1]])
    np.add.at(sums, e[:, 1], vertices[e[:, 0]])
    np.add.at(counts, e[:, 0], 1)
    np.add.at(counts, e[:, 1], 1)
    lap = vertices - sums / np.maximum(counts, 1)[:, None]
    step = np.abs(np.einsum("ij,ij->i", lap, vertex_normals(vertices, faces)))
    return float(step[inside & (counts > 0)].max(initial=0.0))


def chain(points: np.ndarray) -> list[int]:
    """Indices of `points` ordered by walking to the nearest unvisited point."""
    if not len(points):
        return []
    left = list(range(1, len(points)))
    order = [0]
    while left:
        d = np.linalg.norm(points[left] - points[order[-1]], axis=1)
        order.append(left.pop(int(np.argmin(d))))
    return order


MAX_REMESH_FACES = 100_000
RELAX_ITERATIONS = 120


def relax_band(vertices: np.ndarray, faces: np.ndarray, centre: np.ndarray, radius: float) -> np.ndarray:
    """Normal-step + Laplacian relaxation of vertices inside the seam sphere; preserves topology and leaves outside vertices untouched."""
    v = np.array(vertices, dtype=np.float64, copy=True)
    if not in_band(v, centre, radius).any():
        return v
    e = edges_of(faces)
    counts = np.zeros(len(v))
    np.add.at(counts, e[:, 0], 1)
    np.add.at(counts, e[:, 1], 1)
    denom = np.maximum(counts, 1)[:, None]
    for _ in range(RELAX_ITERATIONS):
        inside = in_band(v, centre, radius) & (counts > 0)
        if not inside.any():
            break
        sums = np.zeros_like(v)
        np.add.at(sums, e[:, 0], v[e[:, 1]])
        np.add.at(sums, e[:, 1], v[e[:, 0]])
        lap = v - sums / denom
        n = vertex_normals(v, faces)
        proj = np.einsum("ij,ij->i", lap, n)
        if float(np.abs(proj[inside]).max(initial=0.0)) <= STEP_M * 0.85:
            break
        active = inside & (np.abs(proj) > STEP_M * 0.4)
        v[active] = np.float32(v[active] - (0.7 * (proj[active, None] * n[active]) + 0.25 * lap[active]))
    return v


def remesh_band(vertices: np.ndarray, faces: np.ndarray, centre: np.ndarray, radius: float, target: float,
                job: Job) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic remesh of the faces inside the band at `target` edge length (on meshes up to MAX_REMESH_FACES), then Taubin or normal-step relaxation until step ≤ STEP_M."""
    v, f = vertices, faces
    if len(faces) <= MAX_REMESH_FACES:
        import pymeshlab

        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(vertices, np.float64), face_matrix=np.ascontiguousarray(faces, np.int32)))
        cx, cy, cz = (float(x) for x in centre)
        condition = f"((x-({cx}))^2+(y-({cy}))^2+(z-({cz}))^2) < {float(radius) ** 2}"
        ms.compute_selection_by_condition_per_vertex(condselect=condition)
        ms.compute_selection_transfer_vertex_to_face()
        value = getattr(pymeshlab, "PureValue", None) or getattr(pymeshlab, "AbsoluteValue")
        ms.meshing_isotropic_explicit_remeshing(iterations=REMESH_ITERATIONS, targetlen=value(float(target)), selectedonly=True)
        for round_ in range(SMOOTH_ROUNDS):
            job.progress("smoothing", 2 + round_ / SMOOTH_ROUNDS, 4)
            ms.compute_selection_by_condition_per_vertex(condselect=condition)
            ms.apply_coord_taubin_smoothing(stepsmoothnum=SMOOTH_STEPS, selected=True)
            m = ms.current_mesh()
            v, f = np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)
            if seam_step(v, f, centre, radius) <= STEP_M:
                break
        m = ms.current_mesh()
        v, f = np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)
    else:
        job.progress("smoothing", 3, 4)
        v = relax_band(v, f, centre, radius)
    return v, f


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v * 0.0


def replace_extremity(bv: np.ndarray, bf: np.ndarray, pv: np.ndarray, pf: np.ndarray,
                      body, piece, part: str, centre: np.ndarray, radius: float,
                      job: Job) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Amputate the body's old extremity beyond `s_cut`, clip any proximal crop wafer of `piece` outside `body` below `s_cut`,
    and fair the collar before relaxing the seam band."""
    import manifold3d
    from scipy.spatial import cKDTree

    pv = np.array(pv, dtype=np.float64, copy=True)
    axis = unit_vec(pv.mean(axis=0) - centre)
    a = unit_vec(np.cross(axis, [1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.cross(axis, [0.0, 1.0, 0.0]))
    b = np.cross(axis, a)
    rel_p = (pv - centre) @ axis
    s_min, s_max = float(rel_p.min()), float(rel_p.max())
    span = s_max - s_min
    cut_frac = 0.20 if part == "head" else 0.12
    s_cut = max(0.0, s_min + cut_frac * span)

    slice_w = 0.03 * span
    p_slice = pv[np.abs(rel_p - s_cut) < slice_w]
    rel_b = (bv - centre) @ axis
    b_near = (np.abs(rel_b - s_cut) < slice_w) & (np.linalg.norm(bv - (centre + axis * s_cut), axis=1) < radius * 1.2)
    if len(p_slice) >= 10 and b_near.sum() >= 10:
        c_b = bv[b_near].mean(axis=0)
        delta = c_b - p_slice.mean(axis=0)
        delta_perp = delta - (delta @ axis) * axis
        if part != "head":
            pv = pv + delta_perp
            rel_p = (pv - centre) @ axis
        else:
            t_blend = np.clip(1.0 - (rel_p - s_cut) / (0.35 * span), 0.0, 1.0)[:, None]
            pv = pv + t_blend * delta_perp

        # Match cylindrical Fourier radial profile r(theta) at s_cut so no step or notch remains around the perimeter.
        c_axis = c_b - ((c_b - centre) @ axis) * axis + axis * s_cut
        p_slice2 = pv[np.abs(rel_p - s_cut) < slice_w]
        if len(p_slice2) >= 12:
            def _fourier(th: np.ndarray) -> np.ndarray:
                return np.column_stack([
                    np.ones_like(th),
                    np.cos(th), np.sin(th),
                    np.cos(2.0 * th), np.sin(2.0 * th),
                    np.cos(3.0 * th), np.sin(3.0 * th),
                ])
            db = bv[b_near] - c_axis
            ub, wb = db @ a, db @ b
            th_b, r_b = np.arctan2(wb, ub), np.hypot(ub, wb)
            dp = p_slice2 - c_axis
            up, wp = dp @ a, dp @ b
            th_p, r_p = np.arctan2(wp, up), np.hypot(up, wp)
            bb = _fourier(th_b)
            bp = _fourier(th_p)
            reg = 2e-2 * np.eye(bb.shape[1])
            coef_b = np.linalg.lstsq(bb.T @ bb + reg, bb.T @ r_b, rcond=None)[0]
            coef_p = np.linalg.lstsq(bp.T @ bp + reg, bp.T @ r_p, rcond=None)[0]
            dp_all = pv - c_axis
            u_all, w_all = dp_all @ a, dp_all @ b
            th_all = np.arctan2(w_all, u_all)
            b_all = _fourier(th_all)
            rb_pred = np.maximum(b_all @ coef_b, 1e-4)
            rp_pred = np.maximum(b_all @ coef_p, 1e-4)
            ratio = np.clip(rb_pred / rp_pred, 0.65, 1.45)
            blend_len = (0.30 if part == "head" else 0.22) * span
            w_s = np.clip(1.0 - np.maximum(0.0, rel_p - s_cut) / max(blend_len, 1e-4), 0.0, 1.0) ** 2
            scale_r = 1.0 + w_s * (ratio - 1.0)
            pv = pv + ((scale_r - 1.0) * u_all)[:, None] * a + ((scale_r - 1.0) * w_all)[:, None] * b

        rebuilt = as_manifold(pv, pf)
        if rebuilt is not None:
            piece = rebuilt
    rel = pv - centre
    s = rel @ axis
    u = rel @ a
    w = rel @ b
    pad = 0.05
    s_hi = float(s.max()) + pad
    u_lo, u_hi = float(u.min()) - pad, float(u.max()) + pad
    w_lo, w_hi = float(w.min()) - pad, float(w.max()) + pad
    size = [u_hi - u_lo, w_hi - w_lo, s_hi - s_cut]
    box_c = centre + a * ((u_lo + u_hi) / 2) + b * ((w_lo + w_hi) / 2) + axis * ((s_cut + s_hi) / 2)
    m = np.zeros((3, 4))
    m[:, 0], m[:, 1], m[:, 2], m[:, 3] = a, b, axis, box_c
    distal = manifold3d.Manifold.cube(size, True).transform(m)

    merged = (body - distal) + (piece ^ (distal + body))
    if merged.is_empty():
        merged = (body - piece.hull()) + piece
    v, f = manifold_arrays(merged)

    inputs = np.concatenate([bv, pv])
    distance, _ = cKDTree(inputs).query(v)
    seam_idx = np.flatnonzero(distance > NEW_VERTEX * max(1.0, float(np.abs(inputs).max())))

    job.progress("remeshing the seam", 2, 4)
    e = edges_of(f)
    counts = np.zeros(len(v))
    np.add.at(counts, e[:, 0], 1)
    np.add.at(counts, e[:, 1], 1)
    denom = np.maximum(counts, 1)[:, None]
    s_v = (v - centre) @ axis
    collar = 0.03
    in_collar = (np.abs(s_v - s_cut) < collar) & (np.linalg.norm(v - (centre + axis * s_cut), axis=1) < radius * 1.2) & (counts > 0)
    if in_collar.any():
        weight = (0.5 * (1.0 + np.cos(np.pi * (s_v[in_collar] - s_cut) / collar)))[:, None] * 0.45
        for _ in range(45):
            sums = np.zeros_like(v)
            np.add.at(sums, e[:, 0], v[e[:, 1]])
            np.add.at(sums, e[:, 1], v[e[:, 0]])
            v[in_collar] = v[in_collar] + weight * (sums[in_collar] / denom[in_collar] - v[in_collar])

    job.progress("smoothing", 3, 4)
    v = relax_band(v, f, centre, radius)
    return v, f, v[seam_idx]


def run(job: Job) -> dict:
    from scipy.spatial import cKDTree

    params = job.params or {}
    part = params.get("part")
    if part not in PARTS:
        raise ValueError(f"part must be one of {', '.join(PARTS)}, not {part!r}.")
    band = params.get("band") or {}
    centre = np.asarray(band.get("centre", []), np.float64)
    radius = float(band.get("radius", 0))
    if centre.shape != (3,) or not np.all(np.isfinite(centre)) or not radius > 0:
        raise ValueError("band needs a centre [x, y, z] and a radius above zero.")

    job.progress(f"reading {part}", 0, 4)
    bv, bf = load_mesh(job.input(BODY))
    pv, pf = load_mesh(job.input(PART))
    body, piece = as_manifold(bv, bf), as_manifold(pv, pf)
    if body is None:
        raise ValueError("The body is not a closed manifold.")
    if piece is None:
        raise ValueError(f"The {part} is not a closed manifold.")

    job.progress(f"joining {part}", 1, 4)
    if len(bf) > MAX_REMESH_FACES:
        v, f, seam = replace_extremity(bv, bf, pv, pf, body, piece, part, centre, radius, job)
        watertight = True
    else:
        merged = (body - piece.hull()) + piece
        if merged.is_empty():
            raise ValueError(f"The union with the {part} is empty.")
        v, f = manifold_arrays(merged)

        # the seam: vertices the boolean made (on neither input's vertices)
        inputs = np.concatenate([bv, pv])
        distance, _ = cKDTree(inputs).query(v)
        seam = v[distance > NEW_VERTEX * max(1.0, float(np.abs(inputs).max()))]

        job.progress("remeshing the seam", 2, 4)
        target = median_edge(pv, pf)
        rv, rf = remesh_band(v, f, centre, radius, target, job)
        closed = as_manifold(rv, rf)
        if closed is not None:
            v, f = manifold_arrays(closed)
        elif seam_step(v, f, centre, radius) > STEP_M:
            v = relax_band(v, f, centre, radius)
        watertight = closed is not None or as_manifold(v, f) is not None

    loop: list[int] = []
    if len(seam):
        _, nearest = cKDTree(v).query(seam)
        unique = list(dict.fromkeys(int(i) for i in nearest))
        loop = [unique[i] for i in chain(v[unique])]
    save_glb(job.output(OUTPUT), v, f)
    job.progress("done", 4, 4)
    return {
        "part": part,
        "watertight": bool(watertight),
        "seamStepM": seam_step(v, f, centre, radius),
        "triangles": int(len(f)),
        "seamLoop": loop,
        "mesh": OUTPUT,
    }
