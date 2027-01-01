"""The hinge axis by bend test (3d-implementation.md §S9): every candidate axis is bent through the battery under the quick
two-bone binding of `anatomy.binding` (harmonic band weights, linear blend skinning), and the axis that deforms the surface least
wins. The judge only ever compares the two best, and only when they tie.

Inputs: `surface.glb`, `segments.u8` (anatomy.binding). Params: `joint`, `proximal`, `distal` (Vec3), `axes` (Vec3[]; default
the 24 on the circle perpendicular to the distal segment), `angles` (degrees, default [30, 60, 90, 120]). Each axis passes
through the joint and bends the distal bone right-handed by each angle, so an axis and its opposite bend opposite ways.

Measured per axis and angle, on the band (faces with a band vertex):
- `pinch`: the smallest posed/rest length ratio of the band's edges;
- `collapsed`: band triangles whose area fell below `COLLAPSE_AREA` of rest or whose normal turned against the rest normal
  rotated by the face's mean weight;
- `intersections`: intersecting triangle pairs with at least one band triangle, among the segments' triangles, pairs sharing a
  vertex excluded (an edge of one crossing the other's interior);
- `volumeRatio`: the posed/rest volume of the segments' triangles (all three vertices labelled 1–3) by the divergence theorem
  about the joint; the joint lies on the joint plane, so a cap there adds nothing and the ratio is the segments' volume capped
  at the joint plane (exact when the segments close, as a limb's do apart from where they meet the rest).
`cost` is the mean over the angles of W_PINCH·max(0, 1 − pinch) + W_COLLAPSED·collapsed/bandFaces
+ W_INTERSECTIONS·intersections/bandFaces + W_VOLUME·|1 − volumeRatio|. `best` is the lowest cost; `second` is the lowest among
axes whose line lies more than `SECOND_APART_DEG` from the best's (a neighbour on the circle is the same hinge); `tie` is
true when second's cost is within `TIE` (relative) of best's.

Result: { axes: [{ axis, pinch: number[], collapsed: number[], intersections: number[], volumeRatio: number[], cost }], best,
second, tie, angles, bandFaces }.
"""

from __future__ import annotations

import numpy as np

from anatomy import binding
from anatomy.job import Job

OP = "bend"

ANGLES = (30.0, 60.0, 90.0, 120.0)
COLLAPSE_AREA = 0.1
W_PINCH = 1.0
W_COLLAPSED = 4.0
W_INTERSECTIONS = 4.0
W_VOLUME = 4.0
TIE = 0.05
SECOND_APART_DEG = 20.0
EPS = 1e-9


def signed_volume(vertices: np.ndarray, faces: np.ndarray, origin: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    a, b, c = (vertices[faces[:, k]] - origin for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def face_normals(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals (zero for a degenerate face) and areas."""
    n = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    length = np.linalg.norm(n, axis=1)
    return n / np.maximum(length, 1e-30)[:, None], length / 2


def edges_cross(p0: np.ndarray, p1: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Per row: does the segment p0–p1 cross the interior of triangle a, b, c (Möller–Trumbore, touching excluded)."""
    direction = p1 - p0
    e1, e2 = b - a, c - a
    h = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-18
    f = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - a
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", direction, q)
    t = f * np.einsum("ij,ij->i", e2, q)
    return ok & (u > EPS) & (v > EPS) & (u + v < 1 - EPS) & (t > EPS) & (t < 1 - EPS)


def intersecting_pairs(vertices: np.ndarray, faces: np.ndarray, probe: np.ndarray, among: np.ndarray) -> int:
    """How many pairs of triangles intersect, one from `probe` and one from `among` (face indices; a pair counts once),
    pairs that share a vertex excluded."""
    from scipy.spatial import cKDTree

    if len(probe) == 0 or len(among) == 0:
        return 0
    probe_corners = vertices[faces[probe]]
    probe_min = probe_corners.min(axis=(0, 1))
    probe_max = probe_corners.max(axis=(0, 1))
    used = np.union1d(probe, among)
    corners = vertices[faces[used]]
    tri_min = corners.min(axis=1)
    tri_max = corners.max(axis=1)
    in_box = (tri_max >= probe_min).all(axis=1) & (tri_min <= probe_max).all(axis=1)
    used = used[in_box]
    if len(used) < 2:
        return 0
    corners = corners[in_box]
    tri_min = tri_min[in_box]
    tri_max = tri_max[in_box]
    is_probe = np.isin(used, probe)
    if not is_probe.any():
        return 0
    centroids = corners.mean(axis=1)
    r = np.linalg.norm(corners - centroids[:, None], axis=2).max(axis=1)
    r_max = float(r.max())
    r_p99 = float(np.percentile(r, 99))
    r_cap = r_max if r_max <= 2.5 * r_p99 else r_p99
    raw = cKDTree(centroids).query_pairs(2 * r_cap + 1e-12, output_type="ndarray")
    if len(raw):
        raw = raw[is_probe[raw[:, 0]] | is_probe[raw[:, 1]]]
    if len(raw):
        p0, p1 = raw[:, 0], raw[:, 1]
        ov = ((tri_max[p0, 0] >= tri_min[p1, 0]) & (tri_min[p0, 0] <= tri_max[p1, 0])
              & (tri_max[p0, 1] >= tri_min[p1, 1]) & (tri_min[p0, 1] <= tri_max[p1, 1])
              & (tri_max[p0, 2] >= tri_min[p1, 2]) & (tri_min[p0, 2] <= tri_max[p1, 2]))
        p0, p1 = p0[ov], p1[ov]
    else:
        p0 = p1 = np.zeros(0, np.int64)
    big = np.flatnonzero(r > r_cap)
    if len(big):
        b_min, b_max = tri_min[big], tri_max[big]
        ov_b = (tri_max[:, None] >= b_min[None, :]).all(axis=2) & (tri_min[:, None] <= b_max[None, :]).all(axis=2)
        ai, bi = np.nonzero(ov_b)
        bj = big[bi]
        keep_b = (ai != bj) & (is_probe[ai] | is_probe[bj])
        if keep_b.any():
            b0 = np.minimum(ai[keep_b], bj[keep_b])
            b1 = np.maximum(ai[keep_b], bj[keep_b])
            p0 = np.concatenate([p0, b0])
            p1 = np.concatenate([p1, b1])
            stride = int(len(used)) + 1
            keys = np.unique(p0.astype(np.int64) * stride + p1.astype(np.int64))
            p0, p1 = keys // stride, keys % stride
    if len(p0) == 0:
        return 0
    fa, fb = faces[used[p0]], faces[used[p1]]
    shared = (fa[:, :, None] == fb[:, None, :]).any(axis=(1, 2))
    fa, fb = fa[~shared], fb[~shared]
    if len(fa) == 0:
        return 0
    hit = np.zeros(len(fa), bool)
    for first, second in ((fa, fb), (fb, fa)):
        a, b, c = vertices[second[:, 0]], vertices[second[:, 1]], vertices[second[:, 2]]
        for k in range(3):
            hit |= edges_cross(vertices[first[:, k]], vertices[first[:, (k + 1) % 3]], a, b, c)
    return int(hit.sum())


def axis_line_angle(a: np.ndarray, b: np.ndarray) -> float:
    """The angle between two axes' lines in degrees, sign ignored."""
    return float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), 0.0, 1.0))))


def run(job: Job) -> dict:
    params = job.params or {}
    joint, proximal, distal = binding.points(params)
    raw_axes = params.get("axes")
    axes = binding.circle_axes(distal - joint) if not raw_axes else np.stack([binding.unit(a) for a in raw_axes])
    angles = [float(a) for a in (params.get("angles") or ANGLES)]
    if not all(np.isfinite(angles)) or not angles:
        raise ValueError("angles must be finite degrees.")
    job.progress("reading", 0, len(axes) + 1)
    vertices, faces, labels = binding.load(job)
    w = binding.weights(vertices, faces, labels, joint, proximal, distal)

    face_labels = labels[faces]
    band_faces = np.flatnonzero((face_labels == binding.BAND).any(axis=1))
    segment_faces = np.flatnonzero(((face_labels >= binding.PROXIMAL) & (face_labels <= binding.BAND)).all(axis=1))
    among = np.union1d(band_faces, segment_faces)
    band_edges = binding.edges(faces[band_faces]) if len(band_faces) else np.zeros((0, 2), np.int64)
    rest_lengths = np.linalg.norm(vertices[band_edges[:, 0]] - vertices[band_edges[:, 1]], axis=1)
    rest_normals, rest_areas = face_normals(vertices, faces[band_faces])
    face_w = w[faces[band_faces]].mean(axis=1) if len(band_faces) else np.zeros(0)
    rest_volume = signed_volume(vertices, faces[segment_faces], joint)
    count = max(len(band_faces), 1)

    results = []
    for index, axis in enumerate(axes):
        job.progress("bending", index + 1, len(axes) + 1)
        pinch, collapsed, intersections, volume_ratio, costs = [], [], [], [], []
        for angle in angles:
            r = binding.rotation(axis, angle)
            posed = binding.skin(vertices, w, joint, r)
            lengths = np.linalg.norm(posed[band_edges[:, 0]] - posed[band_edges[:, 1]], axis=1)
            ratio = float((lengths / np.maximum(rest_lengths, 1e-30)).min()) if len(band_edges) else 1.0
            normals, areas = face_normals(posed, faces[band_faces])
            reference = (1 - face_w)[:, None] * rest_normals + face_w[:, None] * (rest_normals @ r.T)
            flipped = np.einsum("ij,ij->i", normals, reference) < 0
            small = areas < COLLAPSE_AREA * rest_areas
            down = int((flipped | small).sum())
            crossing = intersecting_pairs(posed, faces, band_faces, among)
            volume = signed_volume(posed, faces[segment_faces], joint)
            vr = volume / rest_volume if abs(rest_volume) > 1e-30 else 1.0
            pinch.append(ratio)
            collapsed.append(down)
            intersections.append(crossing)
            volume_ratio.append(float(vr))
            costs.append(W_PINCH * max(0.0, 1 - ratio) + W_COLLAPSED * down / count + W_INTERSECTIONS * crossing / count
                         + W_VOLUME * abs(1 - vr))
        results.append({
            "axis": [float(x) for x in axis],
            "pinch": pinch,
            "collapsed": collapsed,
            "intersections": intersections,
            "volumeRatio": volume_ratio,
            "cost": float(np.mean(costs)),
        })

    costs = np.array([r["cost"] for r in results])
    order = np.argsort(costs, kind="stable")
    best = int(order[0])
    apart = [int(k) for k in order[1:] if axis_line_angle(axes[k], axes[best]) > SECOND_APART_DEG]
    second = apart[0] if apart else (int(order[1]) if len(order) > 1 else best)
    tie = second != best and costs[second] - costs[best] <= TIE * max(float(costs[second]), 1e-12)
    job.progress("done", len(axes) + 1, len(axes) + 1)
    return {"axes": results, "best": best, "second": second, "tie": bool(tie), "angles": angles, "bandFaces": int(len(band_faces))}
