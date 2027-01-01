"""Pure measurements of one bone from a binary mask and its voxel geometry. Every function takes the mask (any bool or
integer array, nonzero = bone) and `affine` (a 4×4 voxel-to-mm matrix in RAS+, or just the three voxel spacings for an
axis-aligned grid) and returns millimetres. World axes are RAS+: x right-left (ML), y anterior (AP), z superior (SI).

Extents are measured on voxel centres and widened by one voxel's footprint along the measured direction, so a voxelized
box of n voxels measures n spacings. Spheres are fitted to the marching-cubes surface (the 0.5 iso-level), which is
unbiased for convex heads and concave sockets alike. Nothing here reads files."""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import ConvexHull

S = np.array([0.0, 0.0, 1.0])
A = np.array([0.0, 1.0, 0.0])
R = np.array([1.0, 0.0, 0.0])


def as_affine(affine) -> np.ndarray:
    a = np.asarray(affine, dtype=float)
    if a.shape == (4, 4):
        return a
    m = np.eye(4)
    m[:3, :3] = np.diag(a.reshape(3))
    return m


def spacing(affine) -> np.ndarray:
    return np.linalg.norm(as_affine(affine)[:3, :3], axis=0)


def to_mm(ijk: np.ndarray, affine) -> np.ndarray:
    m = as_affine(affine)
    return ijk @ m[:3, :3].T + m[:3, 3]


def points(mask, affine) -> np.ndarray:
    """Voxel centres of the mask in mm, (N, 3)."""
    return to_mm(np.argwhere(np.asarray(mask) != 0).astype(float), affine)


def footprint(d, affine) -> float:
    """Extent of one voxel along unit direction d."""
    return float(np.abs(as_affine(affine)[:3, :3].T @ np.asarray(d, dtype=float)).sum())


def extent(P: np.ndarray, d, affine) -> float:
    if len(P) == 0:
        return 0.0
    t = P @ np.asarray(d, dtype=float)
    return float(t.max() - t.min() + footprint(d, affine))


def touches_boundary(mask, margin: int = 0) -> bool:
    """True when the mask comes within `margin` voxels of any face of the scan volume: the bone is cut off and
    incomplete (labels often stop a slice or two short of the edge of a truncated field of view)."""
    m = np.asarray(mask) != 0
    return any(m.take(i, axis=ax).any() for ax in range(m.ndim)
               for i in list(range(margin + 1)) + list(range(-1, -margin - 2, -1)))


def largest_component(mask) -> tuple[np.ndarray, float]:
    """The largest 26-connected piece and the fraction of voxels it holds."""
    m = np.asarray(mask) != 0
    lab, n = ndimage.label(m, structure=np.ones((3, 3, 3)))
    if n <= 1:
        return m, 1.0 if n else 0.0
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    return lab == k, float(sizes[k - 1] / sizes.sum())


def orient(v: np.ndarray, toward=S) -> np.ndarray:
    v = v / np.linalg.norm(v)
    s = float(v @ toward)
    if abs(s) < 1e-9:
        s = float(v[np.argmax(np.abs(v))])
    return v if s >= 0 else -v


def principal_axes(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centroid and the three principal axes as rows, by decreasing variance; the first points superior (else toward
    its largest component), the second anterior, the third completes a right-handed frame."""
    c = P.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((P - c).T))
    ax = v[:, np.argsort(w)[::-1]].T
    a0 = orient(ax[0], S)
    a1 = orient(ax[1], A)
    return c, np.stack([a0, a1, np.cross(a0, a1)])


def perpendicular(d, u) -> np.ndarray:
    """Unit direction d with its component along unit u removed."""
    d = np.asarray(d, dtype=float) - (np.asarray(d, dtype=float) @ u) * u
    return d / np.linalg.norm(d)


def frame(u) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anatomical frame around a superior-pointing axis u: (lateral, anterior, up), anterior = world A ⊥ u."""
    u = orient(np.asarray(u, dtype=float), S)
    a = perpendicular(A, u)
    return np.cross(a, u), a, u


def long_bone(mask, affine, fractions=(0.2, 0.5, 0.8), end_fraction=0.1) -> dict:
    """Principal axis, maximum length (between planes perpendicular to the axis), AP and ML breadths of the
    cross-sections at the given fractions of length from the superior (proximal) end, and the ML breadth of each
    epiphysis (the widest section within `end_fraction` of either end)."""
    P = points(mask, affine)
    c, ax = principal_axes(P)
    u = ax[0]
    t = (P - c) @ u
    lo, hi = float(t.min()), float(t.max())
    out = {"axis": u.tolist(), "max_length": hi - lo + footprint(u, affine)}
    lat, ant, _ = frame(u)
    half = 0.75 * float(spacing(affine).max())
    for f in fractions:
        at = hi - f * (hi - lo)
        sl = P[np.abs(t - at) <= half]
        out[f"ap_{int(round(f * 100))}"] = extent(sl, ant, affine)
        out[f"ml_{int(round(f * 100))}"] = extent(sl, lat, affine)
    for name, sel in (("proximal_breadth", t >= hi - end_fraction * (hi - lo)),
                      ("distal_breadth", t <= lo + end_fraction * (hi - lo))):
        out[name] = extent(P[sel], lat, affine)
    return out


def surface(mask, affine) -> np.ndarray:
    """Marching-cubes vertices of the mask at the 0.5 level, in mm."""
    from skimage.measure import marching_cubes
    m = np.asarray(mask) != 0
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(axis=0) - 1, 0)
    hi = idx.max(axis=0) + 2
    crop = np.pad(m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1).astype(np.float32)
    verts, *_ = marching_cubes(crop, 0.5)
    return to_mm(verts - 1 + lo, affine)


def sphere_lsq(P: np.ndarray) -> tuple[np.ndarray, float]:
    """Algebraic least-squares sphere through points: centre and radius."""
    M = np.c_[2 * P, np.ones(len(P))]
    sol, *_ = np.linalg.lstsq(M, (P * P).sum(axis=1), rcond=None)
    c = sol[:3]
    return c, float(np.sqrt(max(sol[3] + c @ c, 0.0)))


def sphere_ransac(P: np.ndarray, rmin: float, rmax: float, tol: float, iters: int = 1500, seed: int = 0):
    """Robust sphere fit: the 4-point sphere with radius in [rmin, rmax] holding most points within `tol`, refined by
    least squares on its inliers. Returns (centre, radius, inlier mask) or None."""
    if len(P) < 4:
        return None
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        q = P[rng.choice(len(P), 4, replace=False)]
        try:
            c, r = sphere_lsq(q)
        except np.linalg.LinAlgError:
            continue
        if not rmin <= r <= rmax:
            continue
        n = int((np.abs(np.linalg.norm(P - c, axis=1) - r) <= tol).sum())
        if n > best_n:
            best, best_n = (c, r), n
    if best is None:
        return None
    c, r = best
    for _ in range(3):
        inl = np.abs(np.linalg.norm(P - c, axis=1) - r) <= tol
        if inl.sum() < 4:
            return None
        c, r = sphere_lsq(P[inl])
    inl = np.abs(np.linalg.norm(P - c, axis=1) - r) <= tol
    return c, r, inl


def articular_head(mask, affine, toward=S, depth=70.0, rmin=12.0, rmax=32.0, seed=0) -> dict | None:
    """Sphere fit of the articular head at the end of a long bone that lies toward `toward` (superior for the femoral
    and humeral heads): the surface within `depth` mm of that extreme, robustly fitted. Works on truncated bones."""
    V = surface(mask, affine)
    t = V @ np.asarray(toward, dtype=float)
    V = V[t >= t.max() - depth]
    tol = 0.35 * float(spacing(affine).max())
    fit = sphere_ransac(V, rmin, rmax, tol, seed=seed)
    if fit is None:
        return None
    c, r, inl = fit
    return {"center": c.tolist(), "diameter": 2 * r, "inliers": int(inl.sum())}


def socket(mask, affine, head_center, head_radius, seed=0) -> dict | None:
    """Sphere fit of a concave socket (the acetabulum) around a fitted head: the socket bone's surface within a shell
    from 2 mm inside to 8 mm outside the head's sphere."""
    V = surface(mask, affine)
    d = np.linalg.norm(V - np.asarray(head_center), axis=1)
    V = V[(d >= head_radius - 2.0) & (d <= head_radius + 8.0)]
    tol = 0.35 * float(spacing(affine).max())
    fit = sphere_ransac(V, head_radius, head_radius + 8.0, tol, seed=seed)
    if fit is None:
        return None
    c, r, inl = fit
    return {"center": c.tolist(), "diameter": 2 * r, "inliers": int(inl.sum())}


def centroid(mask, affine) -> np.ndarray:
    return points(mask, affine).mean(axis=0)


def chord(a, b) -> float:
    """Distance between two points (centroids or fitted centres)."""
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def principal_extents(mask, affine) -> dict:
    """Extents along the three principal axes (length, breadth, thickness) and the first axis."""
    P = points(mask, affine)
    _, ax = principal_axes(P)
    return {"axis": ax[0].tolist(), "length": extent(P, ax[0], affine), "breadth": extent(P, ax[1], affine),
            "thickness": extent(P, ax[2], affine)}


def max_distance(P: np.ndarray) -> float:
    """Largest distance between any two points (over the convex hull)."""
    if len(P) < 2:
        return 0.0
    try:
        H = P[ConvexHull(P).vertices]
    except Exception:
        H = P
    d = np.linalg.norm(H[:, None, :] - H[None, :, :], axis=-1)
    return float(d.max())


def run_through(v: np.ndarray, centre: float, step: float, foot: float) -> float:
    """Extent of the gap-free run of 1-D samples `v` (bins of `step`) that contains `centre`: the width of a body
    without the processes beside it (a gap of one bin or more separates them)."""
    if len(v) == 0:
        return 0.0
    b = np.unique(np.floor((v - centre) / step).astype(int))
    if 0 not in b and -1 not in b:
        return 0.0
    k0 = 0 if 0 in b else -1
    s = set(b.tolist())
    lo = hi = k0
    while lo - 1 in s:
        lo -= 1
    while hi + 1 in s:
        hi += 1
    sel = v[(v >= centre + lo * step) & (v < centre + (hi + 1) * step)]
    return float(sel.max() - sel.min() + foot)


def vertebral_body(mask, affine, axis=None, slab=3.0) -> dict | None:
    """The body of a vertebra and its osteometric sizes, in the frame of `axis` (the spine's local superior direction,
    default world S). The body is the part anterior to the canal: on the midsagittal slab (±`slab` mm about the median
    lateral position), the first gap of at least 3 mm met walking posteriorly from the anterior surface is the canal,
    and its anterior edge the posterior body wall. Heights: SI extent of the midsagittal anterior and posterior strips
    (12 % of body depth, at least 3 mm). End plates: the largest midsagittal AP depth and the largest ML width (central 70 % of depth,
    gap-free run through the midline, which keeps pedicles and cervical transverse processes out) over the one-voxel
    slices in the 5–35 % of midsagittal body height next to each end (midsagittal, so uncinate processes do not set
    the ends; the largest slice, so a wedged L5 still meets its full end plate)."""
    P = points(mask, affine)
    lat, ant, up = frame(S if axis is None else axis)
    q = np.c_[P @ lat, P @ ant, P @ up]
    mid = np.abs(q[:, 0] - np.median(q[:, 0])) <= slab
    if mid.sum() < 10:
        return None
    step = float(spacing(affine).min())
    a = q[mid, 1]
    edges = np.arange(a.max() + step / 2, a.min() - step, -step)
    occ = np.array([((a <= e) & (a > e - step)).any() for e in edges])
    gap_bins = max(2, int(np.ceil(3.0 / step)))
    a_post = None
    run = 0
    for k in range(len(occ)):
        run = run + 1 if not occ[k] else 0
        if run == gap_bins and k - gap_bins >= 0:
            j = k - gap_bins
            a_post = float(a[a > edges[j] - step].min())
            break
    if a_post is None:
        return None
    body = q[q[:, 1] >= a_post]
    bmid = body[np.abs(body[:, 0] - np.median(q[:, 0])) <= slab]
    a_ant = float(bmid[:, 1].max())
    fu = footprint(up, affine)
    fa = footprint(ant, affine)
    fl = footprint(lat, affine)

    def span(v, f):
        return float(v.max() - v.min() + f) if len(v) else 0.0

    depth = a_ant - a_post + fa
    strip = max(3.0, 0.12 * depth)
    front = bmid[bmid[:, 1] >= a_ant - strip]
    back = bmid[bmid[:, 1] <= a_post + strip]
    u_lo, u_hi = float(bmid[:, 2].min()), float(bmid[:, 2].max())
    h = u_hi - u_lo
    core = (body[:, 1] >= a_post + 0.15 * depth) & (body[:, 1] <= a_ant - 0.15 * depth)
    out = {"anterior_height": span(front[:, 2], fu), "posterior_height": span(back[:, 2], fu), "body_depth": depth}
    l_mid = float(np.median(q[:, 0]))
    for name, lo, hi in (("upper", u_hi - 0.35 * h, u_hi - 0.05 * h), ("lower", u_lo + 0.05 * h, u_lo + 0.35 * h)):
        widths, depths = [0.0], [0.0]
        for u0 in np.arange(lo, hi + 1e-9, step):
            sl = core & (np.abs(body[:, 2] - u0) <= step / 2)
            widths.append(run_through(body[sl, 0], l_mid, step, fl))
            depths.append(span(bmid[np.abs(bmid[:, 2] - u0) <= step / 2, 1], fa))
        out[f"{name}_endplate_width"] = max(widths)
        out[f"{name}_endplate_depth"] = max(depths)
    out["total_width"] = span(q[:, 0], fl)
    out["total_depth"] = span(q[:, 1], fa)
    out["body_centroid"] = (body[:, 0].mean() * lat + body[:, 1].mean() * ant + body[:, 2].mean() * up).tolist()
    out["body_points"] = body[:, 0:1] * lat + body[:, 1:2] * ant + body[:, 2:3] * up
    return out


def disc_height(upper_body: np.ndarray, lower_body: np.ndarray, affine, radius=4.0) -> float | None:
    """Central disc height between two vertebral bodies (point sets in mm): along the line joining their centroids,
    the gap between the lower end of the upper body and the upper end of the lower body, within `radius` of the line."""
    cu, cl = upper_body.mean(axis=0), lower_body.mean(axis=0)
    u = cu - cl
    u = u / np.linalg.norm(u)

    def column(B):
        r = B - cl
        off = r - np.outer(r @ u, u)
        return (r @ u)[np.linalg.norm(off, axis=1) <= radius]

    tu, tl = column(upper_body), column(lower_body)
    if len(tu) == 0 or len(tl) == 0:
        return None
    return float(tu.min() - tl.max() - footprint(u, affine))


def curve_arc(mask, affine, smooth=5) -> dict | None:
    """Arc length and chord of a curved bone (a rib): the longest geodesic path through its 3D skeleton, smoothed by
    a moving average, each end extended along its tangent by the distance from that end to the bone's surface."""
    from skimage.morphology import skeletonize
    m, frac = largest_component(mask)
    idx = np.argwhere(m)
    lo = np.maximum(idx.min(axis=0) - 1, 0)
    hi = idx.max(axis=0) + 2
    crop = np.pad(m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], 1)
    sk = skeletonize(crop) != 0
    nodes = np.argwhere(sk)
    if len(nodes) < 3:
        return None
    sp = spacing(affine)
    edt = ndimage.distance_transform_edt(crop, sampling=sp)
    lin = {tuple(p): i for i, p in enumerate(nodes)}
    rows, cols, w = [], [], []
    offs = [np.array(o) for o in np.ndindex(3, 3, 3) if o != (1, 1, 1)]
    for i, p in enumerate(nodes):
        for o in offs:
            j = lin.get(tuple(p + o - 1))
            if j is not None and j > i:
                rows.append(i)
                cols.append(j)
                w.append(float(np.linalg.norm((o - 1) * sp)))
    g = coo_matrix((w, (rows, cols)), shape=(len(nodes), len(nodes))).tocsr()
    d0 = dijkstra(g, directed=False, indices=0)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da, pred = dijkstra(g, directed=False, indices=a, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    path = [b]
    while path[-1] != a:
        path.append(int(pred[path[-1]]))
    vox = nodes[path]
    ends = [edt[tuple(vox[0])], edt[tuple(vox[-1])]]
    xyz = to_mm((vox - 1 + lo).astype(float), affine)
    if len(xyz) > smooth:
        k = np.ones(smooth) / smooth
        core = np.stack([np.convolve(xyz[:, i], k, mode="valid") for i in range(3)], axis=1)
        xyz = np.vstack([xyz[:1], core, xyz[-1:]])
    seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1)

    def tip(p, q, e):
        d = p - q
        n = np.linalg.norm(d)
        return p + (d / n * e if n > 0 else 0)

    k = min(3, len(xyz) - 1)
    p0, p1 = tip(xyz[0], xyz[k], ends[0]), tip(xyz[-1], xyz[-1 - k], ends[1])
    return {"arc_length": float(seg.sum() + ends[0] + ends[1]), "chord": chord(p0, p1), "component_fraction": frac}


def hip_bone(mask, affine) -> dict:
    """Hip-bone height (extent along its first principal axis, iliac crest to ischial tuberosity) and iliac breadth
    (the largest distance between two points of the bone above its centroid along that axis, ASIS to PSIS)."""
    P = points(mask, affine)
    c, ax = principal_axes(P)
    upper = P[(P - c) @ ax[0] > 0]
    return {"height": extent(P, ax[0], affine), "iliac_breadth": max_distance(upper)}
