"""Registration and transfer: similarity and rigid ICP, Amberg non-rigid ICP (landmarks first, then closest points with a stiffness term),
exact closest points on a triangle mesh, and Sumner & Popovic deformation transfer solved with one sparse LU for all shapes."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree


def umeyama(src, dst, scale=True):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(b.T @ a / len(src))
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    k = float((d * np.diag(s)).sum() / ((a ** 2).sum() / len(src))) if scale else 1.0
    return k, r, mu_d - k * r @ mu_s


def apply(sim, p):
    k, r, t = sim
    return k * p @ r.T + t


def vertex_normals(v, f):
    n = np.zeros_like(v)
    c = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class Surface:
    """The person's head as a dense cloud with normals: nearest-point queries stand in for closest points on the triangles."""

    def __init__(self, v, f, count=300000, seed=0):
        import trimesh
        mesh = trimesh.Trimesh(v, f, process=False)
        pts, fi = trimesh.sample.sample_surface(mesh, count, seed=seed)
        vn = vertex_normals(v, f)
        self.p = np.vstack([v, pts])
        self.n = np.vstack([vn, mesh.face_normals[fi]])
        self.tree = cKDTree(self.p)

    def query(self, q):
        d, i = self.tree.query(q)
        return d, self.p[i], self.n[i]


def closest_on_mesh(q, v, f, k=8, tree=None, chunk=30000):
    """Chunked: Exact closest point on the triangles of (v, f) for every row of q, among the k triangles with the nearest centroids.
    Returns triangle, barycentric weights (n, 3), distance."""
    tree = tree or cKDTree(v[f].mean(1))
    parts = [_closest(q[i:i + chunk], v, f, k, tree) for i in range(0, len(q), chunk)]
    return tuple(np.concatenate(x) for x in zip(*parts))


def _closest(q, v, f, k, tree):
    _, cand = tree.query(q, k=min(k, len(f)))
    cand = cand.reshape(len(q), -1)
    a, b, c = v[f[cand, 0]], v[f[cand, 1]], v[f[cand, 2]]
    p = q[:, None, :]
    ab, ac, ap = b - a, c - a, p - a
    d00, d01, d11 = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    d20, d21 = (ap * ab).sum(-1), (ap * ac).sum(-1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-30, 1e-30, d00 * d11 - d01 * d01)
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    bu = 1 - bv - bw
    bary = np.stack([bu, bv, bw], -1)
    inside = (bary >= 0).all(-1)
    best = np.where(inside[..., None], bary, 0.0)
    dist = np.where(inside, np.linalg.norm(p - (a * bu[..., None] + b * bv[..., None] + c * bw[..., None]), axis=-1), np.inf)
    # outside: nearest point on the three edges
    for (i, j) in ((0, 1), (1, 2), (0, 2)):
        pa = [a, b, c][i]
        pb = [a, b, c][j]
        e = pb - pa
        t = np.clip(((p - pa) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-30), 0, 1)
        pt = pa + e * t[..., None]
        dd = np.linalg.norm(p - pt, axis=-1)
        better = ~inside & (dd < dist)
        w = np.zeros_like(bary)
        w[..., i] = 1 - t
        w[..., j] = t
        best = np.where(better[..., None], w, best)
        dist = np.where(better, dd, dist)
    pick = dist.argmin(1)
    r = np.arange(len(q))
    return cand[r, pick], best[r, pick], dist[r, pick]


def edges_of(f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(1)
    return np.unique(e, axis=0)


def rigid_icp(x, target, sim, iters=25, keep=0.8):
    """Similarity ICP with the worst 20 % of pairs dropped each round (hair, mouth interior, missing ears)."""
    for _ in range(iters):
        cur = apply(sim, x)
        d, p, _ = target.query(cur)
        order = np.argsort(d)[:int(len(d) * keep)]
        sim = umeyama(x[order], p[order])
    return sim


def nricp(x, f, fit, target, lm_idx, lm_pts, schedule, say=None, stop=0.0, floor=0.05):
    """Amberg, Romdhani & Vetter 2007 on affine-per-vertex unknowns. x (n,3) is the template already similarity-fitted and scaled so the head
    is about 1 unit tall. Returns the deformed vertices and the final rms distance of the fitting vertices to the surface."""
    n = len(x)
    xh = np.hstack([x, np.ones((n, 1))])
    e = edges_of(f)
    ne = len(e)
    r = np.arange(ne)[:, None] * 4 + np.arange(4)[None]
    cols_i = (e[:, :1] * 4 + np.arange(4)[None]).ravel()
    cols_j = (e[:, 1:] * 4 + np.arange(4)[None]).ravel()
    s = sp.coo_matrix((np.r_[np.ones(ne * 4), -np.ones(ne * 4)], (np.r_[r.ravel(), r.ravel()], np.r_[cols_i, cols_j])), shape=(4 * ne, 4 * n)).tocsr()
    ss = (s.T @ s).tocsr()
    t = np.tile(np.vstack([np.eye(3), np.zeros((1, 3))])[None], (n, 1, 1))

    def rows(idx, w):
        m = len(idx)
        rr = np.repeat(np.arange(m), 4)
        cc = (idx[:, None] * 4 + np.arange(4)[None]).ravel()
        return sp.coo_matrix(((w[:, None] * xh[idx]).ravel(), (rr, cc)), shape=(m, 4 * n)).tocsr()

    lm = rows(lm_idx, np.ones(len(lm_idx))) if lm_idx is not None and len(lm_idx) else None
    ident = sp.identity(4 * n, format='csr') * 1e-6
    rms = 0.0
    stages = list(schedule)
    k = 0
    while k < len(stages):
        alpha, beta = stages[k]
        k += 1
        for inner in range(4):
            cur = np.einsum('ni,nij->nj', xh, t)
            d, p, nrm = target.query(cur[fit])
            vn = vertex_normals(cur, f)[fit]
            cut = max(3.0 * np.median(d), 0.01)
            ok = (d < cut) & ((vn * nrm).sum(1) > 0.2)
            idx = fit[ok]
            dm = rows(idx, np.ones(len(idx)))
            rhs = dm.T @ p[ok]
            nm = alpha ** 2 * ss + dm.T @ dm + ident
            if lm is not None and beta > 0:
                nm = nm + beta ** 2 * (lm.T @ lm)
                rhs = rhs + beta ** 2 * (lm.T @ lm_pts)
            sol = spl.splu(nm.tocsc()).solve(np.asarray(rhs))
            new = sol.reshape(n, 4, 3)
            moved = float(np.abs(np.einsum('ni,nij->nj', xh, new) - cur).max())
            t = new
            if moved < 1e-4:
                break
        d, _, _ = target.query(np.einsum('ni,nij->nj', xh, t)[fit])
        rms = float(np.sqrt((np.sort(d)[:int(len(d) * 0.95)] ** 2).mean()))
        if say:
            say(alpha, rms)
        if k == len(stages) and stop and rms > stop and alpha * 0.5 >= floor:
            stages.append((alpha * 0.5, 0.0))
    return np.einsum('ni,nij->nj', xh, t), rms


def triangle_frames(v, f):
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    c = np.cross(e1, e2)
    a = np.linalg.norm(c, axis=1)
    n = c / np.sqrt(np.maximum(a, 1e-12))[:, None]
    return np.stack([e1, e2, n], axis=2), a / 2, e1, e2


def deformation_transfer(s0, shapes, r0, f, anchors, pin, lam_anchor=0.02, lam_pin=10.0):
    """Sumner & Popovic 2004 between two meshes of one topology: each triangle's deformation gradient Q = S~ S^-1 of the source is imposed
    on the target's edges, d_j - d_i = (Q - I)(r_j - r_i), as a least-squares solve for the target displacement d.
    s0 (n,3) source neutral, shapes (K,n,3) source displacements, r0 (n,3) target neutral, anchors (K,n,3) soft guess of d (the source
    displacement carried by the global similarity) which fixes the translation, pin (n,) true where the source never moves.
    One LU factorisation serves all K shapes. Returns (K,n,3)."""
    n = len(s0)
    fs, _, _, _ = triangle_frames(s0, f)
    ft, area, e1, e2 = triangle_frames(r0, f)
    good = np.abs(np.linalg.det(fs)) > 1e-16
    inv = np.linalg.inv(np.where(good[:, None, None], fs, np.eye(3)))
    w = np.sqrt(area / max(area.mean(), 1e-30))
    w = np.where(good, w, 0.0)
    nf = len(f)
    rows = np.arange(2 * nf)
    m = sp.coo_matrix((np.r_[np.repeat(w, 2), -np.repeat(w, 2)], (np.r_[rows, rows], np.r_[f[:, [1, 2]].ravel(), np.repeat(f[:, 0], 2)])), shape=(2 * nf, n)).tocsr()
    k = len(shapes)
    rhs = np.zeros((n, k * 3))
    for i in range(k):
        deformed = triangle_frames(s0 + shapes[i], f)[0]
        q = deformed @ inv
        dq = q - np.eye(3)[None]
        b1 = np.einsum('fij,fj->fi', dq, e1) * w[:, None]
        b2 = np.einsum('fij,fj->fi', dq, e2) * w[:, None]
        b = np.empty((2 * nf, 3))
        b[0::2], b[1::2] = b1, b2
        rhs[:, i * 3:i * 3 + 3] = m.T @ b + lam_anchor * anchors[i]
    reg = lam_anchor + lam_pin * pin.astype(float)
    sol = spl.splu((m.T @ m + sp.diags(reg)).tocsc()).solve(rhs)
    return sol.reshape(n, k, 3).transpose(1, 0, 2)


def boundary_loops(f):
    """Ordered vertex loops of the boundary edges of a triangle mesh."""
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = np.sort(e, 1)
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    edges = e[cnt[inv.ravel()] == 1]
    nxt = {}
    for a, b in edges.tolist():
        nxt[a] = b
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen and cur in nxt:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if len(loop) > 3:
            loops.append(loop)
    return loops
