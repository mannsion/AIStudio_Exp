"""S5 `parts`: the body's skeleton graph (3d-implementation.md §11 S5) from three computations that must agree.

- MCF: a mean-curvature-flow skeleton by Laplacian contraction (Au et al. 2008), implemented here on scipy: each step solves
  [W_L L; W_H] p' = [0; W_H p] in least squares, with L the row-normalised non-negative cotangent Laplacian of the input, W_L
  growing by CONTRACT_GROWTH and W_H = sqrt(A0 / A) per vertex so a collapsed one-ring holds still. The contracted points are
  clustered on a grid, joined where the mesh joins them, spanning-treed and pruned; their junctions are the MCF's.
- Reeb: geodesic distance (heat method, potpourri3d) from the pelvis ring (the vertices in a one-edge slab at the root's height
  whose centroid lies nearest the root), cut into level-set bands; every band's connected pieces are the graph's nodes, joined
  to the previous band. Short leaf branches (< PRUNE of height) fold into their junction, junctions closer than MERGE merge.
- Concavity: the minima rule; vertices whose smoothed minimum principal curvature is below -SEAM_CURVATURE / height form seam
  loops, and the seams round a junction (within SEAM_ASSIGN of height) put it at the mean of their centres.

The fused graph has the Reeb graph's topology (a tree from the root), junctions at the mean of the three positions that agree
within MATCH of height, leaves and centreline samples on the contracted (medial) points with the mean distance from the
surface as radius. Height is the body's +Y extent.

Input `body.glb`. Params: `root` (Vec3, the pelvis hint), `bands` (level sets, default 64; never thinner than 1.5 mean
edges). Writes `vertex-arc.u32` (per input vertex, 0xffffffff where no arc: other pieces of the file). Result: { root, nodes,
arcs: { id, from, to, centreline, radii, length }[], junctions: { mcf, reeb, concavity }, junctionSpread (the largest distance
between matched junctions of the three, over height; 1 when one computation has junctions and another none), limbs (leaves
other than the head, the topmost leaf above the root), vertexArc }.
"""

from __future__ import annotations

import heapq
from typing import Any, Callable

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh

OP = "skeleton"

OUTPUT = "vertex-arc.u32"
NONE = 0xFFFFFFFF
BANDS = 64
PRUNE = 0.08  # a leaf branch shorter than this fraction of height is a bump or a finger, folded into its junction
MERGE = 0.04  # junctions closer than this fraction of height are one junction
MATCH = 0.1  # positions of the three further apart than this fraction of height are not fused
SEAM_ASSIGN = 0.15  # a seam belongs to the nearest Reeb junction within this fraction of height
SEAM_CURVATURE = 20.0  # a concave seam vertex: minimum principal curvature below -this / height
SEAM_VERTICES = 6
CLUSTER = 0.02  # contracted points are clustered on a grid of this fraction of height
CONTRACT_ITERATIONS = 14
CONTRACT_GROWTH = 3.0
CONTRACT_STOP = 1e-4  # contraction ends once the surface area is this fraction of the original
WH_MAX = 1e6
COT_CLIP = 1e3
TINY = 1e-30


# --- mesh helpers (labels.py uses them too) ---

def orient(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The faces wound counter-clockwise seen from outside (by the sign of the enclosed volume), so normals point out."""
    v = vertices[faces]
    signed = float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum())
    return faces[:, [0, 2, 1]] if signed < 0 else faces


def edges_of(faces: np.ndarray) -> np.ndarray:
    """Every undirected edge once (k, 2), lower vertex first."""
    e = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    return np.unique(e, axis=0)


def adjacency(edges: np.ndarray, n: int) -> Any:
    from scipy.sparse import coo_matrix

    i, j = edges[:, 0], edges[:, 1]
    data = np.ones(2 * len(edges))
    return coo_matrix((data, (np.concatenate([i, j]), np.concatenate([j, i]))), shape=(n, n)).tocsr()


def _corners(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per face corner (m, 3), corner k at vertex faces[:, k]: the angle and its cotangent."""
    p = [vertices[faces[:, k]] for k in range(3)]
    angles, cots = [], []
    for k in range(3):
        u, w = p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]
        cross = np.linalg.norm(np.cross(u, w), axis=1)
        dot = np.einsum("ij,ij->i", u, w)
        angles.append(np.arctan2(cross, dot))
        cots.append(np.clip(dot / np.maximum(cross, TINY), -COT_CLIP, COT_CLIP))
    return np.stack(angles, 1), np.stack(cots, 1)


def cotangent_matrix(vertices: np.ndarray, faces: np.ndarray) -> Any:
    """Symmetric sparse W with w_ij = (cot α + cot β) / 2 over the edge's two opposite corners."""
    from scipy.sparse import coo_matrix

    _, cot = _corners(vertices, faces)
    i = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    j = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    w = 0.5 * np.concatenate([cot[:, 0], cot[:, 1], cot[:, 2]])
    n = len(vertices)
    half = coo_matrix((w, (i, j)), shape=(n, n))
    return (half + half.T).tocsr()


def ring_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per vertex: the area of the faces round it."""
    v = vertices
    area = 0.5 * np.linalg.norm(np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]]), axis=1)
    return np.bincount(faces.ravel(), np.repeat(area, 3), minlength=len(vertices))


def min_curvature(vertices: np.ndarray, faces: np.ndarray, edges: np.ndarray | None = None, smooth: int = 2) -> np.ndarray:
    """Per vertex the minimum principal curvature, kmin = H - sqrt(H² - K) (cotangent mean curvature, angle-defect Gaussian
    curvature, barycentric areas), averaged over the one-ring `smooth` times. Faces must be wound outward (`orient`): a sphere
    of radius r gives 1/r, a concave crease a large negative value."""
    n = len(vertices)
    v = vertices
    cross = np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]])
    area = np.bincount(faces.ravel(), np.repeat(np.linalg.norm(cross, axis=1) / 6.0, 3), minlength=n)
    normal = np.stack([np.bincount(faces.ravel(), np.repeat(cross[:, k], 3), minlength=n) for k in range(3)], 1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), TINY)
    area = np.maximum(area, max(float(area.mean()), TINY) * 1e-6)
    w = cotangent_matrix(vertices, faces)
    # Σ w_ij (x_i - x_j) / A = 2 H n, n outward.
    lap = np.asarray(w.sum(axis=1)).ravel()[:, None] * v - w @ v
    mean = 0.5 * np.einsum("ij,ij->i", lap, normal) / area
    angles, _ = _corners(vertices, faces)
    gauss = (2.0 * np.pi - np.bincount(faces.ravel(), angles.ravel(), minlength=n)) / area
    kmin = mean - np.sqrt(np.maximum(mean * mean - gauss, 0.0))
    if smooth > 0:
        adj = adjacency(edges if edges is not None else edges_of(faces), n)
        degree = np.asarray(adj.sum(axis=1)).ravel()
        for _ in range(smooth):
            kmin = (adj @ kmin + kmin) / (degree + 1.0)
    return kmin


def _components(edges: np.ndarray, n: int) -> tuple[int, np.ndarray]:
    from scipy.sparse.csgraph import connected_components

    return connected_components(adjacency(edges, n), directed=False)


def _vec3(value: Any, name: str) -> np.ndarray:
    try:
        v = np.asarray(value, np.float64).reshape(3)
    except Exception:
        raise ValueError(f"{name} must be [x, y, z].") from None
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be finite.")
    return v


# --- (a) mean-curvature-flow skeleton ---

def contract(vertices: np.ndarray, faces: np.ndarray, edges: np.ndarray, check: Callable[[], None] = lambda: None,
             iterations: int = CONTRACT_ITERATIONS) -> np.ndarray:
    """Laplacian contraction (Au et al. 2008): the vertices pulled onto the medial curves, per vertex (n, 3)."""
    from scipy.sparse import coo_matrix, diags, identity
    from scipy.sparse.linalg import splu

    n = len(vertices)
    w = cotangent_matrix(vertices, faces).tocoo()
    positive = np.clip(w.data, 0.0, None)
    scale = float(positive[positive > 0].mean()) if np.any(positive > 0) else 1.0
    w = coo_matrix((positive, (w.row, w.col)), shape=(n, n)).tocsr() + adjacency(edges, n) * (1e-3 * scale)
    degree = np.asarray(w.sum(axis=1)).ravel()
    lap = (identity(n, format="csr") - diags(1.0 / np.maximum(degree, TINY)) @ w).tocsr()
    ltl = (lap.T @ lap).tocsc()
    area0 = ring_areas(vertices, faces)
    total0 = float(area0.sum())
    wl, wh = 1.0, np.ones(n)
    p = np.array(vertices, np.float64)
    for _ in range(iterations):
        check()
        system = ((wl * wl) * ltl + diags(wh * wh)).tocsc()
        p = splu(system).solve((wh * wh)[:, None] * p)
        ring = ring_areas(p, faces)
        wh = np.clip(np.sqrt(area0 / np.maximum(ring, TINY)), 1.0, WH_MAX)
        wl *= CONTRACT_GROWTH
        if total0 <= 0 or float(ring.sum()) / total0 < CONTRACT_STOP:
            break
    return p


def _branch(adj: dict[int, dict[int, float]], leaf: int) -> tuple[list[int], int | None, float]:
    """From a leaf to the first node of degree ≥ 3: the nodes before it, that node (None when there is none) and the length."""
    path, length, prev, x = [leaf], 0.0, -1, leaf
    while True:
        nxt = [y for y in adj[x] if y != prev]
        if len(nxt) != 1:
            return path, None, length
        y = nxt[0]
        length += adj[x][y]
        if len(adj[y]) >= 3:
            return path, y, length
        path.append(y)
        prev, x = x, y


def _merge_points(points: list[np.ndarray], distance: float) -> list[np.ndarray]:
    """Single-linkage groups of points closer than `distance`, each as its mean."""
    group = list(range(len(points)))

    def find(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if np.linalg.norm(points[i] - points[j]) < distance:
                group[find(i)] = find(j)
    roots = sorted({find(i) for i in range(len(points))})
    return [np.mean([points[i] for i in range(len(points)) if find(i) == r], axis=0) for r in roots]


def mcf_junctions(points: np.ndarray, edges: np.ndarray, cell: float, prune: float, merge: float) -> list[np.ndarray]:
    """The contracted points clustered on a grid, joined where mesh edges join them, minimum-spanning-treed; leaf branches
    shorter than `prune` are cut until none is; nodes of degree ≥ 3 are junctions, merged within `merge`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    keys = np.floor(points / cell).astype(np.int64)
    _, cid = np.unique(keys, axis=0, return_inverse=True)
    cid = np.asarray(cid).reshape(-1)
    k = int(cid.max()) + 1
    count = np.bincount(cid, minlength=k).astype(np.float64)
    centre = np.stack([np.bincount(cid, points[:, a], minlength=k) for a in range(3)], 1) / count[:, None]
    a, b = cid[edges[:, 0]], cid[edges[:, 1]]
    cut = a != b
    pairs = np.unique(np.stack([np.minimum(a[cut], b[cut]), np.maximum(a[cut], b[cut])], 1), axis=0)
    if not len(pairs):
        return []
    weight = np.linalg.norm(centre[pairs[:, 0]] - centre[pairs[:, 1]], axis=1) + 1e-12
    tree = minimum_spanning_tree(coo_matrix((weight, (pairs[:, 0], pairs[:, 1])), shape=(k, k))).tocoo()
    adj: dict[int, dict[int, float]] = {i: {} for i in range(k)}
    for x, y, w in zip(tree.row.tolist(), tree.col.tolist(), tree.data.tolist()):
        adj[x][y] = w
        adj[y][x] = w
    while True:
        cuts = []
        for leaf in [x for x, ys in adj.items() if len(ys) == 1]:
            path, junction, length = _branch(adj, leaf)
            if junction is not None and length < prune:
                cuts.append(path)
        if not cuts:
            break
        for path in cuts:
            for x in path:
                for y in list(adj.get(x, {})):
                    adj[y].pop(x, None)
                adj.pop(x, None)
    found = [centre[x] for x, ys in adj.items() if len(ys) >= 3]
    return _merge_points(found, merge)


# --- (b) Reeb graph of geodesic distance ---

def source_ring(vertices: np.ndarray, edges: np.ndarray, root: np.ndarray, slab: float) -> np.ndarray:
    """The vertices within `slab` of the root's height, the connected piece of them whose centroid is nearest the root (the
    pelvis ring); the nearest vertex when the slab is empty."""
    near = np.abs(vertices[:, 1] - root[1]) <= slab
    idx = np.flatnonzero(near)
    if not len(idx):
        return np.array([int(np.argmin(np.linalg.norm(vertices - root, axis=1)))])
    inside = near[edges[:, 0]] & near[edges[:, 1]]
    _, comp = _components(edges[inside], len(vertices))
    _, local = np.unique(comp[idx], return_inverse=True)
    local = np.asarray(local).reshape(-1)
    count = np.bincount(local).astype(np.float64)
    centre = np.stack([np.bincount(local, vertices[idx, a]) for a in range(3)], 1) / count[:, None]
    return idx[local == int(np.argmin(np.linalg.norm(centre - root, axis=1)))]


def geodesic(vertices: np.ndarray, faces: np.ndarray, sources: np.ndarray) -> np.ndarray:
    """Heat-method geodesic distance from the source vertices (potpourri3d)."""
    import potpourri3d as pp3d

    solver = pp3d.MeshHeatMethodDistanceSolver(np.ascontiguousarray(vertices, np.float64), np.ascontiguousarray(faces, np.int64))
    d = np.asarray(solver.compute_distance_multisource([int(s) for s in sources]), np.float64)
    if not np.all(np.isfinite(d)):
        raise ValueError("The geodesic distance from the root is not finite everywhere on the body.")
    return np.maximum(d, 0.0)


class Tree:
    """Band components as a tree from the root: parent, children, mean geodesic distance and the components folded in."""

    def __init__(self, parent: dict[int, int], children: dict[int, set[int]], dist: np.ndarray, root: int):
        self.parent, self.children, self.dist, self.root = parent, children, dist, root
        self.members: dict[int, list[int]] = {c: [c] for c in children}

    def _up(self, node: int) -> tuple[list[int], int]:
        """From `node` up through single-child nodes: the path and the first ancestor that is the root or branches."""
        path, x = [node], node
        while self.parent[x] != self.root and len(self.children[self.parent[x]]) == 1:
            x = self.parent[x]
            path.append(x)
        return path, self.parent[x]

    def _absorb(self, path: list[int], into: int) -> None:
        self.children[into].discard(path[-1])
        for x in path:
            self.members[into] += self.members.pop(x)
            del self.children[x]
            del self.parent[x]

    def prune(self, length: float) -> None:
        while True:
            cuts = []
            for leaf in [c for c, ch in self.children.items() if not ch and c != self.root]:
                path, top = self._up(leaf)
                if top == self.root and len(self.children[top]) == 1:
                    continue
                if self.dist[leaf] - self.dist[top] < length:
                    cuts.append((path, top))
            if not cuts:
                return
            for path, top in cuts:
                self._absorb(path, top)

    def merge(self, length: float) -> None:
        while True:
            best = None
            for j, ch in self.children.items():
                if j == self.root or len(ch) < 2:
                    continue
                path, top = self._up(j)
                gap = float(self.dist[j] - self.dist[top])
                if gap < length and (best is None or gap < best[0]):
                    best = (gap, path, top, j)
            if best is None:
                return
            _, path, top, j = best
            moved = self.children[j]
            self._absorb(path, top)
            for c in moved:
                self.parent[c] = top
                self.children[top].add(c)


def reeb_tree(edges: np.ndarray, n: int, d: np.ndarray, bands: int, mean_edge: float, sources: np.ndarray) -> tuple[Tree, np.ndarray, int]:
    """Level-set bands of `d`, their connected pieces as nodes, a spanning tree grown from the source band by band (each
    piece's parent the already reached neighbour of a lower band sharing the most edges). Returns the tree, the piece of every
    vertex and the piece count."""
    from scipy.sparse.csgraph import connected_components

    top = float(d.max())
    count_bands = int(max(4, min(bands, top / (1.5 * mean_edge)))) if mean_edge > 0 else bands
    width = top / count_bands if top > 0 else 1.0
    band = np.minimum((d / width).astype(np.int64), count_bands - 1)
    i, j = edges[:, 0], edges[:, 1]
    same = band[i] == band[j]
    count, comp = connected_components(adjacency(edges[same], n), directed=False)
    cband = np.zeros(count, np.int64)
    cband[comp] = band
    dist = np.bincount(comp, d, minlength=count) / np.maximum(np.bincount(comp, minlength=count), 1)
    a, b = comp[i[~same]], comp[j[~same]]
    cross = a != b
    keys, shared = np.unique(np.minimum(a[cross], b[cross]) * count + np.maximum(a[cross], b[cross]), return_counts=True)
    adj: list[dict[int, int]] = [{} for _ in range(count)]
    for key, c in zip(keys.tolist(), shared.tolist()):
        x, y = divmod(key, count)
        adj[x][y] = c
        adj[y][x] = c
    root = int(np.bincount(comp[sources], minlength=count).argmax())
    parent: dict[int, int] = {root: -1}
    children: dict[int, set[int]] = {root: set()}
    heap = [(int(cband[root]), root)]
    seen = set()
    while heap:
        _, c = heapq.heappop(heap)
        if c in seen:
            continue
        if c != root:
            reached = [x for x in adj[c] if x in seen]
            if not reached:
                continue
            lower = [x for x in reached if cband[x] < cband[c]] or reached
            p = max(lower, key=lambda x: (adj[c][x], -x))
            parent[c] = p
            children[c] = set()
            children[p].add(c)
        seen.add(c)
        for x in adj[c]:
            if x not in seen:
                heapq.heappush(heap, (int(cband[x]), x))
    return Tree(parent, children, dist, root), comp, count


# --- (c) concavity seams ---

def concave_seams(vertices: np.ndarray, faces: np.ndarray, edges: np.ndarray, height: float) -> list[np.ndarray]:
    """The centres of the concave seam loops (minima rule): connected vertices of strongly negative minimum curvature."""
    kmin = min_curvature(vertices, faces, edges)
    seam = kmin < -SEAM_CURVATURE / height
    inside = seam[edges[:, 0]] & seam[edges[:, 1]]
    _, comp = _components(edges[inside], len(vertices))
    idx = np.flatnonzero(seam)
    if not len(idx):
        return []
    _, local = np.unique(comp[idx], return_inverse=True)
    local = np.asarray(local).reshape(-1)
    count = np.bincount(local)
    centre = np.stack([np.bincount(local, vertices[idx, a]) for a in range(3)], 1) / count[:, None]
    return [centre[c] for c in np.flatnonzero(count >= SEAM_VERTICES)]


# --- fusion ---

def spread(reeb: list[np.ndarray], mcf: list[np.ndarray], concavity: dict[int, np.ndarray], height: float) -> float:
    """The largest distance between matched junctions (each Reeb junction to its nearest MCF junction and back, each
    concavity point to its Reeb junction and that junction's nearest MCF junction), over height."""
    if not reeb and not mcf:
        return 0.0
    if not reeb or not mcf:
        return 1.0
    r, m = np.asarray(reeb), np.asarray(mcf)
    dist = np.linalg.norm(r[:, None] - m[None], axis=2)
    gaps = dist.min(axis=1).tolist() + dist.min(axis=0).tolist()
    for j, c in concavity.items():
        gaps.append(float(np.linalg.norm(c - r[j])))
        gaps.append(float(np.linalg.norm(c - m[int(dist[j].argmin())])))
    return float(max(gaps) / height)


def _group(points: list[np.ndarray], reeb: list[np.ndarray], reach: float) -> tuple[dict[int, np.ndarray], list[np.ndarray]]:
    """Points grouped by their nearest Reeb junction within `reach`: each group's mean by junction index, and the points
    near none."""
    groups: dict[int, list[np.ndarray]] = {}
    apart: list[np.ndarray] = []
    r = np.asarray(reeb)
    for p in points:
        if not len(r):
            apart.append(p)
            continue
        gap = np.linalg.norm(r - p, axis=1)
        j = int(gap.argmin())
        if gap[j] <= reach:
            groups.setdefault(j, []).append(p)
        else:
            apart.append(p)
    return {j: np.mean(g, axis=0) for j, g in groups.items()}, apart


def _fill(arc: np.ndarray, edges: np.ndarray) -> None:
    """Unassigned vertices take a neighbour's arc until none can."""
    i, j = edges[:, 0], edges[:, 1]
    while True:
        a, b = arc[i], arc[j]
        left = (a == NONE) & (b != NONE)
        right = (b == NONE) & (a != NONE)
        if not left.any() and not right.any():
            return
        arc[i[left]] = b[left]
        arc[j[right]] = a[right]


def run(job: Job) -> dict:
    params = job.params or {}
    root = _vec3(params.get("root"), "root")
    bands = int(params.get("bands", BANDS))
    if bands < 4:
        raise ValueError("bands must be at least 4.")
    job.progress("reading", 0, 6)
    vertices, faces = load_mesh(job.input("body.glb"))
    n_all = len(vertices)
    faces = orient(vertices, faces)
    all_edges = edges_of(faces)
    start = int(np.argmin(np.linalg.norm(vertices - root, axis=1)))
    _, piece = _components(all_edges, n_all)
    keep = np.flatnonzero(piece == piece[start])
    remap = np.full(n_all, -1, np.int64)
    remap[keep] = np.arange(len(keep))
    f = remap[faces]
    f = f[(f >= 0).all(axis=1)]
    e = remap[all_edges]
    e = e[(e >= 0).all(axis=1)]
    v = vertices[keep]
    if not len(f):
        raise ValueError("The body has no triangles round the root.")
    height = float(np.ptp(v[:, 1])) or float(np.linalg.norm(np.ptp(v, axis=0)))
    if height <= 0:
        raise ValueError("The body has no extent.")
    mean_edge = float(np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1).mean())

    job.progress("geodesics", 1, 6)
    sources = source_ring(v, e, root, mean_edge)
    d = geodesic(v, f, sources)
    job.progress("contracting", 2, 6)
    medial = contract(v, f, e, job.check)
    job.progress("seams", 3, 6)
    seams = concave_seams(v, f, e, height)
    job.progress("graph", 4, 6)
    tree, comp, count = reeb_tree(e, len(v), d, bands, mean_edge, sources)
    tree.prune(PRUNE * height)
    tree.merge(MERGE * height)
    mcf = mcf_junctions(medial, e, CLUSTER * height, PRUNE * height, MERGE * height)

    order = np.argsort(comp, kind="stable")
    own = np.split(order, np.cumsum(np.bincount(comp, minlength=count))[:-1])

    def medial_of(c: int) -> np.ndarray:
        return medial[own[c]].mean(axis=0)

    def radius_of(c: int) -> float:
        return float(np.linalg.norm(v[own[c]] - medial_of(c), axis=1).mean())

    # Topology: key nodes (root, branchings, leaves) breadth first, the chains between them.
    ch = tree.children
    keys = [tree.root]
    links: list[tuple[int, list[int]]] = []
    i = 0
    while i < len(keys):
        k = keys[i]
        i += 1
        for c in sorted(ch[k]):
            chain, x = [c], c
            while len(ch[x]) == 1:
                x = next(iter(ch[x]))
                chain.append(x)
            links.append((k, chain))
            keys.append(x)

    junction_keys = [k for k in keys if (k == tree.root and len(ch[k]) >= 3) or (k != tree.root and len(ch[k]) >= 2)]
    reeb = [v[own[k]].mean(axis=0) for k in junction_keys]
    concavity, _ = _group(seams, reeb, SEAM_ASSIGN * height)
    # The MCF tree splits one junction where limbs join the trunk at different points; its junctions round a Reeb junction
    # are one junction at their mean, and the ones near no Reeb junction stay apart (and count against the spread).
    grouped, apart = _group(mcf, reeb, SEAM_ASSIGN * height)

    position: dict[int, np.ndarray] = {tree.root: root}
    for j, k in enumerate(junction_keys):
        points = [reeb[j]]
        mcf_match = j in grouped and float(np.linalg.norm(grouped[j] - reeb[j])) <= MATCH * height
        conc_match = j in concavity and float(np.linalg.norm(concavity[j] - reeb[j])) <= MATCH * height
        if mcf_match:
            points.append(grouped[j])
        if conc_match:
            points.append(concavity[j])
        pos = np.mean(points, axis=0)
        position[k] = pos
        if len(points) >= 2:
            reeb[j] = 0.75 * pos + 0.25 * reeb[j]
            if mcf_match:
                grouped[j] = 0.75 * pos + 0.25 * grouped[j]
            if conc_match:
                concavity[j] = 0.75 * pos + 0.25 * concavity[j]
    mcf = [grouped[j] for j in sorted(grouped)] + apart
    for k in keys:
        if k not in position:
            position[k] = medial_of(k)

    root_vertex = int(remap[start])
    nodes = []
    for index, k in enumerate(keys):
        kind = "root" if k == tree.root else ("junction" if len(ch[k]) >= 2 else "leaf")
        if k == tree.root:
            vertex = root_vertex
        else:
            local = own[k][int(np.linalg.norm(v[own[k]] - position[k], axis=1).argmin())]
            vertex = int(local)
        nodes.append({"id": index, "kind": kind, "position": [float(x) for x in position[k]], "vertex": int(keep[vertex])})
    node_of = {k: index for index, k in enumerate(keys)}

    arc = np.full(len(v), NONE, np.int64)
    arcs = []
    for a, (k, chain) in enumerate(links):
        to = chain[-1]
        line = [position[k]] + [medial_of(c) for c in chain[:-1]] + [position[to]]
        radii = [radius_of(chain[0])] + [radius_of(c) for c in chain[:-1]] + [radius_of(to)]
        length = float(np.linalg.norm(np.diff(np.asarray(line), axis=0), axis=1).sum())
        arcs.append({
            "id": a, "from": node_of[k], "to": node_of[to], "centreline": [[float(x) for x in p] for p in line],
            "radii": radii, "length": length,
        })
        for c in chain:
            for member in tree.members[c]:
                arc[own[member]] = a
    if arcs:
        _fill(arc, e)
    out = np.full(n_all, NONE, np.uint32)
    out[keep] = arc.astype(np.uint32)
    out.astype("<u4").tofile(job.output(OUTPUT))

    leaves = [k for k in keys if k != tree.root and not ch[k]]
    head = max(leaves, key=lambda k: position[k][1], default=None)
    limbs = len(leaves) - (1 if head is not None and position[head][1] > root[1] else 0)
    job.progress("done", 6, 6)
    return {
        "root": node_of[tree.root],
        "nodes": nodes,
        "arcs": arcs,
        "junctions": {
            "mcf": [[float(x) for x in p] for p in mcf],
            "reeb": [[float(x) for x in p] for p in reeb],
            "concavity": [[float(x) for x in concavity[j]] for j in sorted(concavity)],
        },
        "junctionSpread": spread(reeb, mcf, concavity, height),
        "limbs": int(limbs),
        "vertexArc": {"file": OUTPUT, "dtype": "u32", "shape": [int(n_all)]},
    }
