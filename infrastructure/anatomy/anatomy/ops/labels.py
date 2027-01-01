"""S5 `parts` labels (3d-implementation.md §11 S5): per-triangle part votes smoothed into one label per triangle by a random
walk (Grady 2006; Lai et al. 2009 on meshes) on the triangle dual graph.

Two triangles sharing an edge are joined with conductance |edge| / |centroid distance| (the cotangent-like dual weight), times
exp(-creaseWeight · c), c = max(0, -kmin) · diagonal / CREASE_SCALE with kmin the smoothed minimum principal curvature of the
edge's vertices (skeleton.min_curvature): walks rarely cross concave creases, so cuts fall there (the minima rule). A triangle
whose vote share for one label is at least `seedThreshold` is a seed of it; every label's Dirichlet problem is solved over the
other triangles with one sparse factorisation. A tiny pull (REGULARIZE) toward each triangle's own vote shares keeps regions
without seeds solvable: they take their votes.

Inputs `body.glb` and `votes.f32` (f32 little-endian, triangles × labels, row-major). Params: `labels` (names, at least one),
`seedThreshold` (default 0.8), `creaseWeight` (default 3; 0 ignores creases). Writes `labels.u16` (label index per triangle,
65535 where no label reached it) and `confidence.f32` (that label's walk probability; 1 on seeds). Result: { counts (triangles
per label), components (connected regions per label), labels, confidence }.
"""

from __future__ import annotations

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.ops.skeleton import edges_of, min_curvature, orient

OP = "labels"

LABELS = "labels.u16"
CONFIDENCE = "confidence.f32"
UNLABELLED = 65535
SEED_THRESHOLD = 0.8
CREASE_WEIGHT = 3.0
CREASE_SCALE = 20.0
REGULARIZE = 1e-6


def face_adjacency(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of triangles sharing an edge (k, 2) and that edge's vertices (k, 2); a non-manifold edge links its faces in turn."""
    m = len(faces)
    e = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(m), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    same = np.all(e[1:] == e[:-1], axis=1)
    pairs = np.stack([owner[:-1][same], owner[1:][same]], axis=1)
    shared = e[:-1][same]
    distinct = pairs[:, 0] != pairs[:, 1]
    return pairs[distinct], shared[distinct]


def dual_weights(vertices: np.ndarray, faces: np.ndarray, pairs: np.ndarray, shared: np.ndarray, crease_weight: float) -> np.ndarray:
    """Conductance per triangle pair: |edge| / |centroid distance|, lowered across concave creases."""
    centroid = vertices[faces].mean(axis=1)
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0))) or 1.0
    edge = np.linalg.norm(vertices[shared[:, 0]] - vertices[shared[:, 1]], axis=1)
    gap = np.linalg.norm(centroid[pairs[:, 0]] - centroid[pairs[:, 1]], axis=1)
    base = edge / np.maximum(gap, diagonal * 1e-9)
    if crease_weight <= 0:
        return base
    kmin = min_curvature(vertices, faces, edges_of(faces))
    crease = np.maximum(0.0, -np.minimum(kmin[shared[:, 0]], kmin[shared[:, 1]])) * diagonal / CREASE_SCALE
    return base * np.exp(-crease_weight * crease)


def random_walk(m: int, pairs: np.ndarray, weights: np.ndarray, votes: np.ndarray, seed_threshold: float) -> np.ndarray:
    """Per triangle and label the probability that a walk from it first reaches a seed of that label (m, labels)."""
    from scipy.sparse import coo_matrix, diags, identity
    from scipy.sparse.linalg import splu

    k = votes.shape[1]
    total = votes.sum(axis=1)
    share = np.divide(votes, total[:, None], out=np.zeros_like(votes), where=total[:, None] > 0)
    seed = (total > 0) & (share.max(axis=1) >= seed_threshold)
    w = coo_matrix((weights, (pairs[:, 0], pairs[:, 1])), shape=(m, m))
    w = (w + w.T).tocsr()
    degree = np.asarray(w.sum(axis=1)).ravel()
    lap = (diags(degree) - w).tocsr()
    prob = np.zeros((m, k))
    seeds = np.flatnonzero(seed)
    free = np.flatnonzero(~seed)
    prob[seeds, share[seeds].argmax(axis=1)] = 1.0
    if len(free):
        reg = REGULARIZE * (float(degree.mean()) if m else 1.0) or REGULARIZE
        rows = lap[free]
        system = (rows[:, free] + reg * identity(len(free), format="csr")).tocsc()
        rhs = -(rows[:, seeds] @ prob[seeds]) + reg * share[free]
        prob[free] = np.clip(splu(system).solve(np.asarray(rhs, np.float64)), 0.0, 1.0)
    return prob


def run(job: Job) -> dict:
    params = job.params or {}
    labels = params.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) and x for x in labels):
        raise ValueError("labels must be a list of label names.")
    if len(labels) >= UNLABELLED:
        raise ValueError(f"At most {UNLABELLED - 1} labels.")
    seed_threshold = float(params.get("seedThreshold", SEED_THRESHOLD))
    if not 0 < seed_threshold <= 1:
        raise ValueError("seedThreshold must be in (0, 1].")
    crease_weight = float(params.get("creaseWeight", CREASE_WEIGHT))
    if not np.isfinite(crease_weight) or crease_weight < 0:
        raise ValueError("creaseWeight must be 0 or more.")
    job.progress("reading", 0, 4)
    vertices, faces = load_mesh(job.input("body.glb"))
    m, k = len(faces), len(labels)
    votes = np.fromfile(job.input("votes.f32"), dtype="<f4")
    if votes.size != m * k:
        raise ValueError(f"votes.f32 holds {votes.size} values; {m} triangles × {k} labels need {m * k}.")
    votes = np.nan_to_num(votes.reshape(m, k).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).clip(0.0, None)
    faces = orient(vertices, faces)

    job.progress("weights", 1, 4)
    pairs, shared = face_adjacency(faces)
    weights = dual_weights(vertices, faces, pairs, shared, crease_weight)
    job.progress("walking", 2, 4)
    prob = random_walk(m, pairs, weights, votes, seed_threshold)
    label = prob.argmax(axis=1)
    confidence = prob.max(axis=1)
    labelled = confidence > 0
    label = np.where(labelled, label, UNLABELLED)

    job.progress("regions", 3, 4)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def _regions(lbl: np.ndarray) -> np.ndarray:
        ins = (lbl[pairs[:, 0]] == lbl[pairs[:, 1]]) & (lbl[pairs[:, 0]] != UNLABELLED)
        j = pairs[ins]
        g = coo_matrix((np.ones(len(j)), (j[:, 0], j[:, 1])), shape=(m, m))
        return connected_components(g, directed=False)[1]

    region = _regions(label)
    keep = np.zeros(m, dtype=bool)
    for i in range(k):
        mask = label == i
        if not np.any(mask):
            continue
        regs, inv = np.unique(region[mask], return_inverse=True)
        if len(regs) == 1:
            keep[mask] = True
        else:
            scores = np.bincount(inv, weights=prob[mask, i] + 1e-3)
            best_reg = regs[int(scores.argmax())]
            keep[mask & (region == best_reg)] = True

    orphan = ~keep
    if np.any(orphan) and np.any(keep):
        both_pairs = np.concatenate([pairs, pairs[:, ::-1]], axis=0)
        both_w = np.concatenate([weights, weights], axis=0)
        for _ in range(m):
            if not np.any(orphan):
                break
            u, v = both_pairs[:, 0], both_pairs[:, 1]
            bridge = orphan[u] & keep[v]
            if not np.any(bridge):
                break
            bu, bv, bw = u[bridge], v[bridge], both_w[bridge]
            cand_label = label[bv]
            score = bw * (prob[bu, cand_label] + 1e-3)
            order = np.lexsort((score, bu))
            bu_s, cand_s = bu[order], cand_label[order]
            last = np.concatenate([bu_s[1:] != bu_s[:-1], [True]])
            winners, win_labels = bu_s[last], cand_s[last]
            label[winners] = win_labels
            keep[winners] = True
            orphan[winners] = False
        label[~keep] = UNLABELLED
        labelled = keep & (label != UNLABELLED)
        confidence = np.where(labelled, np.maximum(prob[np.arange(m), np.minimum(label, k - 1)], 1e-4), 0.0)
        region = _regions(label)

    counts = np.bincount(label[labelled], minlength=k)[:k]
    components = [int(len(np.unique(region[label == i]))) for i in range(k)]

    label.astype("<u2").tofile(job.output(LABELS))
    confidence.astype("<f4").tofile(job.output(CONFIDENCE))
    job.progress("done", 4, 4)
    return {
        "counts": [int(c) for c in counts],
        "components": components,
        "labels": {"file": LABELS, "dtype": "u16", "shape": [int(m)]},
        "confidence": {"file": CONFIDENCE, "dtype": "f32", "shape": [int(m)]},
    }
