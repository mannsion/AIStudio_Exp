"""The tet cage of a body (3d-implementation.md §13.2, built first by S10's flesh-fit and reused by S12): fTetWild
(wildmeshing) on inside(skin) ∧ outside(bone capsules). The skin and every bone capsule, the capsules wound inward, go in as
one soup; fTetWild keeps the tets whose winding number against that input is above ½, so a capsule (or the overlap of two)
is a hollow. Writes `cage.npz` (layout in anatomy/tets.py).

Params: `bones` ({ id, parent, head, tail, radius }[], metres), `targetTets` (the tet count aimed at, default 40000),
`boneRadiusScale` (the capsule radius r_b as a fraction of the bone's radius, default 0.25, inside [0.18, 0.35]),
`deepBandM` (a cage vertex this close to a capsule is pinned to its bone, a tet whose centre is this close is `deep`;
default 0.008), `fatShare` (a tet outside the deep band is `fat` when its distance to the skin is under this share of its
skin-to-capsule span, else `muscle`; default 0.25). Every bone gets at least one pinned vertex (its nearest free one).
Result: { vertices, tets, minDihedralDeg, inverted, volume, embedded, outside (surface vertices in no tet, snapped in),
snapM (the farthest a snapped vertex moved), pinned, cage }.
"""

from __future__ import annotations

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.ops.raycast import make_scene
from anatomy.ops.repair import volume as surface_volume
from anatomy.tets import REGIONS, bones_of, embed, min_dihedral, save_cage, segment_distance, signed_volumes

OP = "cage"

OUTPUT = "cage.npz"
TARGET_TETS = 40000
DEEP_BAND_M = 0.008
RADIUS_SCALE = 0.25
RADIUS_BAND = (0.18, 0.35)
FAT_SHARE = 0.25
EPSILON = 1e-3  # fTetWild's envelope, relative to the bounding-box diagonal
CAPSULE_COUNT = (16, 12)


def capsule(head: np.ndarray, tail: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """A closed capsule around the segment head→tail (outward faces)."""
    import trimesh

    axis = tail - head
    length = float(np.linalg.norm(axis))
    mesh = trimesh.creation.capsule(height=max(length, 1e-6), radius=radius, count=list(CAPSULE_COUNT))
    turn = trimesh.geometry.align_vectors([0.0, 0.0, 1.0], axis / length if length > 1e-9 else [0.0, 0.0, 1.0])
    vertices = trimesh.transform_points(np.asarray(mesh.vertices, np.float64), turn) + (head + tail) / 2
    return vertices, np.asarray(mesh.faces, np.int64)


def edge_length_r(solid_volume: float, diagonal: float, target_tets: int) -> float:
    """fTetWild's relative edge length for about `target_tets` tets: a regular tet of edge l has volume l³ / (6√2)."""
    edge = (6 * np.sqrt(2) * solid_volume / target_tets) ** (1 / 3)
    return float(np.clip(edge / diagonal, 0.002, 0.25))


def _tetrahedralize_worker(vertices: np.ndarray, faces: np.ndarray, relative_edge: float, queue) -> None:
    try:
        import wildmeshing

        tetra = wildmeshing.Tetrahedralizer(stop_quality=10, max_its=80, epsilon=EPSILON, edge_length_r=relative_edge)
        tetra.set_log_level(6)
        tetra.set_mesh(np.ascontiguousarray(vertices, np.float64), np.ascontiguousarray(faces, np.int32))
        tetra.tetrahedralize()
        v, t, _ = tetra.get_tet_mesh(use_input_for_wn=True)
        v, t = np.asarray(v, np.float64), np.asarray(t, np.int64)
        if len(t) == 0:
            raise ValueError("fTetWild left no tets inside the skin; is the surface closed?")
        used, inverse = np.unique(t.reshape(-1), return_inverse=True)
        queue.put(("ok", v[used], inverse.reshape(-1, 4).astype(np.int64)))
    except Exception as exc:
        queue.put(("err", str(exc) or exc.__class__.__name__))


def tetrahedralize(vertices: np.ndarray, faces: np.ndarray, relative_edge: float) -> tuple[np.ndarray, np.ndarray]:
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_tetrahedralize_worker, args=(vertices, faces, relative_edge, queue), daemon=True)
    proc.start()
    result = queue.get()
    proc.join()
    if result[0] == "err":
        raise ValueError(result[1])
    return result[1], result[2]


def run(job: Job) -> dict:
    params = job.params or {}
    ids, heads, tails, radii = bones_of(params)
    target = int(params.get("targetTets", TARGET_TETS))
    band = float(params.get("deepBandM", DEEP_BAND_M))
    scale = float(params.get("boneRadiusScale", RADIUS_SCALE))
    fat_share = float(params.get("fatShare", FAT_SHARE))
    if target < 100:
        raise ValueError("targetTets must be at least 100.")
    if not RADIUS_BAND[0] <= scale <= RADIUS_BAND[1]:
        raise ValueError(f"boneRadiusScale must lie in [{RADIUS_BAND[0]}, {RADIUS_BAND[1]}], not {scale}.")
    if band <= 0:
        raise ValueError("deepBandM must be positive.")
    if not 0 < fat_share < 1:
        raise ValueError("fatShare must lie between 0 and 1.")
    r_b = radii * scale

    job.progress("reading", 0, 5)
    skin_v, skin_f = load_mesh(job.input("surface.glb"))
    soup_v, soup_f = [skin_v], [skin_f]
    offset = len(skin_v)
    for head, tail, radius in zip(heads, tails, r_b):
        v, f = capsule(head, tail, float(radius))
        soup_v.append(v)
        soup_f.append(f[:, ::-1] + offset)  # wound inward: a hollow
        offset += len(v)
    diagonal = float(np.linalg.norm(skin_v.max(axis=0) - skin_v.min(axis=0)))
    solid = surface_volume(skin_v, skin_f)
    if solid <= 0 or diagonal <= 0:
        raise ValueError("surface.glb encloses no volume.")

    job.progress("tetrahedralizing", 1, 5)
    vertices, tets = tetrahedralize(np.concatenate(soup_v), np.concatenate(soup_f), edge_length_r(solid, diagonal, target))
    volumes = signed_volumes(vertices, tets)
    if (volumes < 0).sum() > (volumes > 0).sum():
        tets = tets[:, [0, 2, 1, 3]]
        volumes = -volumes

    job.progress("labelling", 2, 5)
    centroids = vertices[tets].mean(axis=1)
    to_bone = segment_distance(centroids, heads, tails) - r_b[None]
    tet_bone = to_bone.argmin(axis=1).astype(np.int32)
    bone_gap = np.clip(to_bone.min(axis=1), 0.0, None)
    import open3d as o3d

    scene = make_scene(skin_v, skin_f)
    skin_gap = scene.compute_distance(o3d.core.Tensor(centroids.astype(np.float32))).numpy().astype(np.float64)
    region = np.full(len(tets), REGIONS.index("muscle"), np.uint8)
    region[skin_gap < fat_share * (skin_gap + bone_gap)] = REGIONS.index("fat")
    region[bone_gap <= band] = REGIONS.index("deep")

    vertex_gap = segment_distance(vertices, heads, tails) - r_b[None]
    pinned = np.where(vertex_gap.min(axis=1) <= band, vertex_gap.argmin(axis=1), -1).astype(np.int32)
    for bone in range(len(ids)):
        if not (pinned == bone).any():
            free = np.where(pinned < 0, vertex_gap[:, bone], np.inf)
            nearest = int(free.argmin())
            if np.isfinite(free[nearest]):
                pinned[nearest] = bone

    job.progress("embedding", 3, 5)
    embed_tet, embed_bary, snapped, moved = embed(skin_v, vertices, tets)

    job.progress("writing", 4, 5)
    save_cage(job.output(OUTPUT), {
        "vertices": vertices,
        "tets": tets,
        "tetBone": tet_bone,
        "tetRegion": region,
        "pinnedBone": pinned,
        "embedTet": embed_tet,
        "embedBary": embed_bary,
        "boneCapsules": np.concatenate([heads, tails, r_b[:, None]], axis=1),
        "boneIds": np.asarray(ids),
    })
    job.progress("done", 5, 5)
    return {
        "vertices": int(len(vertices)),
        "tets": int(len(tets)),
        "minDihedralDeg": float(min_dihedral(vertices, tets).min()),
        "inverted": int((volumes <= 0).sum()),
        "volume": float(volumes.sum()),
        "embedded": int(len(skin_v)),
        "outside": int(snapped.sum()),
        "snapM": float(moved[snapped].max()) if snapped.any() else 0.0,
        "pinned": int((pinned >= 0).sum()),
        "cage": OUTPUT,
    }
