"""A generated mesh to a watertight manifold (3d-implementation.md §S2): pymeshlab cleans it (duplicate and degenerate faces,
non-manifold edges and vertices, holes closed, faces wound coherently), the pieces are split by shared edges and measured, the
largest by volume is kept (params `keep: 'all'` keeps every piece) and manifold3d takes it as a closed 2-manifold, which is
what `watertight` means here. A hole pymeshlab will not close (a closing triangle would repeat a face) is closed by a fan from
its loop's centre, a new vertex, before that check. Writes `repaired.glb`.

Params: `mesh` (input name, default the first input), `keep` ('largest' | 'all'), `maxHoleEdges` (the largest hole closed, in
boundary edges; default 100000). Result: { watertight, components, volume, genus, vertices, faces, pieces (each piece's volume
before keeping, largest first), dropped (pieces left out) }.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.mesh import load_mesh, save_glb

OP = "repair"

OUTPUT = "repaired.glb"
MAX_HOLE_EDGES = 100000
MICRO_TUNNEL_MAX_SHARE = 0.03


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Signed volume by the divergence theorem (positive when outward normals point out)."""
    if len(faces) == 0:
        return 0.0
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def outward_wound(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Winds each connected piece so its signed volume is positive."""
    if len(faces) == 0:
        return faces
    out = faces.copy()
    for group in pieces(out):
        if signed_volume(vertices, out[group]) < 0:
            out[group] = out[group][:, [0, 2, 1]]
    return out


def plug_micro_tunnels(vertices: np.ndarray, faces: np.ndarray, manifold: Any) -> tuple[np.ndarray, np.ndarray, Any]:
    """Plugs marching-cubes micro-tunnels (handles whose neck radius is <= MICRO_TUNNEL_MAX_SHARE of the bounding box) using
    Eppstein's Tree-Cotree homology decomposition (|E \\ (T u T*)| = 2g), preserving all other surface vertices untouched."""
    from collections import deque
    import manifold3d
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    v, f, m = vertices, faces, manifold
    ext = float((v.max(axis=0) - v.min(axis=0)).max()) if len(v) else 0.0
    if ext <= 0.0:
        return v, f, m

    for _ in range(4):
        g = int(m.genus())
        if g <= 0:
            break
        nf, nv = len(f), len(v)
        he = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        f_idx = np.tile(np.arange(nf), 3)
        s_he = np.sort(he, axis=1)
        order = np.lexsort((s_he[:, 1], s_he[:, 0]))
        s_he_s, f_idx_s = s_he[order], f_idx[order]
        u_edges = s_he_s[0::2]
        f1, f2 = f_idx_s[0::2], f_idx_s[1::2]
        ne = len(u_edges)
        elens = np.linalg.norm(v[u_edges[:, 0]] - v[u_edges[:, 1]], axis=1)

        p_mat = coo_matrix((elens + 1e-12, (u_edges[:, 0], u_edges[:, 1])), shape=(nv, nv))
        p_mst = minimum_spanning_tree(p_mat).tocoo()
        p_set = set(zip(np.minimum(p_mst.row, p_mst.col).tolist(), np.maximum(p_mst.row, p_mst.col).tolist()))
        in_t = np.array([(int(a), int(b)) in p_set for a, b in u_edges], dtype=bool)

        rem = np.flatnonzero(~in_t)
        max_w = float(elens.max()) + 1.0
        d_mat = coo_matrix((max_w - elens[rem], (f1[rem], f2[rem])), shape=(nf, nf))
        d_mst = minimum_spanning_tree(d_mat).tocoo()
        d_set = set(zip(np.minimum(d_mst.row, d_mst.col).tolist(), np.maximum(d_mst.row, d_mst.col).tolist()))
        in_tstar = np.zeros(ne, dtype=bool)
        for idx in rem:
            pair = (int(min(f1[idx], f2[idx])), int(max(f1[idx], f2[idx])))
            if pair in d_set:
                in_tstar[idx] = True
                d_set.remove(pair)

        gen_idx = np.flatnonzero(~in_t & ~in_tstar)
        if not len(gen_idx):
            break

        t_edges = u_edges[in_t]
        t_adj: list[list[int]] = [[] for _ in range(nv)]
        for a, b in zip(t_edges[:, 0].tolist(), t_edges[:, 1].tolist()):
            t_adj[a].append(b)
            t_adj[b].append(a)
        parent = np.full(nv, -1, dtype=np.int32)
        depth = np.zeros(nv, dtype=np.int32)
        for start in range(nv):
            if parent[start] != -1:
                continue
            parent[start] = start
            q = deque([start])
            while q:
                u = q.popleft()
                d = depth[u] + 1
                for w in t_adj[u]:
                    if parent[w] == -1:
                        parent[w] = u
                        depth[w] = d
                        q.append(w)

        d_adj: list[list[tuple[int, int]]] = [[] for _ in range(nf)]
        for idx in range(ne):
            a, b = int(f1[idx]), int(f2[idx])
            d_adj[a].append((b, idx))
            d_adj[b].append((a, idx))

        spheres = []
        sub_spheres = []
        max_rad = MICRO_TUNNEL_MAX_SHARE * ext
        for e_idx in gen_idx:
            a, b = int(u_edges[e_idx, 0]), int(u_edges[e_idx, 1])
            pa, pb = [], []
            while depth[a] > depth[b]:
                pa.append(a)
                a = int(parent[a])
            while depth[b] > depth[a]:
                pb.append(b)
                b = int(parent[b])
            while a != b:
                pa.append(a)
                pb.append(b)
                a = int(parent[a])
                b = int(parent[b])
            best_c, best_r = None, 1e9
            if a == b:
                pts = v[pa + [a] + pb[::-1]]
                c = pts.mean(axis=0)
                rad = float(np.linalg.norm(pts - c, axis=1).max())
                if rad < best_r:
                    best_c, best_r = c, rad

            fa, fb = int(f1[e_idx]), int(f2[e_idx])
            q_f = deque([fa])
            pf = {fa: -1}
            while q_f and fb not in pf and len(pf) < 600:
                curr = q_f.popleft()
                for nxt, ei in d_adj[curr]:
                    if ei != e_idx and nxt not in pf:
                        pf[nxt] = curr
                        q_f.append(nxt)
            if fb in pf:
                fpath = []
                curr = fb
                while curr != -1:
                    fpath.append(curr)
                    curr = pf[curr]
                pts = v[np.unique(f[fpath])]
                c = pts.mean(axis=0)
                rad = float(np.linalg.norm(pts - c, axis=1).max())
                if best_c is None and rad < best_r:
                    best_c, best_r = c, rad
                if rad <= max_rad:
                    r_sub = max(rad * 1.45, float(elens[e_idx]) * 1.5, 1e-3 * ext)
                    sub_spheres.append(manifold3d.Manifold.sphere(r_sub, 12).translate(c.tolist()))

            if best_c is not None and best_r <= max_rad:
                r = max(best_r * 1.45, float(elens[e_idx]) * 1.5, 1e-3 * ext)
                spheres.append(manifold3d.Manifold.sphere(r, 12).translate(best_c.tolist()))

        if not spheres and not sub_spheres:
            break
        m2 = manifold3d.Manifold.batch_boolean([m] + spheres, manifold3d.OpType.Add) if spheres else m
        if int(m2.genus()) >= g and sub_spheres:
            m2 = manifold3d.Manifold.batch_boolean([m] + sub_spheres, manifold3d.OpType.Subtract)
        if int(m2.genus()) >= g:
            break
        out = m2.to_mesh()
        v2 = np.asarray(out.vert_properties, np.float64)[:, :3]
        f2_arr = np.asarray(out.tri_verts, np.int64)
        mgroups = sorted(pieces(f2_arr), key=lambda grp: volume(v2, f2_arr[grp]), reverse=True)
        if not mgroups:
            break
        v2, f2_arr = compact(v2, outward_wound(v2, f2_arr[mgroups[0]]))
        m_next = as_manifold(v2, f2_arr)
        if m_next is None or int(m_next.genus()) >= g:
            break
        v, f, m = v2, f2_arr, m_next

    return v, f, m


def clean(vertices: np.ndarray, faces: np.ndarray, max_hole_edges: int = MAX_HOLE_EDGES) -> tuple[np.ndarray, np.ndarray]:
    """pymeshlab's clean-up: merge coincident vertices, drop duplicate and zero-area faces, repair non-manifold edges and
    vertices, close holes up to `max_hole_edges` boundary edges and wind every face coherently."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.ascontiguousarray(vertices, np.float64), face_matrix=np.ascontiguousarray(faces, np.int32)))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    try:
        ms.meshing_close_holes(maxholesize=int(max_hole_edges))
    except pymeshlab.PyMeshLabException:
        pass  # a hole it cannot close leaves the piece open; manifold3d then says it is not watertight
    reorient = getattr(ms, "meshing_re_orient_faces_coherently", None) or getattr(ms, "meshing_re_orient_faces_coherentely", None)
    if reorient is not None:
        try:
            reorient()
        except pymeshlab.PyMeshLabException:
            pass
    ms.meshing_remove_unreferenced_vertices()
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)


def pieces(faces: np.ndarray) -> list[np.ndarray]:
    """The face indices of each piece (faces joined through shared edges), largest face count first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(faces)
    if m == 0:
        return []
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(m), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = np.all(edges[1:] == edges[:-1], axis=1)
    a, b = owner[:-1][same], owner[1:][same]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(m, m))
    count, labels = connected_components(graph, directed=False)
    groups = [np.flatnonzero(labels == k) for k in range(count)]
    return sorted(groups, key=len, reverse=True)


def volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """|signed volume| by the divergence theorem (a piece that is not closed gives an approximation)."""
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6)


def compact(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Only the vertices the faces use, re-indexed."""
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return vertices[used], inverse.reshape(-1, 3).astype(np.int64)


def as_manifold(vertices: np.ndarray, faces: np.ndarray) -> Any | None:
    """manifold3d's Manifold of the mesh, or None when it is not a closed 2-manifold."""
    import manifold3d

    mesh = manifold3d.Mesh(vert_properties=np.ascontiguousarray(vertices, np.float32), tri_verts=np.ascontiguousarray(faces, np.uint32))
    if hasattr(mesh, "merge"):
        mesh.merge()
    manifold = manifold3d.Manifold(mesh)
    status = manifold.status()
    if "NoError" not in str(getattr(status, "name", status)) or manifold.is_empty():
        return None
    return manifold


SEE_DIRECTIONS = 640  # the directions `outer_faces` looks from (a Fibonacci sphere)
SEE_RAYS = 192  # orthographic rays across each direction's view, per side
SOLID_SMOOTH = 8  # Taubin passes `solidify` runs over the new surface
SOLID_SLAB = 24  # grid planes whose winding numbers `solidify` takes at a time (bounds the memory)
SOLID_BAND = 4  # voxels each side of the surface where `solidify` measures the exact distance to it
SOLID_BLUR = 1.0  # voxels: the Gaussian `solidify` softens the signed distance with (a generator's speckle and spikes go)


def _directions(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=1)


def outer_faces(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """The faces seen from outside: the first faces orthographic rays from SEE_DIRECTIONS directions hit, each wound toward the side
    it was seen from more often. A generated soup's inner layers, hidden pieces and mixed winding are gone; what no ray reached
    leaves a hole, which the winding number spans."""
    import open3d as o3d

    v = np.asarray(vertices, np.float64)
    f = np.asarray(faces, np.int64)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
    lo, hi = v.min(axis=0), v.max(axis=0)
    centre, reach = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2 * 1.05
    normal = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    span = np.linspace(-reach, reach, SEE_RAYS)
    across, up = (x.reshape(-1, 1) for x in np.meshgrid(span, span))
    seen = np.zeros(len(f), np.int64)
    facing = np.zeros(len(f), np.float64)
    for d in _directions(SEE_DIRECTIONS):
        a = np.cross(d, [0.0, 1.0, 0.0] if abs(d[1]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        origins = centre - d * 2.0 * reach + across * a + up * b
        rays = np.concatenate([origins, np.repeat(d[None], len(origins), axis=0)], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["primitive_ids"].numpy().astype(np.int64)
        hit = hit[hit != o3d.t.geometry.RaycastingScene.INVALID_ID]
        np.add.at(seen, hit, 1)
        np.add.at(facing, hit, -(normal[hit] @ d))
    out = f[seen > 0].copy()
    flip = facing[seen > 0] < 0
    out[flip] = out[flip][:, [0, 2, 1]]
    return out


def solidify(vertices: np.ndarray, faces: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """A generated mesh that is not one closed surface (a soup: inner layers, holes, floaters, any winding) made one: its outer faces
    (`outer_faces`); their generalized winding number on a `voxel` grid (igl) says which grid points are inside; within SOLID_BAND
    voxels of the surface the exact distance to those faces (Open3D), signed by it, makes a signed distance field, softened by a
    Gaussian of SOLID_BLUR voxels (the generator's speckle and the spikes in its folds go), whose zero level marching cubes places
    between the grid points; then the largest piece, wound outward and Taubin-smoothed. The winding number
    alone jumps from 0 to 1 within a voxel, so its level set came out in voxel steps, and the views drawn over the guides of such a
    shell copied the steps into the skin (2026-11-03). Nothing spans a gap wider than a voxel: no membrane can form."""
    import igl
    import open3d as o3d
    from scipy import ndimage
    from skimage import measure

    from anatomy.ops.raycast import make_scene
    from anatomy.ops.remesh import taubin

    v = np.ascontiguousarray(vertices, np.float64)
    kept = np.ascontiguousarray(outer_faces(v, faces), np.int64)
    if not len(kept):
        raise ValueError("No face of the mesh can be seen from outside.")
    lo = v.min(axis=0) - 3.0 * voxel
    hi = v.max(axis=0) + 3.0 * voxel
    axes = [np.arange(lo[i], hi[i] + voxel, voxel) for i in range(3)]
    w = np.empty((len(axes[0]), len(axes[1]), len(axes[2])), np.float32)
    for start in range(0, len(axes[0]), SOLID_SLAB):
        xs = axes[0][start:start + SOLID_SLAB]
        slab = np.stack(np.meshgrid(xs, axes[1], axes[2], indexing="ij"), axis=-1).reshape(-1, 3)
        w[start:start + len(xs)] = np.asarray(igl.fast_winding_number(v, kept, slab), np.float32).reshape(len(xs), len(axes[1]), len(axes[2]))
    inside = w > 0.5
    del w
    band = ndimage.binary_dilation(inside, iterations=SOLID_BAND) & ~ndimage.binary_erosion(inside, iterations=SOLID_BAND)
    at = np.nonzero(band)
    points = np.stack([axes[0][at[0]], axes[1][at[1]], axes[2][at[2]]], axis=-1).astype(np.float32)
    distance = make_scene(v, kept).compute_distance(o3d.core.Tensor(points)).numpy()
    edge = np.float32(SOLID_BAND * voxel)
    sdf = np.where(inside, -edge, edge).astype(np.float32)
    sdf[at] = np.where(inside[at], -distance, distance)
    del band, points, distance
    if SOLID_BLUR > 0:
        sdf = ndimage.gaussian_filter(sdf, SOLID_BLUR)
    sv, sf, _, _ = measure.marching_cubes(sdf, 0.0, spacing=(voxel, voxel, voxel))
    sv = sv.astype(np.float64) + lo
    sf = np.asarray(sf, np.int64)
    groups = pieces(sf)
    if not groups:
        raise ValueError("The mesh encloses nothing.")
    sv, sf = compact(sv, sf[max(groups, key=len)])
    sf = outward_wound(sv, sf)
    return taubin(sv, sf, iterations=SOLID_SMOOTH), sf


def boundary_loops(faces: np.ndarray) -> list[list[tuple[int, int]]]:
    """Each hole's boundary as directed half-edges in order (a half-edge whose twin no face has); a vertex where loops touch ends
    a walk early, and what is left starts another."""
    half = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]).astype(np.int64)
    n = int(half.max()) + 1 if len(half) else 0
    codes = half[:, 0] * n + half[:, 1]
    twins = half[:, 1] * n + half[:, 0]
    open_ = half[~np.isin(twins, codes)]
    following: dict[int, list[int]] = {}
    for a, b in open_.tolist():
        following.setdefault(a, []).append(b)
    loops: list[list[tuple[int, int]]] = []
    while following:
        start = next(iter(following))
        loop: list[tuple[int, int]] = []
        a = start
        while a in following:
            b = following[a].pop()
            if not following[a]:
                del following[a]
            loop.append((a, b))
            a = b
            if a == start:
                break
        loops.append(loop)
    return loops


def close_loops(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Closes every closed boundary loop with a fan from a new vertex at its centre (the faces wound against the loop, so each
    new face's edge is its open half-edge's twin); answers the loops closed."""
    added_v: list[np.ndarray] = []
    added_f: list[list[int]] = []
    closed = 0
    for loop in boundary_loops(faces):
        if len(loop) < 3 or loop[-1][1] != loop[0][0]:
            continue
        centre = len(vertices) + len(added_v)
        added_v.append(vertices[[a for a, _ in loop]].mean(axis=0))
        added_f.extend([b, a, centre] for a, b in loop)
        closed += 1
    if not closed:
        return vertices, faces, 0
    return np.vstack([vertices, np.asarray(added_v)]), np.vstack([faces, np.asarray(added_f, np.int64)]), closed


PROXY = "proxy.glb"


def decimate(vertices: np.ndarray, faces: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
    """Quadric edge-collapse decimation (pymeshlab) to about `target` faces, the boundary and topology kept."""
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(vertices, np.float64), face_matrix=np.asarray(faces, np.int32)))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target), preservetopology=True, preserveboundary=True, qualitythr=0.3)
    if target >= 80_000 and len(faces) > target:
        try:
            ms.apply_coord_taubin_smoothing(stepsmoothnum=3)
        except pymeshlab.PyMeshLabException:
            pass
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix(), np.float64), np.asarray(m.face_matrix(), np.int64)


def run(job: Job) -> dict:
    params = job.params or {}
    name = params.get("mesh") or (job.inputs[0] if job.inputs else None)
    if not name:
        raise ValueError("The repair needs a mesh input.")
    keep = params.get("keep", "largest")
    if keep not in ("largest", "all"):
        raise ValueError(f"keep must be 'largest' or 'all', not {keep!r}.")
    job.progress("reading", 0, 4)
    vertices, faces = load_mesh(job.input(name))
    job.progress("cleaning", 1, 4)
    vertices, faces = clean(vertices, faces, int(params.get("maxHoleEdges", MAX_HOLE_EDGES)))
    job.progress("splitting", 2, 4)
    groups = sorted(pieces(faces), key=lambda g: volume(vertices, faces[g]), reverse=True)
    if not groups:
        raise ValueError(f"{name} has no faces left after cleaning.")
    volumes = [volume(vertices, faces[g]) for g in groups]
    kept = groups if keep == "all" else groups[:1]
    v, f = compact(vertices, faces[np.concatenate(kept)])
    job.progress("closing", 3, 4)
    manifold = as_manifold(v, f)
    fanned = 0
    if manifold is None:
        v, f, fanned = close_loops(v, f)
        manifold = as_manifold(v, f) if fanned else None
    genus = None
    if manifold is not None:
        out = manifold.to_mesh()
        v = np.asarray(out.vert_properties, np.float64)[:, :3]
        f = outward_wound(v, np.asarray(out.tri_verts, np.int64))
        if keep == "largest":
            mgroups = sorted(pieces(f), key=lambda g: volume(v, f[g]), reverse=True)
            if mgroups:
                v, f = compact(v, f[mgroups[0]])
        manifold = as_manifold(v, f)
        if keep == "largest" and manifold is not None and int(manifold.genus()) > 0:
            v, f, manifold = plug_micro_tunnels(v, f, manifold)
        max_faces = int(params.get("maxFaces", 0))
        if max_faces and len(f) > max_faces:
            dv, df = decimate(v, f, max_faces)
            dm = as_manifold(dv, df)
            if dm is not None:
                v, f, manifold = dv, df, dm
        genus = int(manifold.genus()) if manifold is not None else None
    save_glb(job.output(OUTPUT), v, f)
    # a decimated copy for the measurements that only need the shape (silhouette fits, the Reeb graph, symmetry)
    proxy_faces = int(params.get("proxyFaces", 0))
    proxy = None
    if proxy_faces and len(f) > proxy_faces:
        pv, pf = decimate(v, f, proxy_faces)
        save_glb(job.output(PROXY), pv, pf)
        proxy = {"mesh": PROXY, "faces": int(len(pf)), "vertices": int(len(pv))}
    job.progress("done", 4, 4)
    return {
        "proxy": proxy,
        "watertight": manifold is not None,
        "components": len(kept),
        "volume": volume(v, f),
        "genus": genus,
        "vertices": int(len(v)),
        "faces": int(len(f)),
        "pieces": volumes,
        "dropped": len(groups) - len(kept),
        "fanned": fanned,
        "mesh": OUTPUT,
    }
