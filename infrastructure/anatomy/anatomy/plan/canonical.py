"""The species canonical mesh: one quad topology, UV layout and skin binding shared by every body of a plan (docs/design.md
§6 steps 8–10, spec/geometry.md §4–§5, §7).

`build(body)` makes it once from a body built at the plan's mean dials (in the A pose):
1. extract the skin field's zero level set (anatomy/plan/grid.py) at `voxel` mm, but never finer than EXTRACT_VOXEL: the
   remesh target is 40–120k quads (edges of 4–7 mm) and the isotropic rung decimates to ISOTROPIC_SOURCE faces anyway, so a
   finer extraction only costs time (the cost grows with the cube of the resolution); the rings are measured at that voxel;
2. guide rings: for each joint the `rig` record lists under `rings` (anatomy/plan/rig.py), the plane through the joint centre
   perpendicular to its group's handle (joint → tail), cut with the surface; the smallest section loop around the centre is kept;
3. quad remesh with the remesh op's helpers (anatomy/ops/remesh.py): QuadWild with the rings as its sharp edges, then Instant
   Meshes, then the isotropic remesh (density field honoured, the rings imprinted, triangles paired into quads, every polygon
   split into quads); QuadWild and Instant Meshes results must stay manifold, keep the genus and lie within 0.2 % of the
   height of the skin, else the next rung runs. The density field is the rig record's `density` boosts (hands, feet, face,
   genitalia) unless one is passed;
4. project every vertex onto the skin (field.project), imprint the rings as edge loops again and re-project; measure each ring
   as an edge loop within one voxel (remesh `measure_rings`);
5. skin weights (rig.weights: BBW, heat fallback) and the binding: per vertex its top-4 groups, its position in each group's
   bind frame and its signed distance from the skin at bind (the normal offset);
6. UVs (anatomy/plan/uv.py): seams, islands, UDIM tiles by region.

`conform(canonical, body)` puts that topology on any body of the plan, in torch end to end (differentiable in the body's
parameters; the mold runs it on CUDA): linear blend skinning of the bound local positions with the new body's group frames,
each local position scaled along its group's axis by the ratio of the new to the canonical handle length (a leaf group: its
bone's `max_length` or `length` dim) and across it by the ratio of the rig record's `breadth` value for the group; projection
onto the new skin (a coarse pass of 4 Newton steps in a band of 120 mm so a body far from the canonical one still finds its
skin, then 8 steps in a band of 30 mm) and the bind offset along the normal; three rounds of tangential relaxation toward the
skinned mesh's own Laplacian coordinates, each re-projected; then up to FLIP_ROUNDS repairs: every vertex of a flipped face
(normal against the field gradient) and its ring of neighbours is pulled to the mean of its neighbours and re-projected. A
`report` dict receives the residual (distance from the skin before the offset: max and 99th percentile), the flipped faces
before and after the repair and the edge-length ratios against the canonical mesh.

Saved as `canonical.npz` (arrays) + `canonical.json` (metadata, deform skeleton, ring and remesh reports) in a folder; `load`
reads it back; `cache_key(plan, sex, nsfw)` names a canonical mesh by the plan's content hash and VERSION (bumped whenever the algorithm's
output changes, so a cached mesh from an older algorithm is never reused).

`build(..., live=feed)` draws the build as it goes (anatomy/live.py): the skin extraction's chunks ("canonical:chunk:<k>"),
then the mesh after remesh, project and relax ("canonical:<step>", each replacing every earlier "canonical" part).
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from . import field as F
from . import rig as rigmod, uv as uvmod
from .schema import Plan

SCHEMA = "aistudio.canonical/1"
VERSION = 2  # 2: extraction no finer than EXTRACT_VOXEL, conform repairs flips
NONE = 4294967295
PROJECT_ITERATIONS = 8
PROJECT_BAND = 30.0
COARSE_BAND = 120.0  # conform: the first projection pass, for a body far from the canonical one
COARSE_ITERATIONS = 4
FLIP_ROUNDS = 8  # conform: repair passes over flipped faces
FLIP_PULL = 0.7  # share of the way a flipped face's vertices go to the mean of their neighbours
EXTRACT_VOXEL = 1.75  # mm: the finest skin extraction the canonical build makes
RELAX_ROUNDS = 6
RELAX_STEP = 0.5
RELAX_PROJECT = 6
ISOTROPIC_SOURCE = 50000  # the isotropic remesher's input face limit; a larger extraction is decimated to it first
SURFACE_TOLERANCE = 0.002  # a QuadWild / Instant Meshes vertex may lie this share of the height off the skin
LIVE_CHUNK_FACES = 6000  # build's live feed: faces per extraction chunk
LIVE_MESH_FACES = 150000  # build's live feed: faces of the mesh after remesh, project and relax


@dataclass
class Canonical:
    vertices: np.ndarray  # (n, 3) f64 mm, the canonical body's skin in its pose
    faces: np.ndarray  # (m, 3) i64 triangles, outward
    quads: np.ndarray  # (m,) u32 the other triangle of each triangle's quad, NONE alone
    joints: np.ndarray  # (n, 4) i64 deform group per influence
    weights: np.ndarray  # (n, 4) f64 rows summing to 1
    local: np.ndarray  # (n, 4, 3) f64 the vertex in each influence's bind frame (mm)
    offset: np.ndarray  # (n,) f64 signed distance from the skin at bind (mm)
    uv: np.ndarray  # (m, 3, 2) f32 UDIM uv per corner
    tiles: np.ndarray  # (m,) i16 UDIM tile per face
    deform: rigmod.Deform
    bind: np.ndarray  # (j, 4, 4) f64 world frames (mm) of the deform groups at bind
    axes: np.ndarray  # (j, 3) unit handle axis in each group's local frame
    lengths: np.ndarray  # (j,) canonical handle lengths (mm)
    leaf: list[list[Any] | None]  # per group [dim name, canonical value] for leaves with a length dim, else None
    breadth: list[list[Any] | None]  # per group [resolved name, canonical value] from the rig record's `breadth`, else None
    rings: list[dict[str, Any]] = field(default_factory=list)  # {joint, line (k, 3) mm, present, offset}
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def quad_ratio(self) -> float:
        quads = int((self.quads != NONE).sum()) // 2
        tris = int((self.quads == NONE).sum())
        return quads / max(quads + tris, 1)


# ---------------------------------------------------------------------------------------------------------------- identity


def content_hash(plan: Plan, exclude: Sequence[str] = ()) -> str:
    """sha256 over every JSON file of the plan folder (relative path and bytes, sorted), leaving out the kind folders named in
    `exclude` (a step's cache key holds only what that step reads)."""
    h = hashlib.sha256()
    folder = Path(plan.folder)
    for path in sorted(folder.rglob("*.json")):
        if path.relative_to(folder).parts[0] in exclude:
            continue
        h.update(str(path.relative_to(folder)).encode())
        h.update(b"\0")
        h.update(path.read_bytes())
    return h.hexdigest()


def cache_key(plan: Plan, sex: str, nsfw: bool) -> str:
    """The name of a plan's canonical mesh for a sex and the nsfw switch: changes with any plan file."""
    text = f"{SCHEMA}|{VERSION}|{plan.name}|{content_hash(plan)}|{sex}|{int(bool(nsfw))}"
    return hashlib.sha256(text.encode()).hexdigest()[:24]


def _plain(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return float(v.detach()) if v.numel() == 1 else v.detach().cpu().tolist()
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    return v


# ---------------------------------------------------------------------------------------------------------------- geometry


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.float64).cpu().numpy()


def project_np(skin: F.Node, V: np.ndarray, iterations: int = PROJECT_ITERATIONS) -> np.ndarray:
    with torch.no_grad():
        dev = F.default_device()
        if dev.type == "cuda" and iterations > 1:
            t32 = torch.from_numpy(np.ascontiguousarray(V, np.float32)).to(device=dev)
            p32 = F.project(skin, t32, iterations=iterations - 1, band=PROJECT_BAND)
            p = F.project(skin, p32.to(torch.float64), iterations=1, band=PROJECT_BAND)
        else:
            t = torch.from_numpy(np.ascontiguousarray(V, np.float64)).to(device=dev)
            p = F.project(skin, t, iterations=iterations, band=PROJECT_BAND)
    return _np(p)


def sdf_np(skin: F.Node, V: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        t = torch.from_numpy(np.ascontiguousarray(V, np.float64)).to(device=F.default_device())
        return _np(F.evaluate(skin, t, PROJECT_BAND))


def section(V: np.ndarray, faces: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> list[np.ndarray]:
    """The closed loops (k, 3) where the plane through `origin` with `normal` cuts a closed triangle mesh."""
    d = (V - origin[None]) @ normal
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    pos = d > 0
    side = pos[faces]  # only the faces with vertices on both sides cut the plane: the rest never build their edge arrays
    faces = faces[side.any(1) & ~side.all(1)]
    if not len(faces):
        return []
    e = np.sort(np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1), axis=2)  # (m, 3, 2)
    crosses = pos[e[..., 0]] != pos[e[..., 1]]
    hit = np.flatnonzero(crosses.sum(axis=1) == 2)
    if not len(hit):
        return []
    n = len(V)
    key = e[..., 0] * n + e[..., 1]
    links = key[hit][crosses[hit]].reshape(-1, 2)
    uniq, inv = np.unique(links, return_inverse=True)
    inv = inv.reshape(-1, 2)
    a, b = uniq // n, uniq % n
    t = d[a] / (d[a] - d[b])
    P = V[a] + t[:, None] * (V[b] - V[a])
    nbr: list[list[int]] = [[] for _ in range(len(uniq))]
    for i, j in inv:
        nbr[i].append(int(j))
        nbr[j].append(int(i))
    seen = np.zeros(len(uniq), bool)
    loops = []
    for s in range(len(uniq)):
        if seen[s] or len(nbr[s]) != 2:
            continue
        loop, prev, cur = [s], s, nbr[s][0]
        seen[s] = True
        while cur != s:
            if seen[cur] or len(nbr[cur]) != 2:
                loop = None
                break
            seen[cur] = True
            loop.append(cur)
            prev, cur = cur, (nbr[cur][0] if nbr[cur][0] != prev else nbr[cur][1])
        if loop and len(loop) >= 3:
            loops.append(P[loop])
    return loops


def ring_around(V: np.ndarray, faces: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    """The smallest section loop that winds around `origin` in its plane, or None."""
    normal = normal / max(float(np.linalg.norm(normal)), 1e-12)
    helper = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(normal, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    best, best_area = None, math.inf
    for loop in section(V, faces, origin, normal):
        q = np.stack([(loop - origin) @ e1, (loop - origin) @ e2], 1)
        x, y = q[:, 0], q[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        area = abs(float((x * yn - xn * y).sum())) / 2
        straddle = (y > 0) != (yn > 0)
        xc = x + (0 - y) * (xn - x) / np.where(np.abs(yn - y) > 1e-30, yn - y, 1e-30)
        inside = int((straddle & (xc > 0)).sum()) % 2 == 1
        if inside and area < best_area:
            best, best_area = loop, area
    return best


def guide_rings(V: np.ndarray, faces: np.ndarray, plan: Plan, deform: rigmod.Deform, heads: np.ndarray,
                tails: np.ndarray) -> tuple[list[tuple[str, np.ndarray]], list[str]]:
    """(joint instance id, ring polyline) for every ring joint of the rig record found on the mesh, and the ones not found."""
    wanted = list(rigmod.record(plan).get("rings", []))
    out, missing = [], []
    for base in wanted:
        hits = [j for j, b in enumerate(deform.bases) if b == base]
        if not hits:
            missing.append(base)
        for j in hits:
            ring = ring_around(V, faces, heads[j], tails[j] - heads[j])
            if ring is None:
                missing.append(deform.ids[j])
            else:
                out.append((deform.ids[j], ring))
    return out, missing


def density_boosts(plan: Plan, skel: Any, V: np.ndarray) -> list[dict[str, Any]]:
    """The rig record's density entries as remesh density ({point, radius, scale}); a point naming a sided part (a base id)
    gives one boost per side; entries naming parts this plan lacks are skipped."""
    out = []
    for d in rigmod.record(plan).get("density", []):
        found = [uvmod.position(plan, skel, d["point"], None, V)]
        if found[0] is None:
            found = [uvmod.position(plan, skel, d["point"], s, V) for s in ("L", "R")]
        for p in found:
            if p is not None:
                out.append({"point": p.tolist(), "radius": float(d["radius"]), "scale": float(d["scale"])})
    return out


def remesh_skin(skin: F.Node, V: np.ndarray, faces: np.ndarray, lines: list[np.ndarray], target: int,
                density: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, str, list[dict[str, str]]]:
    """The quad remesh ladder over the extraction: vertices (on the skin) and polygons (k, 4; -1 for a triangle's fourth)."""
    from anatomy.job import Cancelled, Job
    from anatomy.ops import remesh as R

    height = float(np.ptp(V[:, 1])) or float(np.ptp(V, axis=0).max()) or 1.0
    eps = height * 1e-7
    genus0 = R.genus(faces)
    tried: list[dict[str, str]] = []
    for method in R.METHODS:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                job = Job("canonical", "canonical", {}, [], folder)
                if method == "quadwild":
                    v, polys = R.clean_polys(*R.quadwild(job, folder, V, faces, lines, target), eps)
                elif method == "instant":
                    v, polys = R.clean_polys(*R.instant(job, folder, V, faces, target), eps)
                else:
                    sv, sf = (V, faces) if len(faces) <= ISOTROPIC_SOURCE else R.decimate(V, faces, ISOTROPIC_SOURCE)
                    v, f = R.isotropic(sv, sf, int(target / 2.1), density)
                    v = project_np(skin, v)
                    v, loops = R.imprint(v, R.pad(f), lines, R.median_edge(v, R.pad(f)))
                    keep = np.asarray([sorted(e) for loop in loops if loop for e in zip(loop, loop[1:] + loop[:1])],
                                      np.int64).reshape(-1, 2)
                    v, polys = R.split(v, R.pair(v, f, keep))
                v, polys = R.largest_poly_piece(v, polys)
            if method != "isotropic":
                tri, _ = R.triangulate(v, polys)
                _, counts = R.edge_counts(tri)
                off = float(np.abs(sdf_np(skin, v)).max()) / height
                if (counts > 2).sum() or R.genus(tri) != genus0 or off > SURFACE_TOLERANCE:
                    raise RuntimeError(f"{method}: nonManifold={int((counts > 2).sum())}, genus={R.genus(tri)} (expected "
                                       f"{genus0}), surface offset={off:.4f} of the height")
            return v, polys, method, tried
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a remesher that fails or is missing is a skipped rung, reported
            if method == R.METHODS[-1]:
                raise
            tried.append({"method": method, "error": str(exc) or exc.__class__.__name__})
    raise RuntimeError("No remesher made a mesh.")


# ---------------------------------------------------------------------------------------------------------------- build


def _length_sources(body: Any, deform: rigmod.Deform) -> tuple[list[list[Any] | None], list[list[Any] | None]]:
    plan, res = body.plan, body.res
    kids = deform.children()
    leaf: list[list[Any] | None] = []
    for j, bone in enumerate(deform.bones):
        entry = None
        if not kids[j]:
            base = plan.get("bones", bone)["base"]
            for dim in ("max_length", "length"):
                name = f"{base}.{dim}"
                if res.get(name) is not None:
                    entry = [name, float(res[name])]
                    break
        leaf.append(entry)
    table = rigmod.record(plan).get("breadth", {})
    breadth = [[table[b], float(res[table[b]])] if b in table and res.get(table[b]) is not None else None for b in deform.bases]
    return leaf, breadth


RELAX_TANGENT_ROUNDS = 6
RELAX_TANGENT_STEP = 0.5


def relax_on_skin(skin: F.Node, v: np.ndarray, polys: np.ndarray, fixed: list[int], rounds: int = RELAX_TANGENT_ROUNDS,
                  step: float = RELAX_TANGENT_STEP) -> np.ndarray:
    """Evens out the faces around the imprinted rings: every vertex but the rings' own moves toward the mean of its neighbours
    within the skin's tangent plane, then back onto the skin. Sliding a loop onto its ring leaves slivers beside it; a sliver
    flips as soon as the body changes, so the canonical mesh is relaxed before anything is bound to it."""
    from anatomy.ops import remesh as R
    edges = R.poly_edges(polys)
    n = len(v)
    keep = np.zeros(n, bool)
    if fixed:
        keep[np.asarray(fixed, np.int64)] = True
    deg = np.bincount(edges.ravel(), minlength=n).astype(np.float64)
    for _ in range(rounds):
        acc = np.stack([np.bincount(edges[:, 0], v[edges[:, 1], a], n) + np.bincount(edges[:, 1], v[edges[:, 0], a], n)
                        for a in range(3)], 1)
        mean = acc / np.maximum(deg, 1)[:, None]
        with torch.no_grad():
            g = F.gradient(skin, torch.as_tensor(v, dtype=torch.float32, device=F.default_device()), band=10.0).detach().cpu().numpy()
        nrm = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        d = mean - v
        d -= (d * nrm).sum(1, keepdims=True) * nrm
        d[keep] = 0.0
        v = project_np(skin, v + step * d)
    return v


BUILD_STEPS = ("extract", "rings", "remesh", "project", "relax", "weights", "unwrap")


def build(body: Any, *, voxel: float = 1.0, target_quads: int = 50000, density: list[dict[str, Any]] | None = None,
          out: str | Path | None = None, progress: Callable[[str], None] | None = None,
          blocks: Callable[[int, int], None] | None = None, live: Any = None) -> Canonical:
    """The canonical mesh of `body`'s plan, built from that body (any object with `skin`, `skel`, `bones`, `res`, `plan`).
    `progress` is told each of BUILD_STEPS as it starts, `blocks` (done, total) the extraction's blocks; `meta.seconds` keeps
    how long each step took. `live` (an anatomy.live.Feed) is shown the extraction's chunks and the mesh as it is made."""
    from .grid import extract, signed_volume
    from anatomy.ops import remesh as R
    from anatomy.ops.repair import compact, pieces

    seconds: dict[str, float] = {}
    clock = [time.time(), None]

    def step(name: str) -> None:
        now = time.time()
        if clock[1] is not None:
            seconds[clock[1]] = round(now - clock[0], 2)
        clock[0], clock[1] = now, name
        if progress is not None and name in BUILD_STEPS:
            progress(name)

    def show(name: str, v: np.ndarray, polys: np.ndarray) -> None:
        if live is not None:
            live.part("canonical", f"canonical:{name}", v, R.triangulate(v, polys)[0], max_faces=LIVE_MESH_FACES,
                      replaces="canonical", seconds=round(time.time() - clock[0], 2))

    plan, res, skel, skin = body.plan, body.res, body.skel, body.skin
    step("extract")
    lo, hi = skin.bounds()
    voxel = max(float(voxel), EXTRACT_VOXEL)
    pad = 3 * float(voxel)
    V0, F0 = extract(skin, lo.detach().cpu().numpy() - pad, hi.detach().cpu().numpy() + pad, voxel, progress=blocks,
                     chunks=None if live is None else live.chunks("canonical", LIVE_CHUNK_FACES))
    if not len(F0):
        raise ValueError("The skin field has no surface inside its bounds.")
    V0, F0 = compact(V0, F0[pieces(F0)[0]])

    step("rings")
    deform = rigmod.deform_skeleton(plan)
    heads_t, tails_t = rigmod.segments(deform, skel, getattr(body, "bones", None))
    heads, tails = _np(heads_t), _np(tails_t)
    rings, ring_missing = guide_rings(V0, F0, plan, deform, heads, tails)
    lines = [r for _, r in rings]
    boosts = density_boosts(plan, skel, V0) if density is None else list(density)

    step("remesh")
    v, polys, method, tried = remesh_skin(skin, V0, F0, lines, int(target_quads), boosts)
    show("remesh", v, polys)
    step("project")
    v = project_np(skin, v)
    v, loops = R.imprint(v, polys, lines, R.median_edge(v, polys))
    v = project_np(skin, v)
    show("project", v, polys)
    step("relax")
    v = relax_on_skin(skin, v, polys, fixed=[i for loop in loops if loop for i in loop])
    show("relax", v, polys)
    faces, partner = R.triangulate(v, polys)
    if signed_volume(v, faces) < 0:
        faces = faces[:, [0, 2, 1]]
    ring_stats = R.measure_rings(v, polys, lines, float(voxel))
    ring_report = [{"joint": jid, "line": line, "present": s["present"], "offset": s["offset"]}
                   for (jid, line), s in zip(rings, ring_stats)]

    step("weights")
    rec = rigmod.record(plan)
    tets = int(rec.get("tets", rigmod.TETS))
    joints, weights, wmethod, why = rigmod.weights(v, faces, deform, heads, tails, slots=rigmod.SLOTS, tets=tets)

    bind = _np(rigmod.bind_frames(deform, skel))
    R_, t_ = bind[joints][..., :3, :3], bind[joints][..., :3, 3]
    local = np.einsum("nkji,nkj->nki", R_, v[:, None, :] - t_)
    offset = sdf_np(skin, v)
    seg = tails - heads
    lengths = np.linalg.norm(seg, axis=1)
    axes = np.einsum("jik,ji->jk", bind[:, :3, :3], seg / np.maximum(lengths, 1e-9)[:, None])
    leaf, breadth = _length_sources(body, deform)

    step("unwrap")
    uv, tiles, uv_report = uvmod.unwrap(v, faces, plan, skel, deform.bases, heads, tails)
    step("done")

    nsfw = (res.dials or {}).get("nsfw", False)
    meta = {
        "plan": plan.name, "sex": res.sex, "nsfw": bool(_plain(nsfw)), "plan_hash": content_hash(plan),
        "key": cache_key(plan, res.sex, bool(_plain(nsfw))), "dials": _plain(dict(res.dials or {})), "pose": "A",
        "voxel": float(voxel), "extract_voxel": float(voxel), "target_quads": int(target_quads),
        "remesh": {"method": method, "tried": tried, "density": boosts, "extracted_faces": int(len(F0))},
        "weights": {"method": wmethod, "bbw_error": why}, "rings_missing": ring_missing, "uv": uv_report,
        "seconds": seconds,
    }
    canon = Canonical(vertices=v, faces=faces.astype(np.int64), quads=partner.astype(np.uint32), joints=joints,
                      weights=weights, local=local, offset=offset, uv=uv, tiles=tiles, deform=deform, bind=bind, axes=axes,
                      lengths=lengths, leaf=leaf, breadth=breadth, rings=ring_report, meta=meta)
    meta["quad_ratio"] = canon.quad_ratio
    if out is not None:
        save(canon, out)
    return canon


# ---------------------------------------------------------------------------------------------------------------- files


def save(canon: Canonical, folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lines = [r["line"] for r in canon.rings]
    with open(folder / "canonical.npz", "wb") as handle:
        np.savez_compressed(handle, vertices=canon.vertices, faces=canon.faces, quads=canon.quads, joints=canon.joints,
                            weights=canon.weights, local=canon.local, offset=canon.offset, uv=canon.uv, tiles=canon.tiles,
                            bind=canon.bind, axes=canon.axes, lengths=canon.lengths,
                            ring_points=np.concatenate(lines) if lines else np.zeros((0, 3)),
                            ring_sizes=np.asarray([len(x) for x in lines], np.int64))
    doc = {"schema": SCHEMA, "version": VERSION, "meta": canon.meta, "deform": canon.deform.as_dict(), "leaf": canon.leaf,
           "breadth": canon.breadth,
           "rings": [{k: x for k, x in r.items() if k != "line"} for r in canon.rings]}
    (folder / "canonical.json").write_text(json.dumps(_plain(doc), indent=1, allow_nan=False))


def load(folder: str | Path) -> Canonical:
    folder = Path(folder)
    doc = json.loads((folder / "canonical.json").read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{folder / 'canonical.json'} is not a {SCHEMA} file.")
    with np.load(folder / "canonical.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    splits = np.cumsum(a["ring_sizes"])[:-1]
    lines = np.split(a["ring_points"], splits) if len(a["ring_sizes"]) else []
    rings = [{**r, "line": line} for r, line in zip(doc["rings"], lines)]
    return Canonical(vertices=a["vertices"], faces=a["faces"], quads=a["quads"], joints=a["joints"], weights=a["weights"],
                     local=a["local"], offset=a["offset"], uv=a["uv"], tiles=a["tiles"],
                     deform=rigmod.Deform.from_dict(doc["deform"]), bind=a["bind"], axes=a["axes"], lengths=a["lengths"],
                     leaf=doc["leaf"], breadth=doc["breadth"], rings=rings, meta=doc["meta"])


# ---------------------------------------------------------------------------------------------------------------- conform


def _edges(faces: np.ndarray) -> np.ndarray:
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    if len(e) == 0:
        return e
    n = int(e.max()) + 1
    k = np.unique(e[:, 0] * n + e[:, 1])
    return np.stack([k // n, k % n], axis=1)


def _laplacian(p: torch.Tensor, e: torch.Tensor, deg: torch.Tensor) -> torch.Tensor:
    """Uniform Laplacian coordinates: mean of the neighbours minus the vertex (out of place, differentiable)."""
    total = torch.zeros_like(p).index_add(0, e[:, 0], p[e[:, 1]]).index_add(0, e[:, 1], p[e[:, 0]])
    return total / deg[:, None] - p


def _unit_normals(skin: F.Node, p: torch.Tensor) -> torch.Tensor:
    if not torch.is_grad_enabled() and p.shape[0] >= 256 and not F._GRAPH.get():
        _, g = F._fast_val_grad(skin, p, PROJECT_BAND)
    else:
        g = F.gradient(skin, p, band=PROJECT_BAND)
    return g / torch.sqrt(torch.clamp((g * g).sum(-1, keepdim=True), min=1e-24))


def _repair_flips_fast(canon: Canonical, p: torch.Tensor, e: torch.Tensor, deg: torch.Tensor,
                       skin: F.Node) -> tuple[torch.Tensor, int]:
    """Incremental GPU flip repair: only re-evaluates face gradients on faces whose vertices moved."""
    with torch.no_grad():
        f = torch.as_tensor(canon.faces, dtype=torch.long, device=p.device)
        a, b, c = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
        centres = (a + b + c) / 3
        _, g_faces = F._fast_val_grad(skin, centres, PROJECT_BAND)
        bad = (torch.cross(b - a, c - a, dim=-1) * g_faces).sum(-1) <= 0
        before = int(bad.sum())
        for _ in range(FLIP_ROUNDS):
            if not bool(bad.any()):
                break
            mark = torch.zeros(len(p), dtype=p.dtype, device=p.device)
            mark[f[bad].reshape(-1)] = 1.0
            spread = torch.zeros_like(mark).index_add(0, e[:, 0], mark[e[:, 1]]).index_add(0, e[:, 1], mark[e[:, 0]])
            idx = ((mark + spread) > 0).nonzero().squeeze(1)
            if idx.numel() == 0:
                break
            relaxed = p + FLIP_PULL * _laplacian(p, e, deg)
            moved_sub = F.project(skin, relaxed[idx], iterations=RELAX_PROJECT, band=PROJECT_BAND, step_limit=2.5)
            cand = p.index_put((idx,), moved_sub)
            v_moved = torch.zeros(len(p), dtype=torch.bool, device=p.device)
            v_moved[idx] = True
            dirty_f = (v_moved[f[:, 0]] | v_moved[f[:, 1]] | v_moved[f[:, 2]]).nonzero().squeeze(1)
            if dirty_f.numel():
                fd = f[dirty_f]
                ad, bd, cd = cand[fd[:, 0]], cand[fd[:, 1]], cand[fd[:, 2]]
                _, gd = F._fast_val_grad(skin, (ad + bd + cd) / 3, PROJECT_BAND)
                g_faces[dirty_f] = gd
                bad[dirty_f] = (torch.cross(bd - ad, cd - ad, dim=-1) * gd).sum(-1) <= 0
            if bool(bad.any()):
                s_mark = torch.zeros(len(p), dtype=p.dtype, device=p.device)
                s_mark[f[bad].reshape(-1)] = 1.0
                s_idx = (s_mark > 0).nonzero().squeeze(1)
                r_sub = relaxed[s_idx]
                d_val, g_val = F._fast_val_grad(skin, r_sub, PROJECT_BAND)
                n_val = g_val / torch.sqrt(torch.clamp((g_val * g_val).sum(-1, keepdim=True), min=1e-24))
                cand = cand.index_put((s_idx,), r_sub - d_val.clamp(-1.0, 1.0)[:, None] * n_val)
                v_moved2 = torch.zeros(len(p), dtype=torch.bool, device=p.device)
                v_moved2[s_idx] = True
                dirty_f2 = (v_moved2[f[:, 0]] | v_moved2[f[:, 1]] | v_moved2[f[:, 2]]).nonzero().squeeze(1)
                if dirty_f2.numel():
                    fd2 = f[dirty_f2]
                    ad2, bd2, cd2 = cand[fd2[:, 0]], cand[fd2[:, 1]], cand[fd2[:, 2]]
                    _, gd2 = F._fast_val_grad(skin, (ad2 + bd2 + cd2) / 3, PROJECT_BAND)
                    g_faces[dirty_f2] = gd2
                    bad[dirty_f2] = (torch.cross(bd2 - ad2, cd2 - ad2, dim=-1) * gd2).sum(-1) <= 0
            p = cand
        return p, before


def ratios(canon: Canonical, body: Any, M: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per group the length ratio along its axis and the breadth ratio across it (new body / canonical)."""
    heads = M[:, :3, 3]
    one = torch.ones((), dtype=M.dtype, device=M.device)
    along, across = [], []
    for j, kids in enumerate(canon.deform.children()):
        if kids and canon.lengths[j] > 1e-6:
            along.append(torch.linalg.norm(heads[kids].mean(0) - heads[j]) / float(canon.lengths[j]))
        elif canon.leaf[j] is not None and canon.leaf[j][1] > 0:
            along.append(body.res[canon.leaf[j][0]].to(M.dtype).to(M.device) / float(canon.leaf[j][1]))
        else:
            along.append(one)
        b = canon.breadth[j]
        across.append(body.res[b[0]].to(M.dtype).to(M.device) / float(b[1]) if b is not None and b[1] > 0 else one)
    return torch.stack(along), torch.stack(across)


def conform(canon: Canonical, body: Any, report: dict[str, Any] | None = None) -> torch.Tensor:
    """The canonical topology on `body`: vertices (n, 3) mm as a torch tensor on the body's device, differentiable in its
    parameters. Faces, UVs and weights stay the canonical mesh's."""
    M = rigmod.bind_frames(canon.deform, body.skel)
    fast_gpu = not M.requires_grad and F.default_device().type == "cuda"
    if fast_gpu:
        M = M.to(device=F.default_device())
    dev, dt = M.device, M.dtype
    work_dt = torch.float32 if fast_gpu else dt
    s_along, s_across = ratios(canon, body, M)
    J = torch.as_tensor(canon.joints, dtype=torch.long, device=dev)
    W = torch.as_tensor(canon.weights, dtype=dt, device=dev)
    X = torch.as_tensor(canon.local, dtype=dt, device=dev)
    A = torch.as_tensor(canon.axes, dtype=dt, device=dev)[J]  # (n, 4, 3)
    proj = (X * A).sum(-1, keepdim=True)
    Xs = s_along[J][..., None] * proj * A + s_across[J][..., None] * (X - proj * A)
    MJ = M[J]
    P = torch.einsum("nkij,nkj->nki", MJ[..., :3, :3], Xs) + MJ[..., :3, 3]
    skinned = (W[..., None] * P).sum(1)

    e = torch.as_tensor(_edges(canon.faces), dtype=torch.long, device=dev)
    deg = torch.zeros(len(skinned), dtype=dt, device=dev).index_add(0, e.reshape(-1), torch.ones(e.numel(), dtype=dt, device=dev))
    target = _laplacian(skinned, e, deg)
    off = torch.as_tensor(canon.offset, dtype=dt, device=dev)[:, None]

    skinned_w = skinned.to(work_dt)
    deg_w = deg.to(work_dt)
    target_w = target.to(work_dt)
    with torch.no_grad():
        d0 = F.evaluate(body.skin, skinned_w.detach(), COARSE_BAND).abs()
        near_mask = d0 < 10.0
    if fast_gpu:
        p = torch.empty_like(skinned_w)
        near_idx = near_mask.nonzero().squeeze(1)
        far_idx = (~near_mask).nonzero().squeeze(1)
        if near_idx.numel():
            p[near_idx] = F.project(body.skin, skinned_w[near_idx], iterations=COARSE_ITERATIONS, band=PROJECT_BAND, step_limit=2.5)
        if far_idx.numel():
            p[far_idx] = F.project(body.skin, skinned_w[far_idx], iterations=COARSE_ITERATIONS, band=COARSE_BAND, step_limit=10.0)
    else:
        near_skin = near_mask[:, None]
        p_coarse = F.project(body.skin, skinned_w, iterations=COARSE_ITERATIONS, band=COARSE_BAND, step_limit=10.0)
        p_fine = F.project(body.skin, skinned_w, iterations=COARSE_ITERATIONS, band=PROJECT_BAND, step_limit=2.5)
        p = torch.where(near_skin, p_fine, p_coarse)
    p = F.project(body.skin, p, iterations=6 if fast_gpu else PROJECT_ITERATIONS, band=PROJECT_BAND, step_limit=3.0)
    relax_rounds = 4 if fast_gpu else RELAX_ROUNDS
    relax_proj = 4 if fast_gpu else RELAX_PROJECT
    with torch.no_grad():
        cv = torch.as_tensor(canon.vertices, dtype=work_dt, device=dev)
        old_len = torch.linalg.norm(cv[e[:, 0]] - cv[e[:, 1]], dim=-1).clamp(min=1e-6)
        min_edge = torch.full((len(p),), 100.0, dtype=work_dt, device=dev)
        min_edge.scatter_reduce_(0, e[:, 0], old_len, reduce="amin", include_self=True)
        min_edge.scatter_reduce_(0, e[:, 1], old_len, reduce="amin", include_self=True)
        max_tangential = (0.35 * min_edge)[:, None]
    for _ in range(relax_rounds):
        n = _unit_normals(body.skin, p)
        d = _laplacian(p, e, deg_w) - target_w
        d = d - (d * n).sum(-1, keepdim=True) * n
        step_d = RELAX_STEP * d
        d_norm = torch.linalg.norm(step_d, dim=-1, keepdim=True).clamp(min=1e-9)
        step_d = step_d * torch.clamp(max_tangential / d_norm, max=1.0)
        p = F.project(body.skin, p + step_d, iterations=relax_proj, band=PROJECT_BAND, step_limit=2.0)
    for _ in range(3):
        with torch.no_grad():
            new_len = torch.linalg.norm(p.detach()[e[:, 0]] - p.detach()[e[:, 1]], dim=-1)
            stretched = new_len > 2.2 * old_len
            if not bool(stretched.any()):
                break
            s_mark = torch.zeros(len(p), dtype=work_dt, device=dev)
            s_mark[e[stretched].reshape(-1)] = 1.0
            s_idx = (s_mark > 0).nonzero().squeeze(1)
        s_relaxed = (p + 0.85 * _laplacian(p, e, deg_w))[s_idx]
        s_moved = F.project(body.skin, s_relaxed, iterations=relax_proj, band=PROJECT_BAND, step_limit=2.5)
        p = p.index_put((s_idx,), s_moved)
    if fast_gpu:
        p, before = _repair_flips_fast(canon, p, e, deg_w, body.skin)
    else:
        before = int(flipped_faces(canon, p, body.skin).sum())
        for _ in range(FLIP_ROUNDS):
            bad = flipped_faces(canon, p, body.skin)
            if not bool(bad.any()):
                break
            p = repair_flips(canon, p, bad, e, deg_w, body.skin)
    if work_dt != dt:
        p = F.project(body.skin, p.to(dt), iterations=2, band=PROJECT_BAND, step_limit=1.0)
    if report is not None:
        with torch.no_grad():
            residual = F.evaluate(body.skin, p.detach(), PROJECT_BAND).abs()
        report["residual"] = {"max": float(residual.max()), "p99": float(torch.quantile(residual.to(torch.float64), 0.99))}
        report["flipped_before_repair"] = before
    disp = torch.linalg.norm((p - skinned).detach(), dim=-1, keepdim=True)
    off_damped = off * torch.exp(-((disp / 15.0) ** 2))
    p_off = p + off_damped * _unit_normals(body.skin, p.to(work_dt)).to(dt)
    bad_off = flipped_faces(canon, p_off, body.skin)
    if bool(bad_off.any()):
        with torch.no_grad():
            f = torch.as_tensor(canon.faces, dtype=torch.long, device=dev)
            keep_v = torch.zeros(len(p), dtype=torch.bool, device=dev)
            keep_v[f[bad_off].reshape(-1)] = True
        p = torch.where(keep_v[:, None], p, p_off)
    else:
        p = p_off
    if report is not None:
        report.update(quality(canon, p, body.skin))
    return p


def flipped_faces(canon: Canonical, V: torch.Tensor, skin: F.Node) -> torch.Tensor:
    """Per face (m,) bool: its normal points against the field gradient at its centre (no gradient flows through it)."""
    with torch.no_grad():
        v = V.detach()
        f = torch.as_tensor(canon.faces, dtype=torch.long, device=v.device)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        centres = (a + b + c) / 3
        g = F.gradient(skin, centres.to(torch.float32) if centres.device.type == "cuda" else centres, band=PROJECT_BAND).to(v.dtype)
        return (torch.cross(b - a, c - a, dim=-1) * g).sum(-1) <= 0


def repair_flips(canon: Canonical, p: torch.Tensor, bad: torch.Tensor, e: torch.Tensor, deg: torch.Tensor,
                 skin: F.Node) -> torch.Tensor:
    """One repair pass: the vertices of the flipped faces and their neighbours go FLIP_PULL of the way to the mean of their
    neighbours and back onto the skin; every other vertex stays (differentiable: the choice is a mask, the move is not)."""
    with torch.no_grad():
        f = torch.as_tensor(canon.faces, dtype=torch.long, device=p.device)
        mark = torch.zeros(len(p), dtype=p.dtype, device=p.device)
        mark[f[bad].reshape(-1)] = 1.0
        spread = torch.zeros_like(mark).index_add(0, e[:, 0], mark[e[:, 1]]).index_add(0, e[:, 1], mark[e[:, 0]])
        idx = ((mark + spread) > 0).nonzero().squeeze(1)
    if idx.numel() == 0:
        return p
    relaxed = p + FLIP_PULL * _laplacian(p, e, deg)
    moved_sub = F.project(skin, relaxed[idx], iterations=RELAX_PROJECT, band=PROJECT_BAND, step_limit=3.0)
    cand = p.index_put((idx,), moved_sub)
    still_bad = flipped_faces(canon, cand, skin)
    if bool(still_bad.any()):
        with torch.no_grad():
            s_mark = torch.zeros(len(p), dtype=p.dtype, device=p.device)
            s_mark[f[still_bad].reshape(-1)] = 1.0
            s_idx = (s_mark > 0).nonzero().squeeze(1)
            r_sub = relaxed[s_idx]
            d = F.evaluate(skin, r_sub.detach(), PROJECT_BAND).clamp(-1.0, 1.0)[:, None]
        gentle_sub = r_sub - d * _unit_normals(skin, r_sub)
        cand = cand.index_put((s_idx,), gentle_sub)
    return cand


def quality(canon: Canonical, V: torch.Tensor, skin: F.Node) -> dict[str, Any]:
    """Flipped faces (normal against the field gradient at the face centre) and edge-length ratios (new / canonical)."""
    with torch.no_grad():
        v = V.detach().to(torch.float64)
        f = torch.as_tensor(canon.faces, dtype=torch.long, device=v.device)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        normal = torch.cross(b - a, c - a, dim=-1)
        centres = (a + b + c) / 3
        g = F.gradient(skin, centres.to(torch.float32) if centres.device.type == "cuda" else centres, band=PROJECT_BAND).to(v.dtype)
        flipped = int(((normal * g).sum(-1) <= 0).sum())
        e = _edges(canon.faces)
        et = torch.as_tensor(e, dtype=torch.long, device=v.device)
        new = torch.linalg.norm(v[et[:, 0]] - v[et[:, 1]], dim=-1).cpu().numpy()
    old = np.linalg.norm(canon.vertices[e[:, 0]] - canon.vertices[e[:, 1]], axis=1)
    r = new / np.maximum(old, 1e-9)
    return {"flipped": flipped, "edge_ratio": {"min": float(r.min()), "p01": float(np.quantile(r, 0.01)),
                                               "median": float(np.median(r)), "p99": float(np.quantile(r, 0.99)),
                                               "max": float(r.max())}}
