"""`face_rig` (GPU, 3d-plan.md stage 8): expression shapes made by actuating this face's own muscles under its skin, and the
teeth, gums, tongue and eyes (anatomy/plan/mouth_eyes.py).

Params (contracts/api.ts `FaceRigParams`): `{ body, skeleton, layers, shapes: ('arkit' | 'facs')[] }`: the topology mesh
(body.glb, metres), the anatomy stage's skeleton.json (mm) and layers.glb (bones and muscles, metres).

1. The facial soft tissue as a tet mesh: a grid of VOXEL_MM cells in the skull's frame (+X left, +Y up, +Z anterior) over the
   face (from below the menton to above the glabella, forward of the jaw joint), each cell six tets (Freudenthal), a cell kept
   when its centre is inside the skin (or within half a cell's diagonal of it) and outside every bone, and not enclosed by bone
   (ENCLOSED_RAYS of 14 rays meet bone before skin: the cranial cavity, the sinuses). Carved out: the globes (anatomy/plan/
   mouth_eyes.py `globe`, the plan's eyes) and the oral fissure (one cell layer at the stomion across the mouth's width, from in
   front of the lips back past the second molars), so the lids and the lips are flaps that can close. Vertices in or within
   half a cell of a bone are pinned: to the mandible (it turns rigidly about the TMJ by the shape's jaw DOFs, clamped to the
   joint's range) or fixed (the skull and every other bone), as are the cut faces of the box; pieces holding fewer than
   PIN_MIN pins are dropped. Each face muscle's tets are the cells inside its mesh in layers.glb (a TUBE_MM tube along its path
   when the mesh is missing, said in the log), their fibres along its route through the skeleton's landmarks.
2. Each shape (anatomy/plan/face_actuation.py: the action-unit table, actuation, the projected-Newton solve on the device) is
   solved from the neutral with the lids and lips in contact (the upper flap's carved faces against the lower's and back, the
   lids over the globe); its deltas on body.glb's vertices (barycentric in the tet mesh; vertices on the eye or not inside the
   tissue keep 0) go to face.npz under its name (float32 metres, (n, 3)).
Live: the steps; mouth_eyes' parts; the tissue's outer surface as `face:tissue` and each solved shape as `face:shape:<name>` on
layer `face` (each replacing the last); numbers per shape (`penetrationMm`, the `eyelidGapMm` of a blink, the `lipGapMm` of
the closed mouth) and at the end the worst of each with `lidClearanceMm` (mouth_eyes); preview.png (front views of a few
shapes, kind `view`). Outputs face.npz, mouth.glb, eyes.glb, preview.png, report.json.
Result `FaceRigResult`: `{ shapes, eyelidGapMm, lipGapMm, penetrationMm, seconds }`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from anatomy.job import Job
from anatomy.live import Feed

OP = "face_rig"
FACE_NPZ, PREVIEW_PNG, REPORT_JSON = "face.npz", "preview.png", "report.json"
SETS = ("arkit", "facs")
VOXEL_MM = 2.0  # the tissue grid's cell [design value: a lid is two cells thick]
MAX_CELLS = 80_000  # the cell grows until the tissue fits (six tets a cell)
BELOW_MM, ABOVE_MM, BEHIND_MM = 12.0, 70.0, 15.0  # the face box: below the menton, above the glabella, behind the TMJ
ENCLOSED_DEPTH_MM = 6.0  # cells this deep under the skin are tried for being enclosed by bone
ENCLOSED_RAYS = 12  # of 14 rays meeting bone before skin
MOUTH_FRONT_MM, MOUTH_BACK_MM = 15.0, 5.0  # the oral fissure in front of the lips, behind the second molars
INTERCANINE_SHARE = 0.75  # mouth width = intercanine width / this (anatomy/plan/volumes/head.py `lips`)
TUBE_MM = 3.0
PIN_MIN = 4
LIVE_FACES = 60_000
PREVIEW = ("jawOpen", "eyeBlinkLeft", "mouthSmileLeft", "browInnerUp", "mouthPucker", "AU12", "AU45", "AU26", "AU1")
PREVIEW_SIZE = (320, 400)
_DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
                 + [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], np.float64)
_DIRS /= np.linalg.norm(_DIRS, axis=1, keepdims=True)


def checked(params: dict[str, Any]) -> dict[str, Any]:
    """The params read and checked, in words when one is wrong."""
    for key in ("body", "skeleton", "layers"):
        if not params.get(key):
            raise ValueError(f"face_rig needs `{key}`.")
    shapes = list(params.get("shapes") or [])
    if not shapes or any(s not in SETS for s in shapes):
        raise ValueError("face_rig needs `shapes`: one or both of arkit, facs.")
    return {"body": str(params["body"]), "skeleton": str(params["skeleton"]), "layers": str(params["layers"]), "shapes": shapes}


def read_body(path) -> tuple[np.ndarray, np.ndarray]:
    """body.glb's mesh as stored: vertices (n, 3) metres in its own vertex order (the UDIM primitives share one buffer) and
    faces (m, 3)."""
    from anatomy.gltf_rig import accessor, load_gltf

    gltf, blob = load_gltf(path)
    nodes = [n for n in gltf.nodes if n.mesh is not None]
    if not nodes:
        raise ValueError("body.glb has no mesh.")
    node = next((n for n in nodes if n.name == "body"), nodes[0])
    prims = gltf.meshes[node.mesh].primitives
    positions = [p.attributes.POSITION for p in prims]
    if len(set(positions)) == 1:
        V = accessor(gltf, blob, positions[0])
        F = np.concatenate([accessor(gltf, blob, p.indices).reshape(-1, 3) for p in prims])
    else:
        vs, fs, offset = [], [], 0
        for p in prims:
            v = accessor(gltf, blob, p.attributes.POSITION)
            vs.append(v)
            fs.append(accessor(gltf, blob, p.indices).reshape(-1, 3) + offset)
            offset += len(v)
        V, F = np.concatenate(vs), np.concatenate(fs)
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


def _scene(meshes):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    ids = [scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(V, np.float32)), o3d.core.Tensor(np.ascontiguousarray(F, np.uint32)))
           for V, F in meshes]
    return scene, ids


def _q(P):
    import open3d as o3d

    return o3d.core.Tensor(np.ascontiguousarray(P, np.float32))


def _mark(skull, base: str, name: str, side: str | None) -> np.ndarray | None:
    """A landmark of a bone base (the side's instance when sided; an unsided bone's point mirrored for "R"), or None."""
    if base.endswith(("_L", "_R")):
        ref = f"{base}.{name}"
        return np.asarray(skull.marks[ref], np.float64) if ref in skull.marks else None
    sided = f"{base}_{side or 'L'}.{name}"
    if sided in skull.marks:
        return np.asarray(skull.marks[sided], np.float64)
    ref = f"{base}.{name}"
    if ref not in skull.marks:
        return None
    return skull.point(ref, side)


def _att_points(skull, att, side: str | None) -> np.ndarray | None:
    a = {"landmark": att} if isinstance(att, str) else att
    refs = [a["landmark"]] if "landmark" in a else list(a.get("line") or [])
    if not refs:
        return None  # a `point` attachment holds expressions in its bone's frame the skeleton file does not carry
    pts = []
    for ref in refs:
        base, _, name = str(ref).partition(".")
        p = _mark(skull, base, name, side)
        if p is None:
            return None
        pts.append(p)
    return np.stack(pts)


def _heads(skull, rec: dict[str, Any]) -> list[dict[str, Any]]:
    side = rec.get("side")
    heads = []
    for h in rec["heads"]:
        O, Q = _att_points(skull, h["origin"], side), _att_points(skull, h["insertion"], side)
        vias = [_att_points(skull, v, side) for v in h.get("via") or []]
        if O is None or Q is None or any(v is None for v in vias):
            continue
        heads.append({"origin": O, "insertion": Q, "via": [v.mean(0) for v in vias]})
    return heads


def _path_distance(P: np.ndarray, heads) -> np.ndarray:
    from anatomy.plan.face_actuation import _closest_on_polyline

    best = np.full(len(P), np.inf)
    for h in heads:
        path = np.concatenate([h["origin"].mean(0)[None], np.asarray(h["via"]).reshape(-1, 3), h["insertion"].mean(0)[None]])
        best = np.minimum(best, np.linalg.norm(P - _closest_on_polyline(P, path), axis=1))
    return best


def _components(n: int, tets: np.ndarray) -> np.ndarray:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    pairs = np.concatenate([tets[:, [0, 1]], tets[:, [1, 2]], tets[:, [2, 3]]])
    graph = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(graph, directed=False)[1]


class Tissue:
    """The face's tet mesh and what the solve needs about it (see the module docstring, step 1)."""

    def __init__(self, sk: dict[str, Any], layers: list[dict[str, Any]], body_mm: np.ndarray, body_faces: np.ndarray,
                 info: dict[str, tuple[str, str | None]], records: dict[str, dict[str, Any]], feed: Feed, job: Job):
        from anatomy.plan import mouth_eyes

        self.feed, self.job = feed, job
        skull = mouth_eyes.Skull(sk)
        M = skull.frame("skull")
        u, _, vt = np.linalg.svd(M[:3, :3])
        self.R, self.o = u @ vt, M[:3, 3]
        plan, res = mouth_eyes.resolved(sk)
        self.globes = {s: mouth_eyes.globe(plan, res, skull, s) for s in ("L", "R")}
        self.eye_distance = mouth_eyes.eye_distance
        local = lambda p: (np.asarray(p, np.float64) - self.o) @ self.R  # noqa: E731
        tmj = (sk.get("joints") or {}).get("tmj")
        if not tmj or tmj.get("center") is None:
            raise ValueError("skeleton.json has no posed jaw joint (tmj).")
        self.tmj = tmj
        menton, glabella = (_mark(skull, b, n, None) for b, n in (("mandible", "menton"), ("frontal", "glabella")))
        if menton is None or glabella is None:
            raise ValueError("skeleton.json lacks mandible.menton or frontal.glabella.")
        BL = local(body_mm)
        y_lo, y_hi = local(menton)[1] - BELOW_MM, local(glabella)[1] + ABOVE_MM
        z_lo = local(np.asarray(tmj["center"], np.float64))[2] - BEHIND_MM
        region = (BL[:, 1] >= y_lo) & (BL[:, 1] <= y_hi) & (BL[:, 2] >= z_lo)
        if region.sum() < 100:
            raise ValueError("body.glb has almost no surface over the face (is it in the skeleton's frame, metres?).")
        self.body_mm, self.body_faces, self.region = body_mm, body_faces, region

        # the oral fissure from the jaws' landmarks; its front on the skin
        prosthion = _mark(skull, "maxilla", "prosthion", "L")
        infradentale = _mark(skull, "mandible", "infradentale", None)
        canines = [_mark(skull, "maxilla", "supra_canine", s) for s in ("L", "R")]
        molar = _mark(skull, "maxilla", "ectomolare", "L")
        if prosthion is None or infradentale is None or any(c is None for c in canines) or molar is None:
            raise ValueError("skeleton.json lacks the jaws' landmarks (maxilla prosthion, supra_canine, ectomolare; mandible infradentale).")
        y_st = (local(prosthion)[1] + local(infradentale)[1]) / 2
        z_pr = local(prosthion)[2]
        body_scene, (body_id,) = _scene([(body_mm, body_faces)])
        origin = self.o + self.R @ np.array([0.0, y_st, z_pr])
        hit = body_scene.cast_rays(_q(np.concatenate([origin, self.R[:, 2]])[None]))["t_hit"].numpy()[0]
        z_st = z_pr + (float(hit) if np.isfinite(hit) else 12.0)
        self.stomion = self.o + self.R @ np.array([0.0, y_st, z_st])
        width = float(np.linalg.norm(canines[0] - canines[1])) / INTERCANINE_SHARE
        z_back = local(molar)[2] - MOUTH_BACK_MM
        self.mouth = {"y": y_st, "width": width, "z": (z_back, z_st + MOUTH_FRONT_MM)}

        # the bones over the face
        lo_w = body_mm[region].min(0) - 10.0
        hi_w = body_mm[region].max(0) + 10.0
        self.bones = []
        for row in layers:
            ex = row.get("extras") or {}
            if ex.get("layer") != "bone" and not ex.get("bone"):
                continue
            V = np.asarray(row["vertices_m"], np.float64) * 1000.0
            if len(V) and (V.max(0) >= lo_w).all() and (V.min(0) <= hi_w).all():
                self.bones.append((str(ex.get("bone") or row["name"]), V, np.asarray(row["faces"], np.int64)))
        if not any(b[0] == "mandible" for b in self.bones):
            raise ValueError("layers.glb has no mandible over the face.")
        self.muscle_meshes = {}
        for row in layers:
            name = str(row["name"])
            inst = name.split(":", 1)[1] if name.startswith("muscle:") else (row.get("extras") or {}).get("part")
            if inst in info and (name.startswith("muscle:") or (row.get("extras") or {}).get("layer") == "muscle"):
                self.muscle_meshes[inst] = (np.asarray(row["vertices_m"], np.float64) * 1000.0, np.asarray(row["faces"], np.int64))

        h = VOXEL_MM
        for _ in range(4):
            kept = self._cells(h, BL, y_lo, y_hi, z_lo, body_scene)
            if int(kept.sum()) <= MAX_CELLS:
                break
            h *= (int(kept.sum()) / MAX_CELLS) ** (1.0 / 3.0)
        self.h = h
        feed.log(f"tissue grid: {h:.2f} mm cells, {int(kept.sum())} cells")
        job.check()
        self._mesh(kept)
        self._muscles(info, records, skull)
        self._contacts()
        self._embed()

    # -- cells

    def _cells(self, h: float, BL, y_lo, y_hi, z_lo, body_scene) -> np.ndarray:
        R, o = self.R, self.o
        lo = np.array([BL[self.region, 0].min() - h, y_lo, z_lo])
        hi = np.array([BL[self.region, 0].max() + h, y_hi, BL[self.region, 2].max() + h])
        nc = np.maximum(np.ceil((hi - lo) / h).astype(np.int64), 1)
        hi = lo + nc * h
        self.lo, self.hi, self.nc = lo, hi, nc
        ii, jj, kk = np.meshgrid(*(np.arange(n) for n in nc), indexing="ij")
        C = lo + (np.stack([ii, jj, kk], -1).reshape(-1, 3) + 0.5) * h
        W = o + C @ R.T
        self.centres_local, self.centres = C, W
        inside = body_scene.compute_occupancy(_q(W)).numpy() > 0.5
        near = body_scene.compute_distance(_q(W)).numpy().astype(np.float64)
        cand = inside | (near < 0.87 * h)
        in_bone = np.zeros(len(W), bool)
        for _, V, F in self.bones:
            box = cand & (W >= V.min(0) - h).all(1) & (W <= V.max(0) + h).all(1)
            if box.any():
                scene, _ = _scene([(V, F)])
                in_bone[box] |= scene.compute_occupancy(_q(W[box])).numpy() > 0.5
        self.job.check()
        deep = cand & ~in_bone & inside & (near >= ENCLOSED_DEPTH_MM)
        enclosed = np.zeros(len(W), bool)
        if deep.any():
            scene, ids = _scene([(self.body_mm, self.body_faces)] + [(V, F) for _, V, F in self.bones])
            P = W[deep]
            rays = np.concatenate([np.repeat(P, len(_DIRS), 0), np.tile(_DIRS, (len(P), 1))], 1)
            gid = scene.cast_rays(_q(rays))["geometry_ids"].numpy().astype(np.int64).reshape(len(P), len(_DIRS))
            bone_ids = np.array(ids[1:], np.int64)
            enclosed[deep] = np.isin(gid, bone_ids).sum(1) >= ENCLOSED_RAYS
        owner = np.zeros(len(W), np.int8)
        for k, s in enumerate(("L", "R"), start=1):
            owner[self.eye_distance(self.globes[s], W) < 0.5 * h] = k
        m = self.mouth
        mouth = (np.abs(C[:, 1] - m["y"]) <= 0.5 * h) & (np.abs(C[:, 0]) <= m["width"] / 2) & (C[:, 2] >= m["z"][0]) \
            & (C[:, 2] <= m["z"][1])
        owner[mouth & (owner == 0)] = 3
        self.owner = owner
        return cand & ~in_bone & ~enclosed & (owner == 0)

    def _mesh(self, kept: np.ndarray) -> None:
        from anatomy.plan.sim import tets as simtets

        Vl, T = simtets.grid_tets(self.lo, self.hi, self.nc)
        N = int(np.prod(self.nc))
        cell = np.arange(len(T)) % N
        T, cell = T[kept[cell]], cell[kept[cell]]
        used, T = np.unique(T, return_inverse=True)
        T = T.reshape(-1, 4)
        Vl = Vl[used]
        X = self.o + Vl @ self.R.T
        # pins: in or near a bone (the nearest), and the box's cut faces
        h = self.h
        best = np.full(len(X), np.inf)
        bone_of = np.full(len(X), -1, np.int64)
        names = [b[0] for b in self.bones]
        for b, (_, V, F) in enumerate(self.bones):
            box = (X >= V.min(0) - h).all(1) & (X <= V.max(0) + h).all(1)
            if not box.any():
                continue
            scene, _ = _scene([(V, F)])
            d = scene.compute_distance(_q(X[box])).numpy().astype(np.float64)
            d[scene.compute_occupancy(_q(X[box])).numpy() > 0.5] = 0.0
            rows = np.flatnonzero(box)
            better = (d <= 0.5 * h) & (d < best[rows])
            best[rows[better]], bone_of[rows[better]] = d[better], b
        cut = (np.abs(Vl[:, 1] - self.lo[1]) < 1e-6) | (np.abs(Vl[:, 1] - self.hi[1]) < 1e-6) | (np.abs(Vl[:, 2] - self.lo[2]) < 1e-6)
        jaw = bone_of == names.index("mandible")
        fixed = ((bone_of >= 0) & ~jaw) | cut
        jaw &= ~fixed
        comp = _components(len(X), T)
        pins = np.bincount(comp, weights=(fixed | jaw).astype(np.float64), minlength=comp.max() + 1)
        good = pins[comp] >= PIN_MIN
        keep_t = good[T].all(1)
        dropped = int((~keep_t).sum())
        T = T[keep_t]
        cell = cell[keep_t]
        used, T = np.unique(T, return_inverse=True)
        T = T.reshape(-1, 4)
        if not len(T):
            raise ValueError("The face's soft tissue came out empty (no tissue held by the skull between the bones and the skin).")
        self.X, self.T, self.tet_cell = X[used], T, cell
        self.fixed, self.jaw = fixed[used], jaw[used]
        self.feed.log(f"tissue: {len(self.X)} vertices, {len(T)} tets, {int(self.fixed.sum())} fixed and {int(self.jaw.sum())} "
                      f"jaw pins{f', {dropped} loose tets dropped' if dropped else ''}")

    def _muscles(self, info, records, skull) -> None:
        from anatomy.plan.face_actuation import fibre_directions

        cells = np.unique(self.tet_cell)
        centre = self.centres[cells]
        muscle_of = np.full(len(cells), -1, np.int64)
        self.names = sorted(info, key=lambda i: (records[i].get("layer", 1), i))
        self.heads = {}
        for k, inst in enumerate(self.names):
            heads = _heads(skull, records[inst])
            self.heads[inst] = heads
            if inst in self.muscle_meshes:
                V, F = self.muscle_meshes[inst]
                box = (centre >= V.min(0)).all(1) & (centre <= V.max(0)).all(1)
                if box.any():
                    scene, _ = _scene([(V, F)])
                    rows = np.flatnonzero(box)
                    muscle_of[rows[scene.compute_occupancy(_q(centre[box])).numpy() > 0.5]] = k
            elif heads:
                muscle_of[_path_distance(centre, heads) < TUBE_MM] = k
                self.feed.log(f"{inst}: no mesh in layers.glb, a {TUBE_MM:g} mm tube along its path")
            else:
                self.feed.log(f"{inst}: no mesh in layers.glb and no landmarks for its path; left out")
        fib = np.zeros((len(cells), 3))
        for k, inst in enumerate(self.names):
            rows = np.flatnonzero(muscle_of == k)
            if len(rows) and self.heads[inst]:
                fib[rows] = fibre_directions(centre[rows], self.heads[inst])
            elif len(rows):
                muscle_of[rows] = -1
        where = np.searchsorted(cells, self.tet_cell)
        self.tet_muscle = muscle_of[where]
        self.fibers = fib[where]
        counted = np.bincount(self.tet_muscle[self.tet_muscle >= 0], minlength=len(self.names))
        self.feed.log("muscles in the tissue: " + ", ".join(f"{n} {c}" for n, c in zip(self.names, counted) if c))

    def _contacts(self) -> None:
        from anatomy.plan import face_actuation as fa
        from anatomy.plan.sim.tets import boundary_faces

        X, h = self.X, self.h
        Fb = boundary_faces(self.T)
        self.outer = Fb
        c = X[Fb].mean(1)
        n = np.cross(X[Fb[:, 1]] - X[Fb[:, 0]], X[Fb[:, 2]] - X[Fb[:, 0]])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        probe = ((c + 0.5 * h * n) - self.o) @ self.R
        idx = np.floor((probe - self.lo) / h).astype(np.int64)
        ok = ((idx >= 0) & (idx < self.nc)).all(1)
        cell = (idx[:, 0] * self.nc[1] + idx[:, 1]) * self.nc[2] + idx[:, 2]
        owner = np.zeros(len(Fb), np.int8)
        owner[ok] = self.owner[cell[ok]]
        up = self.R[:, 1]
        self.closures: dict[str, fa.Contact] = {}
        self.contacts: list[fa.Contact] = []
        self.spheres: list[fa.Sphere] = []
        for key, k, centre in (("eye_L", 1, self.globes["L"]["c"]), ("eye_R", 2, self.globes["R"]["c"]), ("lips", 3, self.stomion)):
            faces = Fb[owner == k]
            if not len(faces):
                self.feed.log(f"{key}: no carved surface in the tissue; its closure is not measured")
                continue
            above = (X[faces].mean(1) - centre) @ up > 0
            upper, lower = faces[above], faces[~above]
            if not len(upper) or not len(lower):
                self.feed.log(f"{key}: the carved surface has one side only; its closure is not measured")
                continue
            self.closures[key] = fa.Contact(f"{key}:upper", np.unique(upper), lower)
            self.contacts += [self.closures[key], fa.Contact(f"{key}:lower", np.unique(lower), upper)]
            if key.startswith("eye"):
                g = self.globes[key[-1]]
                verts = np.unique(faces)
                radius = min(float(g["radii"].min()), float(np.linalg.norm(X[verts] - g["c"], axis=1).min()) - 1.5 * fa.D_HAT_MM)
                if radius > 0.5 * float(g["radii"].min()):
                    self.spheres.append(fa.Sphere(f"globe_{key[-1]}", verts, g["c"], radius))
        self.feed.log("contact: " + ", ".join(f"{c.name} {len(c.points)} points on {len(c.triangles)} faces" for c in self.contacts))

    def _embed(self) -> None:
        from anatomy.tets import embed

        P = self.body_mm
        lo = (P - self.o) @ self.R
        inside = self.region & (lo >= self.lo).all(1) & (lo <= self.hi).all(1)
        for g in self.globes.values():
            inside &= self.eye_distance(g, P) >= 0.5 * self.h
        rows = np.flatnonzero(inside)
        tet, bary, _, moved = embed(P[rows], self.X, self.T)
        ok = moved <= self.h
        self.emb_rows, self.emb_tet, self.emb_bary = rows[ok], tet[ok], bary[ok]
        shown = np.zeros(len(P), bool)
        shown[self.region] = True
        self.live_faces = self.body_faces[shown[self.body_faces].all(1)]
        self.feed.log(f"body.glb: {len(self.emb_rows)} face vertices ride the tissue")

    def deltas(self, x: np.ndarray) -> np.ndarray:
        """Per body.glb vertex (n, 3) mm: the tissue's displacement at it."""
        D = np.zeros_like(self.body_mm)
        U = x - self.X
        D[self.emb_rows] = np.einsum("sk,skd->sd", self.emb_bary, U[self.T[self.emb_tet]])
        return D


def run(job: Job) -> dict:
    started = time.monotonic()
    p = checked(job.params or {})
    import torch
    from scipy.spatial import cKDTree

    from anatomy.gpu import device as devices
    from anatomy.plan import face_actuation as fa
    from anatomy.plan import mouth_eyes
    from anatomy.plan.export import read_glb_meshes
    from anatomy.plan.schema import load_plan

    feed = Feed(job)
    device = devices.device()
    feed.step("read", "Reading the body, skeleton and layers", 0, 1)
    feed.log(f"device: {device}")
    sk = json.loads(job.input(p["skeleton"]).read_text())
    layers = read_glb_meshes(job.input(p["layers"]))
    body_m, body_faces = read_body(job.input(p["body"]))
    body_mm = body_m * 1000.0
    table = fa.load_table()
    plan = load_plan(sk.get("plan") or "human")
    records = {i: r for i, r in plan.kind("muscles").items() if r.get("group") == "face"}
    info = {i: (r["base"], r["side"]) for i, r in records.items()}
    issues = fa.table_issues(table, info)
    if issues:
        raise ValueError("The action-unit table does not match the plan's face muscles: " + "; ".join(issues[:6]))
    names = fa.shape_names(table, p["shapes"])
    feed.log(f"body.glb: {len(body_mm)} vertices; {len(names)} shapes to solve")

    feed.step("mouth_eyes", "Eyes and mouth", 0, 3)
    made = mouth_eyes.write(job, job.input(p["layers"]), job.input(p["skeleton"]), job.input(p["body"]), feed)
    feed.measured([{"id": "lidClearanceMm", "on": None, "value": made["lidClearanceMm"]},
                   {"id": "mouthPenetrationMm", "on": None, "value": made["penetrationMm"]}])

    feed.step("tissue", "Meshing the facial soft tissue", 0, 1)
    tissue = Tissue(sk, layers, body_mm, body_faces, info, records, feed, job)
    feed.part("face", "face:tissue", tissue.X, tissue.outer, max_faces=LIVE_FACES, replaces="face:")

    labels = np.where(tissue.tet_muscle >= 0, "muscle", "fat")
    mu, lam = fa.materials(labels)
    pinned = tissue.fixed | tissue.jaw
    solver = fa.Solver(tissue.X, tissue.T, mu=mu, lam=lam, pinned=pinned, contacts=tissue.contacts, spheres=tissue.spheres,
                       device=device, log=feed.log, check=job.check)
    centroids = tissue.X[solver.tets_np].mean(1)
    refs = {"orbit_L": tissue.globes["L"]["c"], "orbit_R": tissue.globes["R"]["c"], "mouth": tissue.stomion}
    params = fa.TetParams(centroids, tissue.tet_muscle, tissue.names, frame=(tissue.R, tissue.o), refs=refs)
    shape_info = {n: info[n] for n in tissue.names}

    tmj = tissue.tmj
    frame = np.asarray(tmj["frame"], np.float64).reshape(4, 4)[:3, :3]
    dofs = tmj.get("dofs") or []
    ranges = {d["name"]: (d.get("norm") or {}).get("both") for d in dofs}
    jaw_rows = np.flatnonzero(tissue.jaw)
    fix_rows = np.flatnonzero(tissue.fixed)
    d_jaw = cKDTree(tissue.X[jaw_rows]).query(tissue.X)[0] if len(jaw_rows) else np.full(len(tissue.X), np.inf)
    d_fix = cKDTree(tissue.X[fix_rows]).query(tissue.X)[0] if len(fix_rows) else np.full(len(tissue.X), np.inf)
    blend = np.where(np.isfinite(d_jaw), d_fix / np.maximum(d_fix + d_jaw, 1e-9), 0.0)
    blend = np.where(np.isfinite(blend), blend, 0.0)
    rest_t = solver.rest

    def jaw_values(shape) -> dict[str, float]:
        out = {}
        for dof, v in shape.jaw.items():
            r = ranges.get(dof)
            out[dof] = float(np.clip(v, r[0], r[1])) if r else float(v)
        return out

    def pinned_for(values):
        if not any(values.values()):
            return None

        def at(f: float):
            M = fa.jaw_matrix(tmj["center"], frame, dofs, {k: f * v for k, v in values.items()})
            Mt = torch.as_tensor(M, dtype=fa.DT, device=solver.device)
            moved = rest_t @ Mt[:3, :3].T + Mt[:3, 3]
            return torch.where(torch.as_tensor(tissue.jaw, device=solver.device)[:, None], moved, rest_t)
        return at

    minus_of = {n: fa.resolve(table, n).minus for n in names}
    keep = {m for m in minus_of.values() if m}
    solved: dict[str, np.ndarray] = {}
    deltas: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []
    gaps: dict[str, list[float]] = {"eye": [], "lips": []}
    worst = 0.0
    shown: dict[str, np.ndarray] = {}

    def solve(name: str) -> tuple[np.ndarray, dict[str, Any]]:
        shape = fa.resolve(table, name)
        act = fa.activation_field(shape, shape_info, params)
        jaw = jaw_values(shape)
        t0 = time.monotonic()
        x, rep = fa.solve_shape(solver, tissue.fibers[solver_order], act, pinned_at=pinned_for(jaw), blend=blend)
        pen = solver.penetration(x)
        measured = {"penetrationMm": pen}
        for key in shape.closes:
            if key in tissue.closures:
                axis = tissue.R[:, 0]
                measured["lipGapMm" if key == "lips" else f"eyelidGapMm:{key}"] = fa.closure_gap(solver, x, tissue.closures[key], axis)
        rep.update(seconds=round(time.monotonic() - t0, 2), jaw=jaw, active=int((act > 0).sum()), **measured)
        return x.detach().cpu().numpy(), rep

    # the solver may reorder no tets (orient only swaps corners), so the fibres keep the tissue's tet order
    solver_order = np.arange(len(tissue.T))
    for i, name in enumerate(names):
        feed.step("shapes", f"Solving {name}", i, len(names))
        x, rep = solve(name)
        if name in keep:
            solved[name] = x
        D = tissue.deltas(x)
        minus = minus_of[name]
        if minus:
            if minus not in solved:
                solved[minus], _ = solve(minus)
            D = D - tissue.deltas(solved[minus])
        deltas[name] = (D / 1000.0).astype(np.float32)
        V = tissue.body_mm + tissue.deltas(x)
        feed.part("face", f"face:shape:{name}", V, tissue.live_faces, max_faces=LIVE_FACES, replaces="face:",
                  seconds=rep["seconds"])
        if name in PREVIEW:
            shown[name] = V
        numbers = [{"id": "penetrationMm", "on": name, "value": rep["penetrationMm"]}]
        worst = max(worst, rep["penetrationMm"])
        for key, value in list(rep.items()):
            if key.startswith("eyelidGapMm:"):
                numbers.append({"id": "eyelidGapMm", "on": f"{name} {key.split(':')[1]}", "value": value})
                gaps["eye"].append(value)
            elif key == "lipGapMm":
                numbers.append({"id": "lipGapMm", "on": name, "value": value})
                gaps["lips"].append(value)
        feed.measured(numbers)
        feed.log(f"{name}: {rep['iterations']} Newton steps over {rep['steps']} loads, {rep['seconds']:.1f} s, penetration "
                 f"{rep['penetrationMm']:.3f} mm{'' if rep['converged'] else ', not converged'}")
        rows.append({"name": name, **rep})

    feed.step("write", "Writing face.npz and the preview", 0, 1)
    np.savez_compressed(job.output(FACE_NPZ), **deltas)
    eyelid = max(gaps["eye"]) if gaps["eye"] else float("nan")
    lips = max(gaps["lips"]) if gaps["lips"] else float("nan")
    penetration = max(worst, float(made["penetrationMm"]))
    final = [{"id": "penetrationMm", "on": None, "value": penetration}]
    if gaps["eye"]:
        final.append({"id": "eyelidGapMm", "on": None, "value": eyelid})
    else:
        feed.log("no blink was measured: the eyelid gap gate has no number")
    if gaps["lips"]:
        final.append({"id": "lipGapMm", "on": None, "value": lips})
    else:
        feed.log("no closed mouth was measured: the lip gap gate has no number")
    feed.measured(final)

    from anatomy.plan import preview

    pics = [("neutral", tissue.body_mm)] + [(n, shown[n]) for n in PREVIEW if n in shown][:5]
    region = tissue.body_mm[tissue.region]
    cams = [c for c in preview.standard_cameras(region.min(0), region.max(0), PREVIEW_SIZE) if c["label"] == "front"]
    images = [preview.render([(V, tissue.live_faces, (0.86, 0.67, 0.52))], cams, size=PREVIEW_SIZE)[0] for _, V in pics]
    preview.sheet(images, [n for n, _ in pics], columns=len(images)).save(job.output(PREVIEW_PNG))
    feed.picture(PREVIEW_PNG, "view", "front")

    seconds = round(time.monotonic() - started, 2)
    report = {"schema": "aistudio.face-rig/1", "device": str(device), "voxelMm": tissue.h, "vertices": len(tissue.X),
              "tets": len(tissue.T), "fixedPins": int(tissue.fixed.sum()), "jawPins": int(tissue.jaw.sum()),
              "contacts": [{"name": c.name, "points": int(len(c.points)), "faces": int(len(c.triangles))} for c in tissue.contacts],
              "muscles": tissue.names, "mouthEyes": made, "shapes": rows,
              "numbers": {"eyelidGapMm": None if not gaps["eye"] else eyelid, "lipGapMm": None if not gaps["lips"] else lips,
                          "penetrationMm": penetration, "lidClearanceMm": made["lidClearanceMm"]},
              "seconds": seconds}
    job.output(REPORT_JSON).write_text(json.dumps(report, indent=1, default=float))
    feed.flush()
    return {"shapes": names, "eyelidGapMm": None if not gaps["eye"] else round(eyelid, 3),
            "lipGapMm": None if not gaps["lips"] else round(lips, 3), "penetrationMm": round(penetration, 3), "seconds": seconds}
