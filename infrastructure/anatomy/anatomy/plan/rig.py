"""The rig of a body plan: its deform skeleton, the skin weights of the species canonical mesh and the joint limits (docs/design.md
§6 step 10, spec/geometry.md §7).

Deform skeleton (`deform_skeleton`): every joint of the plan's tree that moves (not `type: "fixed"`, with DOFs) and is not
collapsed by the plan's `rig` record, plus the root bone (named by its id). A bone on a fixed or collapsed joint merges into its
parent's deform group: carpals into the hand, the skull's bones into the skull, sternum and ribs (costovertebral joints
collapsed) into the thoracic segments. Groups are listed parents first.

The `rig` record (`rig/<name>.json`, kind `aistudio.bodyplan.rig/1`; the first record by id is the plan's rig):
- `collapse`: fnmatch patterns over joint base ids whose DOFs the skin does not follow (patellofemoral, the midfoot, CMC2–5);
- `rings`: joint base ids whose guide rings the canonical mesh keeps as edge loops (anatomy/plan/canonical.py);
- `density`: { point (a seam point, anatomy/plan/uv.py), radius mm, scale ≥ 1 }[]: the remesh's density boosts;
- `breadth`: { joint base id: resolved name }: the breadth a group's skin scales across its axis with when a body is conformed;
- `tets`: the tet budget of the weight solve (default 40000).

Handles (`segments`): each group's bone segment runs from its joint centre to the mean of its child groups' joint centres; a
leaf ends at the centre of its bones' bounds (20 mm down its local −Y when it has no geometry).

Weights (`weights`): bounded biharmonic weights (anatomy/ops/bbw.py) on the fTetWild cage of the canonical mesh with one hollow
capsule per handle (anatomy/ops/cage.py, run as a sub-job in a temporary folder, metres), carried to the surface by the cage's
embedding; when the cage or the solve fails, heat diffusion weights (Baran & Popović 2007: (−L + A·H) w = A·H·p on the cotangent
Laplacian, H = 1/d² to the nearest handle). The top 4 (glTF JOINTS_0/WEIGHTS_0) per vertex are kept and renormalised (anatomy/tets.py keep_top).
"""
from __future__ import annotations

import fnmatch
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import frames
from .schema import Plan, PlanError
from .skeleton import Skeleton, bone_instance, tree_bones

SLOTS = 4
TETS = 40000
LEAF_MM = 20.0  # length of a handle for a leaf group without geometry
RADIUS_SCALE = 0.25  # the cage's hollow capsule radius as a share of the handle's distance to the skin


@dataclass
class Deform:
    ids: list[str]  # joint instance ids (the root group: the root bone's id); the skin's joint names
    bases: list[str]  # joint base ids (the root: the root bone's base)
    bones: list[str]  # the bone instance whose frame each group follows
    parents: list[int]  # parent group index, -1 for the root
    members: list[list[str]] = field(default_factory=list)  # bone instances merged into each group

    def children(self) -> list[list[int]]:
        kids: list[list[int]] = [[] for _ in self.ids]
        for i, p in enumerate(self.parents):
            if p >= 0:
                kids[p].append(i)
        return kids

    def as_dict(self) -> dict[str, Any]:
        return {"ids": self.ids, "bases": self.bases, "bones": self.bones, "parents": self.parents, "members": self.members}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Deform":
        return cls(ids=list(d["ids"]), bases=list(d["bases"]), bones=list(d["bones"]), parents=[int(x) for x in d["parents"]],
                   members=[list(m) for m in d.get("members", [])])


def record(plan: Plan) -> dict[str, Any]:
    """The plan's rig record (the first by id), or {} when the plan has none."""
    recs = plan.kind("rig")
    return recs[sorted(recs)[0]] if recs else {}


def _moves(joint: dict[str, Any], collapse: list[str]) -> bool:
    if joint.get("type") == "fixed" or not joint.get("dofs"):
        return False
    return not any(fnmatch.fnmatchcase(joint["base"], pat) for pat in collapse)


def deform_skeleton(plan: Plan) -> Deform:
    """The deform groups of a plan, parents first (breadth-first from the root, children by bone instance id)."""
    rec = record(plan)
    collapse = list(rec.get("collapse", []))
    bones = tree_bones(plan)
    roots = [b for b, r in bones.items() if r.get("frame") == "root"]
    if len(roots) != 1:
        raise PlanError(f"A plan has exactly one root bone (frame 'root'); found {roots}.")
    root = roots[0]
    carried: dict[str, str] = {}
    parent_of: dict[str, str] = {}
    for jid, j in plan.joints.items():
        child = bone_instance(plan, j["child"], j.get("side"))
        carried[child] = jid
        parent_of[child] = bone_instance(plan, j["parent"], j.get("side"))
    kids: dict[str, list[str]] = {}
    for child, parent in parent_of.items():
        kids.setdefault(parent, []).append(child)
    out = Deform(ids=[root], bases=[plan.get("bones", root)["base"]], bones=[root], parents=[-1], members=[[root]])
    group = {root: 0}
    frontier = [root]
    while frontier:
        nxt = []
        for parent in frontier:
            for child in sorted(kids.get(parent, [])):
                if child in group or child not in bones:
                    continue
                jid = carried[child]
                joint = plan.joints[jid]
                if _moves(joint, collapse):
                    group[child] = len(out.ids)
                    out.ids.append(jid)
                    out.bases.append(joint["base"])
                    out.bones.append(child)
                    out.parents.append(group[parent])
                    out.members.append([child])
                else:
                    group[child] = group[parent]
                    out.members[group[parent]].append(child)
                nxt.append(child)
        frontier = nxt
    return out


def bind_frames(deform: Deform, skel: Skeleton, posed: bool = True) -> torch.Tensor:
    """Each group's world frame (j, 4, 4) in mm: the bind of the skin built in that skeleton's pose."""
    src = skel.bones if posed else skel.rest
    return torch.stack([src[b].to(frames.DTYPE) for b in deform.bones])


def segments(deform: Deform, skel: Skeleton, bones: dict[str, Any] | None = None, posed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Each group's handle segment: heads (j, 3) and tails (j, 3), mm, world."""
    M = bind_frames(deform, skel, posed)
    heads = M[:, :3, 3]
    tails = []
    for j, kids in enumerate(deform.children()):
        if kids:
            tails.append(heads[kids].mean(0))
            continue
        tail = None
        boxes = [bones[b].world.bounds() for b in deform.members[j] if bones and b in bones]
        if boxes:
            lo = torch.stack([b[0] for b in boxes]).min(0).values
            hi = torch.stack([b[1] for b in boxes]).max(0).values
            centre = (0.5 * (lo + hi)).to(heads.dtype).to(heads.device)
            if float((centre - heads[j]).norm()) > 2.0:
                tail = centre
        if tail is None:
            tail = heads[j] - LEAF_MM * M[j, :3, 1]
        tails.append(tail)
    return heads, torch.stack(tails)


def segment_radii(V: np.ndarray, heads: np.ndarray, tails: np.ndarray, samples: int = 9) -> np.ndarray:
    """Per handle the smallest distance from points along it to the skin's vertices (mm, at least 1)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(V)
    t = np.linspace(0.0, 1.0, samples)
    pts = heads[:, None, :] + t[None, :, None] * (tails - heads)[:, None, :]
    d = tree.query(pts.reshape(-1, 3))[0].reshape(len(heads), samples)
    return np.maximum(d.min(axis=1), 1.0)


# ---------------------------------------------------------------------------------------------------------------- weights


def bbw_weights(V: np.ndarray, F: np.ndarray, deform: Deform, heads: np.ndarray, tails: np.ndarray, tets: int) -> np.ndarray:
    """Dense BBW weights (n, j) on the cage of the mesh (mm in, metres inside the cage op)."""
    from anatomy.job import Job
    from anatomy.mesh import save_glb
    from anatomy.ops import bbw, cage
    from anatomy.tets import load_cage

    radii = segment_radii(V, heads, tails)
    bones = [{"id": deform.ids[j], "parent": deform.ids[p] if p >= 0 else None, "head": (heads[j] / 1000).tolist(),
              "tail": (tails[j] / 1000).tolist(), "radius": float(radii[j]) / 1000} for j, p in enumerate(deform.parents)]
    band = max(0.0005, RADIUS_SCALE * float(radii.min()) / 1000)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        save_glb(folder / "surface.glb", V / 1000, F)
        job = Job("rig-cage", "cage", {"bones": bones, "targetTets": int(tets), "deepBandM": band, "boneRadiusScale": RADIUS_SCALE},
                  ["surface.glb"], folder)
        cage.run(job)
        c = load_cage(folder / "cage.npz")
    if len(c["embedTet"]) != len(V):
        raise RuntimeError(f"The cage embeds {len(c['embedTet'])} vertices, not {len(V)}.")
    w = bbw.cage_weights(c["vertices"], c["tets"], c["pinnedBone"], len(deform.ids))
    corners = c["tets"][c["embedTet"]]
    return np.einsum("nk,nkb->nb", c["embedBary"], w[corners])


def cotangent(V: np.ndarray, F: np.ndarray):
    """The cotangent Laplacian (n, n; off-diagonal ½(cot α + cot β), rows summing to zero) and the barycentric vertex areas."""
    import scipy.sparse as sp

    n = len(V)
    rows, cols, vals = [], [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        a, b, c = F[:, i], F[:, j], F[:, k]
        u, v = V[a] - V[c], V[b] - V[c]
        cot = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12)
        rows += [a, b]
        cols += [b, a]
        vals += [0.5 * cot, 0.5 * cot]
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    L = W - sp.diags(np.asarray(W.sum(axis=1)).reshape(-1))
    area = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1) / 2
    A = np.bincount(F.reshape(-1), weights=np.repeat(area / 3, 3), minlength=n)
    return L, A


def heat_weights(V: np.ndarray, F: np.ndarray, heads: np.ndarray, tails: np.ndarray) -> np.ndarray:
    """Dense heat diffusion weights (n, j): each handle's heat from the vertices nearest it, H = 1/d²."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import factorized

    from anatomy.tets import segment_distance

    L, A = cotangent(V, F)
    D = segment_distance(V, heads, tails)
    near = D.argmin(axis=1)
    h = 1.0 / np.maximum(D[np.arange(len(V)), near], 1e-3) ** 2
    solve = factorized((-L + sp.diags(A * h)).tocsc())
    W = np.zeros((len(V), len(heads)))
    for k in range(len(heads)):
        rhs = A * h * (near == k)
        if rhs.any():
            W[:, k] = solve(rhs)
    return W


def weights(V: np.ndarray, F: np.ndarray, deform: Deform, heads: np.ndarray, tails: np.ndarray, *, slots: int = SLOTS,
            tets: int = TETS) -> tuple[np.ndarray, np.ndarray, str, str | None]:
    """Skin weights of a closed mesh (mm): joints (n, slots) int64 indexing the deform groups, weights (n, slots) float64 rows
    summing to 1, the method ('bbw' | 'heat') and why BBW was not used (None when it was)."""
    from anatomy.tets import keep_top

    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    heads, tails = np.asarray(heads, np.float64), np.asarray(tails, np.float64)
    if len(deform.ids) == 1:
        return np.zeros((len(V), slots), np.int64), np.pad(np.ones((len(V), 1)), ((0, 0), (0, slots - 1))), "bbw", None
    why = None
    try:
        W = bbw_weights(V, F, deform, heads, tails, tets)
        if not np.isfinite(W).all() or (W.sum(axis=1) <= 0).any():
            raise RuntimeError("BBW left vertices without weight.")
        method = "bbw"
    except Exception as exc:  # noqa: BLE001 - a failed cage or solve falls back to heat weights, reported
        why = str(exc) or exc.__class__.__name__
        W = heat_weights(V, F, heads, tails)
        method = "heat"
    joints, w = keep_top(W, slots)
    w = w.astype(np.float64)
    w /= w.sum(axis=1, keepdims=True)
    return joints.astype(np.int64), w, method, why


# ---------------------------------------------------------------------------------------------------------------- limits


def joint_limits(plan: Plan, res: Any, deform: Deform) -> dict[str, dict[str, list[float]]]:
    """{joint id: {dof: [lo, hi]}} for every deform joint, from each DOF's `norm` for the body's sex (its `trained` range
    when the body's flexibility class is not average and the DOF has one). The root has none."""
    sex = getattr(res, "sex", "F")
    cls = (getattr(res, "dials", None) or {}).get("flexibility", "average")
    out: dict[str, dict[str, list[float]]] = {}
    for jid in deform.ids[1:]:
        dofs = {}
        for dof in plan.joints[jid].get("dofs", []):
            table = dof.get("trained") if cls != "average" and dof.get("trained") else dof.get("norm")
            if not isinstance(table, dict):
                continue
            pair = table.get(sex) or table.get("both")
            if pair and len(pair) == 2:
                dofs[dof["name"]] = [float(pair[0]), float(pair[1])]
        out[jid] = dofs
    return out
