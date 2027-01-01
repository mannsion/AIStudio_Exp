"""The simulation tet mesh of a grown body (docs/design.md §9, spec/simulation.md §2): every layer tetrahedralized on its own
(fTetWild, `anatomy.ops.cage.tetrahedralize`) and concatenated, so layers share no vertices and slide on one another through
attachments instead of being welded.

Per tet: a layer label (`LABELS`), its material from the spec tables (`MATERIALS`: ρ, E, ν per soft-tissue.md §5 and
pelvis-genitalia.md §3, the midpoint of each sourced range), the muscle it belongs to (name and group, for activation curves),
its fibre direction (muscle tets: the tangent of the nearest strand of that muscle's strand polylines), and its dynamics (ζ and
f from soft-tissue.md §6, UNVERIFIED defaults). Per vertex: the bone it is pinned to (inside or on the bone's field or capsule:
it follows that bone kinematically) or −1.

Attachments join a vertex of one layer to the nearest triangle of another layer's surface (barycentric anchor, rest normal
offset): the skin's inner sheet to the fat (`slide`: stiff along the normal, weak tangentially, the sliding-skin pattern of
simulation.md §2) and the fat's inner sheet to the muscle (`glue`: weak both ways, the "Sumo" pattern). The render mesh is
embedded by barycentric coordinates (`anatomy.tets.embed`).

`tets.npz` holds plain arrays (no pickles): `vertices` f64 (n, 3) metres; `tets` i64 (m, 4) positively oriented; `label` u8 (m,);
`fiber` f64 (m, 3) (zero off muscle); `muscle` i32 (m,) index into `muscleNames`/`muscleGroups` or −1; `tetZeta`, `tetHz` f64
(m,); `pinned` i32 (n,); `boneNames`, `boneParents` i32, `boneHeads` f64 (b, 3) the rotation pivots, `boneDofs` (b,) JSON
{dof: axis} per bone (world axes at rest); `attachVertex` i64 (k,), `attachTri` i64 (k, 3), `attachBary` f64 (k, 3),
`attachOffset` f64 (k,), `attachKind` u8 (k,) index into `ATTACH_KINDS`; `embedTet` i64 (s,), `embedBary` f64 (s, 4).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

LABELS = ("muscle", "fat", "skin", "tendon", "canal")
# label → (density kg/m³, Young's modulus Pa, Poisson's ratio)
MATERIALS: dict[str, tuple[float, float, float]] = {
    "muscle": (1060.0, 30.0e3, 0.49),  # soft-tissue.md §5: ρ 1.06, ν 0.49, passive 10–50 kPa (R): the midpoint
    "fat": (920.0, 32.0e3, 0.49),  # soft-tissue.md §5: ρ 0.92, ν 0.49, 6–58 kPa (F hypodermis): the midpoint
    "skin": (1100.0, 167.5e3, 0.47),  # soft-tissue.md §5: ρ 1.1, ν 0.45–0.49, dermis 49–286 kPa (F): the midpoints
    "tendon": (1100.0, 550.0e6, 0.40),  # soft-tissue.md §5: ρ 1.1, 0.1–1 GPa (R): the midpoint; ν not given, 0.40 UNVERIFIED
    "canal": (1060.0, 15.0e3, 0.30),  # pelvis-genitalia.md §3: wall 0.015 MPa, ν 0.3 (F); ρ not given, muscle's UNVERIFIED
}
# simulation.md §2: muscle is incompressible (a hard volume constraint); the other tissue is compliant from its λ.
INCOMPRESSIBLE = frozenset({"muscle"})
# Maximum edge stretch per label: pelvis-genitalia.md §3 sets the mucosal limit as a dial, default 2.0; the other tissue has
# no sourced limit (simulation.md §6 open item) and is unlimited unless a caller sets one.
STRETCH: dict[str, float] = {"canal": 2.0}
# (ζ, f Hz) per tet: soft-tissue.md §6's thigh/upper-arm/glute rows, UNVERIFIED defaults until region labels arrive.
DYNAMICS = (0.2, 5.0)
ATTACH_KINDS = ("slide", "glue")
# Which layer's inner sheet attaches to which surface, in priority order, and how.
ATTACH_PAIRS = (("skin", "fat", "slide"), ("skin", "muscle", "slide"), ("fat", "muscle", "glue"), ("canal", "muscle", "glue"))
ATTACH_GAP_M = 0.003  # an inner-sheet vertex this close to the partner surface is attached [design value]
PIN_BAND_M = 0.001  # a vertex this far outside a bone (or inside it) is pinned to it (fTetWild's envelope is ~1 mm)
PIN_MIN = 4  # every bone that has a shape holds at least this many vertices (one would let the flesh spin about it)

NPZ_KEYS = ("vertices", "tets", "label", "fiber", "muscle", "muscleNames", "muscleGroups", "tetZeta", "tetHz", "pinned",
            "boneNames", "boneParents", "boneHeads", "boneDofs", "attachVertex", "attachTri", "attachBary", "attachOffset",
            "attachKind", "embedTet", "embedBary")


@dataclass
class TetMesh:
    vertices: np.ndarray
    tets: np.ndarray
    label: np.ndarray
    fiber: np.ndarray
    muscle: np.ndarray
    muscle_names: list[str]
    muscle_groups: list[str]
    tet_zeta: np.ndarray
    tet_hz: np.ndarray
    pinned: np.ndarray
    bone_names: list[str]
    bone_parents: np.ndarray
    bone_heads: np.ndarray
    bone_dofs: list[dict[str, list[float]]]
    attach_vertex: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    attach_tri: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))
    attach_bary: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    attach_offset: np.ndarray = field(default_factory=lambda: np.zeros(0))
    attach_kind: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint8))
    embed_tet: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    embed_bary: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))

    @property
    def labels(self) -> list[str]:
        return [LABELS[int(i)] for i in self.label]


def plain(vertices: np.ndarray, tets: np.ndarray, label: str | Sequence[str] = "fat", *, pinned: np.ndarray | None = None,
          bones: Sequence[Mapping[str, Any]] | None = None, fiber: np.ndarray | None = None,
          muscle: Sequence[str | None] | None = None, groups: Mapping[str, str] | None = None) -> TetMesh:
    """A TetMesh from arrays: one label for every tet or one per tet, pins as bone indices (−1 free), `bones` ({ id, parent?,
    head, dofs? } in the pins' order; one identity `root` when pins are given without bones), fibres (m, 3) and a muscle name
    per tet (None off muscle) with its group by name."""
    vertices = np.asarray(vertices, np.float64)
    tets = orient(vertices, np.asarray(tets, np.int64))
    m = len(tets)
    names = [label] * m if isinstance(label, str) else list(label)
    if len(names) != m or any(n not in LABELS for n in names):
        raise ValueError(f"Every tet needs a label from {', '.join(LABELS)}.")
    pins = np.full(len(vertices), -1, np.int32) if pinned is None else np.asarray(pinned, np.int32)
    bones = list(bones or ([{"id": "root", "head": [0.0, 0.0, 0.0]}] if (pins >= 0).any() else []))
    if pins.max(initial=-1) >= len(bones):
        raise ValueError("A vertex is pinned to a bone that is not in the bone list.")
    tet_muscle = np.full(m, -1, np.int32)
    muscle_names: list[str] = []
    for t, name in enumerate(muscle or [None] * m):
        if name:
            if name not in muscle_names:
                muscle_names.append(name)
            tet_muscle[t] = muscle_names.index(name)
    ids = [str(b["id"]) for b in bones]
    return TetMesh(
        vertices=vertices, tets=tets, label=np.array([LABELS.index(n) for n in names], np.uint8),
        fiber=np.zeros((m, 3)) if fiber is None else _unit(np.asarray(fiber, np.float64).reshape(m, 3)),
        muscle=tet_muscle, muscle_names=muscle_names, muscle_groups=[(groups or {}).get(n, "") for n in muscle_names],
        tet_zeta=np.full(m, DYNAMICS[0]), tet_hz=np.full(m, DYNAMICS[1]), pinned=pins, bone_names=ids,
        bone_parents=np.array([ids.index(b["parent"]) if b.get("parent") in ids else -1 for b in bones], np.int32),
        bone_heads=np.array([b.get("head", [0.0, 0.0, 0.0]) for b in bones], np.float64).reshape(-1, 3),
        bone_dofs=[dict(b.get("dofs") or {}) for b in bones])


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-12, v / np.maximum(n, 1e-30), 0.0)


def signed_volumes(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    v = vertices[tets]
    return np.einsum("ij,ij->i", v[:, 1] - v[:, 0], np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 0])) / 6


def orient(vertices: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Tets reordered so every one has a positive volume (a flat tet is rejected)."""
    tets = np.array(tets, np.int64, copy=True)
    volumes = signed_volumes(vertices, tets)
    if len(tets) and np.abs(volumes).min() <= 1e-18:
        raise ValueError("The tet mesh has a flat tet.")
    flip = volumes < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return tets


def grid_tets(lo: Sequence[float], hi: Sequence[float], cells: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """A box split into cells × 6 tets (Freudenthal: every cube cut along its 000–111 diagonal), positively oriented."""
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    nx, ny, nz = (int(c) for c in cells)
    axes = [np.linspace(lo[a], hi[a], n + 1) for a, n in enumerate((nx, ny, nz))]
    vertices = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    def index(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    i, j, k = (g.reshape(-1) for g in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"))
    tets = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        steps = np.zeros((4, 3), np.int64)
        for s in range(1, 4):
            steps[s] = steps[s - 1]
            steps[s, perm[s - 1]] = 1
        tets.append(np.stack([index(i + d[0], j + d[1], k + d[2]) for d in steps], axis=1))
    return vertices, orient(vertices, np.concatenate(tets))


def boundary_faces(tets: np.ndarray) -> np.ndarray:
    """The faces (f, 3) that belong to one tet only, wound outward (for positively oriented tets)."""
    tets = np.asarray(tets, np.int64)
    if not len(tets):
        return np.zeros((0, 3), np.int64)
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 3, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 1]]])
    _, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[np.sort(first[counts == 1])]


def tet_edges(tets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unique edges (e, 2) of a tet mesh and the map (6·m,) from every tet's edges to them: entry `k·m + t` is tet t's
    k-th edge in the order 01, 02, 03, 12, 13, 23."""
    pairs = np.concatenate([tets[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
    edges, inverse = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    return edges, inverse.reshape(-1)


# --------------------------------------------------------------------------------------------------------- building a body


def fibers_from_strands(centroids: np.ndarray, names: Sequence[str | None],
                        strands: Mapping[str, Sequence[np.ndarray]]) -> np.ndarray:
    """Per tet the unit tangent of the nearest strand segment of its own muscle's strands (any muscle's when its own has none);
    zero for a tet without a muscle name or when no strand exists."""
    from scipy.spatial import cKDTree

    out = np.zeros((len(centroids), 3))

    def segments(lines):
        mids, tangents = [], []
        for line in lines:
            p = np.asarray(line, np.float64).reshape(-1, 3)
            if len(p) < 2:
                continue
            mids.append((p[1:] + p[:-1]) / 2)
            tangents.append(_unit(p[1:] - p[:-1]))
        return (np.concatenate(mids), np.concatenate(tangents)) if mids else (None, None)

    every = segments([line for lines in strands.values() for line in lines])
    if every[0] is None:
        return out
    trees: dict[str | None, tuple[Any, np.ndarray]] = {}
    for name in sorted({n for n in names if n}):
        mids, tangents = segments(strands.get(name, ()))
        trees[name] = (cKDTree(mids), tangents) if mids is not None else (cKDTree(every[0]), every[1])
    for name, (tree, tangents) in trees.items():
        rows = np.array([i for i, n in enumerate(names) if n == name], np.int64)
        _, nearest = tree.query(centroids[rows])
        out[rows] = tangents[nearest]
    return out


def bone_distance(points: np.ndarray, bone: Mapping[str, Any]) -> np.ndarray:
    """Signed distance (metres) from points to a bone: its `node` (a field.Node in millimetres) or its `segment` (head, tail,
    radius in metres); +inf for a bone without a shape."""
    if bone.get("node") is not None:
        import torch

        from anatomy.plan import field

        p = torch.as_tensor(np.asarray(points, np.float64) * 1000.0, dtype=torch.float64)
        return field.evaluate(bone["node"], p, band=50.0).numpy() / 1000.0
    if bone.get("segment") is not None:
        from anatomy.tets import segment_distance

        head, tail, radius = bone["segment"]
        return segment_distance(points, np.asarray(head, np.float64)[None], np.asarray(tail, np.float64)[None])[:, 0] - float(radius)
    return np.full(len(points), np.inf)


def pin_to_bones(vertices: np.ndarray, bones: Sequence[Mapping[str, Any]], band: float = PIN_BAND_M) -> np.ndarray:
    """Per vertex the bone it is inside or on (within `band`), the nearest when several; −1 elsewhere. Every bone with a shape
    holds at least `PIN_MIN` vertices (its nearest free ones)."""
    pinned = np.full(len(vertices), -1, np.int32)
    if not bones:
        return pinned
    distance = np.stack([bone_distance(vertices, b) for b in bones], axis=1)
    nearest = distance.argmin(axis=1)
    pinned[distance.min(axis=1) <= band] = nearest[distance.min(axis=1) <= band]
    for b in range(len(bones)):
        if not np.isfinite(distance[:, b]).any():
            continue
        have = int((pinned == b).sum())
        if have < PIN_MIN:
            free = np.where(pinned < 0, distance[:, b], np.inf)
            order = np.argsort(free, kind="stable")[:PIN_MIN - have]
            pinned[order[np.isfinite(free[order])]] = b
    return pinned


def attachments(vertices: np.ndarray, tets: np.ndarray, label: np.ndarray, gap: float = ATTACH_GAP_M) -> dict[str, np.ndarray]:
    """The inter-layer attachments (`ATTACH_PAIRS`): every vertex of a layer's surface that faces a partner layer's surface
    (its outward normal toward it) within `gap`, anchored at the closest point of that surface's nearest triangle."""
    import trimesh

    taken = np.zeros(len(vertices), bool)
    out = {"vertex": [], "tri": [], "bary": [], "offset": [], "kind": []}
    for outer, inner, kind in ATTACH_PAIRS:
        a, b = label == LABELS.index(outer), label == LABELS.index(inner)
        if not a.any() or not b.any():
            continue
        outer_faces, inner_faces = boundary_faces(tets[a]), boundary_faces(tets[b])
        normals = np.zeros_like(vertices)
        v = vertices[outer_faces]
        np.add.at(normals, outer_faces.reshape(-1), np.repeat(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), 3, axis=0))
        candidates = np.unique(outer_faces.reshape(-1))
        candidates = candidates[~taken[candidates]]
        if not len(candidates):
            continue
        surface = trimesh.Trimesh(vertices=vertices, faces=inner_faces, process=False)
        closest, distance, triangle = trimesh.proximity.closest_point(surface, vertices[candidates])
        facing = np.einsum("ij,ij->i", normals[candidates], closest - vertices[candidates]) >= 0
        keep = (distance <= gap) & (facing | (distance <= 1e-6))
        if not keep.any():
            continue
        rows, tri = candidates[keep], inner_faces[triangle[keep]]
        corners = vertices[tri]
        bary = trimesh.triangles.points_to_barycentric(corners, closest[keep])
        n = _unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
        out["vertex"].append(rows)
        out["tri"].append(tri)
        out["bary"].append(bary)
        out["offset"].append(np.einsum("ij,ij->i", vertices[rows] - closest[keep], n))
        out["kind"].append(np.full(len(rows), ATTACH_KINDS.index(kind), np.uint8))
        taken[rows] = True
    if not out["vertex"]:
        return {"vertex": np.zeros(0, np.int64), "tri": np.zeros((0, 3), np.int64), "bary": np.zeros((0, 3)),
                "offset": np.zeros(0), "kind": np.zeros(0, np.uint8)}
    return {k: np.concatenate(v) for k, v in out.items()}


def tetrahedralize_layers(layers: Sequence[Mapping[str, Any]], *, target_tets: int = 40000,
                          bones: Sequence[Mapping[str, Any]] = (), strands: Mapping[str, Sequence[np.ndarray]] | None = None,
                          groups: Mapping[str, str] | None = None, render: np.ndarray | None = None) -> TetMesh:
    """One TetMesh of the layers: `layers` [{ label, name? (a muscle's id), vertices (metres), faces }], each a closed surface
    soup (a shell is its outer surface plus its inner surface wound inward), tetrahedralized with fTetWild at a tet budget
    shared by volume; `bones` [{ id, parent?, head, dofs?, node | segment }] pin the vertices inside or on them; `strands`
    (muscle → polylines) give muscle fibres; `render` (s, 3) is embedded."""
    from anatomy.ops.cage import edge_length_r, tetrahedralize
    from anatomy.ops.repair import volume as surface_volume

    if not layers:
        raise ValueError("Tetrahedralizing needs at least one layer.")
    sizes = []
    for layer in layers:
        if layer.get("label") not in LABELS:
            raise ValueError(f"A layer's label must be one of {', '.join(LABELS)}, not {layer.get('label')!r}.")
        v, f = np.asarray(layer["vertices"], np.float64), np.asarray(layer["faces"], np.int64)
        solid = surface_volume(v, f)
        if not solid > 0:
            raise ValueError(f"The {layer.get('name') or layer['label']} layer encloses no volume.")
        sizes.append(solid)
    total = float(sum(sizes))
    parts_v, parts_t, labels, names = [], [], [], []
    offset = 0
    for layer, solid in zip(layers, sizes):
        v, f = np.asarray(layer["vertices"], np.float64), np.asarray(layer["faces"], np.int64)
        diagonal = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
        budget = max(200, int(round(target_tets * solid / total)))
        tv, tt = tetrahedralize(v, f, edge_length_r(solid, diagonal, budget))
        tt = orient(tv, tt)
        parts_v.append(tv)
        parts_t.append(tt + offset)
        labels += [layer["label"]] * len(tt)
        names += [layer.get("name") if layer["label"] == "muscle" else None] * len(tt)
        offset += len(tv)
    vertices, tets = np.concatenate(parts_v), np.concatenate(parts_t)
    centroids = vertices[tets].mean(axis=1)
    fiber = fibers_from_strands(centroids, names, strands or {})
    mesh = plain(vertices, tets, labels, pinned=pin_to_bones(vertices, bones), bones=bones, fiber=fiber, muscle=names,
                 groups=groups)
    link = attachments(vertices, mesh.tets, mesh.label)
    mesh.attach_vertex, mesh.attach_tri, mesh.attach_bary = link["vertex"], link["tri"], link["bary"]
    mesh.attach_offset, mesh.attach_kind = link["offset"], link["kind"]
    if render is not None:
        embed_render(mesh, render)
    return mesh


def embed_render(mesh: TetMesh, render: np.ndarray) -> dict[str, float]:
    """Embeds render vertices (s, 3) in the mesh's rest tets; returns how many fell outside and the farthest snap (metres)."""
    from anatomy.tets import embed

    tet, bary, snapped, moved = embed(np.asarray(render, np.float64), mesh.vertices, mesh.tets)
    mesh.embed_tet, mesh.embed_bary = tet, bary
    return {"outside": int(snapped.sum()), "snapM": float(moved[snapped].max()) if snapped.any() else 0.0}


# ----------------------------------------------------------------------------------------------------------------- tets.npz


def save(path: str | Path, mesh: TetMesh) -> None:
    arrays = {
        "vertices": mesh.vertices, "tets": mesh.tets, "label": mesh.label, "fiber": mesh.fiber, "muscle": mesh.muscle,
        "muscleNames": np.asarray(mesh.muscle_names, dtype=str), "muscleGroups": np.asarray(mesh.muscle_groups, dtype=str),
        "tetZeta": mesh.tet_zeta, "tetHz": mesh.tet_hz, "pinned": mesh.pinned,
        "boneNames": np.asarray(mesh.bone_names, dtype=str), "boneParents": mesh.bone_parents, "boneHeads": mesh.bone_heads,
        "boneDofs": np.asarray([json.dumps(d) for d in mesh.bone_dofs], dtype=str),
        "attachVertex": mesh.attach_vertex, "attachTri": mesh.attach_tri, "attachBary": mesh.attach_bary,
        "attachOffset": mesh.attach_offset, "attachKind": mesh.attach_kind,
        "embedTet": mesh.embed_tet, "embedBary": mesh.embed_bary,
    }
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **{k: np.asarray(v) for k, v in arrays.items()})


def load(path: str | Path) -> TetMesh:
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in NPZ_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"{Path(path).name} is not a simulation tet mesh: it has no {', '.join(missing)}.")
        d = {k: data[k] for k in NPZ_KEYS}
    mesh = TetMesh(
        vertices=d["vertices"].astype(np.float64), tets=d["tets"].astype(np.int64), label=d["label"].astype(np.uint8),
        fiber=d["fiber"].astype(np.float64), muscle=d["muscle"].astype(np.int32),
        muscle_names=[str(s) for s in d["muscleNames"]], muscle_groups=[str(s) for s in d["muscleGroups"]],
        tet_zeta=d["tetZeta"].astype(np.float64), tet_hz=d["tetHz"].astype(np.float64), pinned=d["pinned"].astype(np.int32),
        bone_names=[str(s) for s in d["boneNames"]], bone_parents=d["boneParents"].astype(np.int32),
        bone_heads=d["boneHeads"].astype(np.float64).reshape(-1, 3), bone_dofs=[json.loads(str(s)) for s in d["boneDofs"]],
        attach_vertex=d["attachVertex"].astype(np.int64), attach_tri=d["attachTri"].astype(np.int64).reshape(-1, 3),
        attach_bary=d["attachBary"].astype(np.float64).reshape(-1, 3), attach_offset=d["attachOffset"].astype(np.float64),
        attach_kind=d["attachKind"].astype(np.uint8), embed_tet=d["embedTet"].astype(np.int64),
        embed_bary=d["embedBary"].astype(np.float64).reshape(-1, 4))
    n, m = len(mesh.vertices), len(mesh.tets)
    if len(mesh.pinned) != n or len(mesh.label) != m or len(mesh.fiber) != m or len(mesh.muscle) != m:
        raise ValueError(f"{Path(path).name}: the per-vertex and per-tet arrays do not match its vertices and tets.")
    if m and (mesh.tets.min() < 0 or mesh.tets.max() >= n):
        raise ValueError(f"{Path(path).name}: a tet points at a vertex that does not exist.")
    if mesh.pinned.max(initial=-1) >= len(mesh.bone_names):
        raise ValueError(f"{Path(path).name}: a vertex is pinned to a bone that is not in its bone list.")
    if len(mesh.label) and int(mesh.label.max()) >= len(LABELS):
        raise ValueError(f"{Path(path).name}: a tet has an unknown label.")
    return mesh
