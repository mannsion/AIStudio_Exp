"""Flesh controls (the `flesh` dials, plans/human/dials/flesh.json): how the body's soft tissue moves, region by region.

Every tet takes the region of its nearest body.glb vertex (`regions.npz`: `labels` int16 per vertex, `names`). A region is soft
when a dial names it (`SOFT`) and firm otherwise (hands, feet, head, shins…). The dials become physical parameters:

- Stiffness. A region's softness s = clip(dial, 0, 1) sets the Young's modulus of its fat on a log scale from `E_FIRM`
  (s = 0: firm fat, the stiff end of the measured range, which the solver still converges on) to `E_SOFT` (s = 1); its muscle takes the square root of that factor
  (muscle stays stiffer than the fat around it). Literature: breast fat and glandular tissue 1–4 kPa at small strain
  (Samani et al. 2003, Wellman 1999; they stiffen to 10–60 kPa under larger strain), subcutaneous fat 3–32 kPa (Comley & Fleck
  2010), dermis 49–286 kPa (Annaidh et al. 2012, the plan's soft-tissue.md §5). `E_SOFT`, `E_FIRM` and the log scale between
  them are design values, UNVERIFIED.
- Skin. `skin_elasticity` e takes the skin layer's modulus from 286 kPa (e = 0) to 49 kPa (e = 1), the dermis range, on a log
  scale, and its edge-stretch limit from 1.15 to 1.5 (skin tolerates 30–60 % before it stiffens, Annaidh et al. 2012; the limit
  is a UNVERIFIED design value).
- Damping. A soft region's damping ratio is ζ = 0.05 + 0.6 × its damping dial (the breast and areola use `breast_damping`, the
  other soft regions `buttock_damping`; adipose tissue measures ζ 0.1–0.5, soft-tissue.md §6, UNVERIFIED); every tet's ratio is
  divided by `settle`, so a longer settle rings longer. Firm tissue keeps the mesh's own ratio.
- Mass. `breast_mass` multiplies the density of the breast, areola and nipple.
- Sag. Gravity on a soft region is multiplied by 0.4 + 2 × `sag` (the default 0.3 gives 1.0).
- Jiggle. `jiggle` scales how far the simulated flesh strays from where its bones carry it (`bake.simulate`): 0 moves with the
  bones, 1 is the solve as it is, 2 doubles every secondary motion. It never changes a material, so a stiff solve never has to
  converge on a stiffness it cannot.

`softness.bin` (little-endian float32, one per body.glb vertex) is the softness the viewer's live preview uses: region softness
× jiggle (clipped to 1), smoothed over the mesh `SMOOTH_PASSES` times.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

# dial id → default is the dial file's; these are the ids the bake reads
DIAL_IDS = ("breast_softness", "breast_damping", "breast_mass", "buttock_softness", "buttock_damping", "belly_softness",
            "thigh_softness", "arm_softness", "skin_elasticity", "jiggle", "sag", "settle", "tone")
# soft region → (softness dial, damping dial)
SOFT: dict[str, tuple[str, str]] = {
    "breast": ("breast_softness", "breast_damping"), "areola": ("breast_softness", "breast_damping"),
    "nipple": ("breast_softness", "breast_damping"),
    "buttock": ("buttock_softness", "buttock_damping"),
    "belly": ("belly_softness", "buttock_damping"), "navel": ("belly_softness", "buttock_damping"),
    "pubis": ("belly_softness", "buttock_damping"),
    "thigh": ("thigh_softness", "buttock_damping"), "inner_thigh": ("thigh_softness", "buttock_damping"),
    "upper_arm": ("arm_softness", "buttock_damping"),
}
BREAST = frozenset({"breast", "areola", "nipple"})
E_FIRM = 60.0e3  # Pa: fat at the stiff end of its measured range under strain (Samani 2003: 10–60 kPa) [UNVERIFIED]
E_SOFT = 2.0e3  # Pa: breast tissue at small strain (Samani 2003, Wellman 1999)
SKIN_E = (286.0e3, 49.0e3)  # Pa: dermis, e = 0 and e = 1 (Annaidh 2012; soft-tissue.md §5)
SKIN_STRETCH = (1.15, 1.5)  # edge stretch limit, e = 0 and e = 1 [design values, UNVERIFIED]
ZETA_BASE, ZETA_SPAN = 0.05, 0.6  # [design values, UNVERIFIED]
SAG_BASE, SAG_SPAN = 0.4, 2.0
SMOOTH_PASSES = 4
SETTLE_MM = 1.0


def read_dials(resolved: Any) -> dict[str, float]:
    """The flesh dials and `tone` from a `plan.resolve.Resolved`."""
    return {name: float(resolved[f"dial.{name}"]) for name in DIAL_IDS}


def _check(dials: Mapping[str, float]) -> None:
    missing = [name for name in DIAL_IDS if name not in dials]
    if missing:
        raise ValueError(f"The flesh dials lack {', '.join(missing)}.")
    if not float(dials["settle"]) > 0:
        raise ValueError("settle must be positive.")


def softness(dials: Mapping[str, float], jiggle: bool = True) -> dict[str, float]:
    """Soft region → its softness in [0, 1]: its dial, × `jiggle` for the viewer's preview (not for the materials)."""
    _check(dials)
    scale = float(dials["jiggle"]) if jiggle else 1.0
    return {region: float(np.clip(dials[dial] * scale, 0.0, 1.0)) for region, (dial, _) in SOFT.items()}


def fat_modulus(s: np.ndarray | float) -> np.ndarray:
    """Young's modulus (Pa) of fat at softness s: log-linear from E_FIRM (0) to E_SOFT (1)."""
    return E_FIRM * (E_SOFT / E_FIRM) ** np.asarray(s, np.float64)


def skin_modulus(elasticity: float) -> float:
    return SKIN_E[0] * (SKIN_E[1] / SKIN_E[0]) ** float(np.clip(elasticity, 0.0, 1.0))


def stretch(dials: Mapping[str, float]) -> dict[str, float]:
    """The strain limits `xpbd.Solver` takes: the skin's, from `skin_elasticity`."""
    _check(dials)
    e = float(np.clip(dials["skin_elasticity"], 0.0, 1.0))
    return {"skin": SKIN_STRETCH[0] + (SKIN_STRETCH[1] - SKIN_STRETCH[0]) * e}


def tet_regions(centroids: np.ndarray, positions: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The region label (int) of each point: that of the nearest body vertex."""
    from scipy.spatial import cKDTree

    if len(positions) != len(labels):
        raise ValueError("The regions need one label per body vertex.")
    _, nearest = cKDTree(positions).query(centroids)
    return np.asarray(labels)[nearest]


def tissue(mesh: Any, positions: np.ndarray, labels: np.ndarray, names: Sequence[str], dials: Mapping[str, float]
           ) -> dict[str, np.ndarray]:
    """The arrays `xpbd.Solver(tissue=…)` takes (rho, young, zeta per tet; gravity per vertex) for the dials. `positions` and
    `labels` are the body.glb vertices and their region labels."""
    from anatomy.plan.sim import tets as simtets, xpbd

    _check(dials)
    names = [str(n) for n in names]
    tet_region = tet_regions(mesh.vertices[mesh.tets].mean(axis=1), positions, labels)
    region = np.array([names[int(i)] if 0 <= int(i) < len(names) else "" for i in tet_region])
    s = np.zeros(len(mesh.tets))
    zeta_dial = np.full(len(mesh.tets), np.nan)
    soft = np.zeros(len(mesh.tets), bool)
    mass = np.ones(len(mesh.tets))
    level = softness(dials, jiggle=False)
    for name, (_, damping) in SOFT.items():
        hit = region == name
        s[hit] = level[name]
        zeta_dial[hit] = dials[damping]
        soft |= hit
        if name in BREAST:
            mass[hit] = float(dials["breast_mass"])
    rho, young, _ = xpbd.tet_materials(mesh)
    label = np.asarray(mesh.labels)
    factor = (E_SOFT / E_FIRM) ** s
    young = young.copy()
    fat, muscle, skin = label == "fat", label == "muscle", label == "skin"
    young[fat] = E_FIRM * factor[fat]
    young[muscle] = young[muscle] * np.sqrt(factor[muscle])
    young[skin] = skin_modulus(dials["skin_elasticity"])
    zeta = np.where(soft, ZETA_BASE + ZETA_SPAN * np.nan_to_num(zeta_dial), mesh.tet_zeta) / float(dials["settle"])
    pull = np.where(soft, SAG_BASE + SAG_SPAN * float(dials["sag"]), 1.0)
    total, count = np.zeros(len(mesh.vertices)), np.zeros(len(mesh.vertices))
    np.add.at(total, mesh.tets.reshape(-1), np.repeat(pull, 4))
    np.add.at(count, mesh.tets.reshape(-1), 1.0)
    return {"rho": rho * mass, "young": young, "zeta": zeta, "gravity": total / np.maximum(count, 1.0)}


def vertex_softness(labels: np.ndarray, names: Sequence[str], faces: np.ndarray, dials: Mapping[str, float]) -> np.ndarray:
    """Softness per body.glb vertex in [0, 1]: its region's softness, smoothed `SMOOTH_PASSES` times over the mesh."""
    import scipy.sparse as sparse

    level = softness(dials)
    table = np.array([level.get(str(n), 0.0) for n in names] + [0.0])
    labels = np.asarray(labels).astype(np.int64)
    s = table[np.where((labels >= 0) & (labels < len(names)), labels, len(names))]
    n = len(s)
    f = np.asarray(faces, np.int64).reshape(-1, 3)
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    adjacency = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    adjacency.data[:] = 1.0
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    for _ in range(SMOOTH_PASSES):
        s = (s + adjacency @ s) / (1.0 + degree)
    return np.clip(s, 0.0, 1.0).astype("<f4")


def soft_vertices(labels: np.ndarray, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """The vertices in a soft region (indices) and each one's soft region name index into `sorted(SOFT)`."""
    order = sorted(SOFT)
    code = np.full(len(labels), -1, np.int64)
    for k, name in enumerate(order):
        if name in names:
            code[np.asarray(labels) == list(names).index(name)] = k
    index = np.flatnonzero(code >= 0)
    return index, code[index]


def motion_end(state: Mapping[str, Any]) -> float | None:
    """When the state's motion stops (its last pose or activation key), None for a state that repeats or never moves."""
    if state.get("period"):
        return None
    times = [float(f["t"]) for f in state.get("pose") or []]
    times += [float(k[0]) for keys in (state.get("activation") or {}).values() for k in keys]
    return max(times) if times else None


def region_report(disp: np.ndarray, code: np.ndarray, fps: float, end: float | None, threshold: float = SETTLE_MM
                  ) -> dict[str, dict[str, Any]]:
    """Per soft region of the vertices `disp` (F, k, 3) mm describes (their `code` from `soft_vertices`): the peak
    displacement from rest in mm and, when the motion ends at `end` seconds, the seconds after it until every vertex stays
    within `threshold` mm of where it ends up (the time left in the state with `settled` false when it never does)."""
    order = sorted(SOFT)
    out: dict[str, dict[str, Any]] = {}
    frames = len(disp)
    for k, name in enumerate(order):
        pick = code == k
        if not pick.any() or not frames:
            continue
        d = disp[:, pick]
        entry: dict[str, Any] = {"peakMm": float(np.linalg.norm(d, axis=2).max()), "settleSeconds": None, "settled": None}
        if end is not None:
            first = int(math.ceil(end * fps - 1e-9))
            if first < frames:
                off = np.linalg.norm(d - d[-1][None], axis=2).max(axis=1)
                bad = np.flatnonzero(off[first:] >= threshold)
                last = int(bad[-1]) + 1 if len(bad) else 0
                entry["settled"] = last < frames - first
                entry["settleSeconds"] = float(last / fps)
        out[name] = entry
    return out
