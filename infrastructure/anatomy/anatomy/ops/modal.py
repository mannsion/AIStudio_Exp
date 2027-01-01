"""Jiggle (3d-implementation.md §13.4 step 5, §13.5): modal analysis of the passive flesh at rest. The first `count` eigenpairs
of K x = ω² M x, K the cage's rest stiffness over the free vertices (the pinned ones removed, the matrix `anatomy.flesh`
factors) and M the lumped mass, by shift-invert Lanczos about 0 (scipy `eigsh`, the factor reused as the inverse). Per soft
region the lowest 3 modes that live there, each with its frequency, its Rayleigh damping ratio (flesh.RAYLEIGH_ALPHA/BETA)
and its amplitude: the mode's static response to gravity (participation φᵀf / ω², φ mass-normalised), its largest
displacement over the region, over the local radius (the farthest cage vertex from the peak vertex's nearest bone) [I]. A
non-positive eigenvalue is an unstable mode: counted, never exported.

A mode lives in a region when at least half its kinetic energy (Σ m|φ|²) sits on the region's vertices; a region with fewer
than 3 such modes takes the next by share. Input `cage.npz` (anatomy/tets.py). Params: `regions` (names: `fat`, `muscle` or
`deep` select that tissue; a bone id selects the soft tets nearest that bone; default fat and muscle), `count` (12),
`stiffness` ({ fat?, muscle?, deep? } Young's modulus scales). Result: { frequencies (Hz, ascending), regions: [{ region,
modes: [{ hz, damping, amplitude, share }] }], unstable, factorMs, solveMs }.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from anatomy import flesh
from anatomy.job import Job
from anatomy.tets import REGIONS, load_cage, segment_distance

OP = "modal"

INPUT = "cage.npz"
COUNT = 12
PER_REGION = 3
SHARE = 0.5


def eigenpairs(solver: flesh.FleshSolver, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The `count` lowest eigenvalues ω² (ascending) and mass-normalised mode shapes (count, n, 3), zero on pinned vertices."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import LinearOperator, eigsh

    dofs = len(solver.free_dofs)
    if dofs == 0:
        raise ValueError("Every cage vertex is pinned; nothing can move.")
    mass = np.repeat(solver.nodal_mass[solver.free], 3)
    mass = np.maximum(mass, 1e-12 * max(float(mass.mean()), 1e-300))
    count = min(count, dofs)
    if count >= dofs - 1:
        from scipy.linalg import eigh

        values, vectors = eigh(solver.stiffness.toarray(), np.diag(mass))
        values, vectors = values[:count], vectors[:, :count]
    else:
        inverse = LinearOperator((dofs, dofs), matvec=lambda v: solver.factor(np.asarray(v, np.float64).ravel()),
                                 dtype=np.float64)
        values, vectors = eigsh(solver.stiffness, k=count, M=diags(mass), sigma=0.0, which="LM", OPinv=inverse)
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    vectors = vectors / np.sqrt(np.einsum("dk,d,dk->k", vectors, mass, vectors))[None, :]
    shapes = np.zeros((len(values), len(solver.rest), 3))
    shapes[:, solver.free] = vectors.T.reshape(len(values), -1, 3)
    return values, shapes


def region_masks(names: list[str], regions: np.ndarray, tet_bone: np.ndarray, bone_ids: list[str]) -> list[np.ndarray]:
    """A tet mask per region name: a tissue region, or the soft tets nearest a bone."""
    masks = []
    for name in names:
        if name in REGIONS:
            masks.append(regions == REGIONS.index(name))
        elif name in bone_ids:
            masks.append((regions != REGIONS.index("deep")) & (tet_bone == bone_ids.index(name)))
        else:
            raise ValueError(f"{name!r} is neither a tissue region (fat, muscle, deep) nor a bone of the cage.")
    return masks


def run(job: Job) -> dict[str, Any]:
    params = job.params or {}
    count = int(params.get("count", COUNT))
    if count < 1:
        raise ValueError("count must be at least 1.")
    names = params.get("regions") or ["fat", "muscle"]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("regions must be a list of names.")

    cage = load_cage(job.input(INPUT))
    vertices = np.asarray(cage["vertices"], np.float64)
    tets = np.asarray(cage["tets"], np.int64)
    regions = np.asarray(cage["tetRegion"], np.int64)
    bone_ids = [str(b) for b in np.asarray(cage["boneIds"]).tolist()]
    masks = region_masks(names, regions, np.asarray(cage["tetBone"], np.int64), bone_ids)
    capsules = np.asarray(cage["boneCapsules"], np.float64).reshape(-1, 7)
    young, density = flesh.tet_materials(regions)
    young = flesh.scale_stiffness(young, regions, params.get("stiffness"))

    job.progress("factor", 0, 2)
    solver = flesh.FleshSolver(vertices, tets, np.asarray(cage["pinnedBone"]) >= 0, young, density, gravity=flesh.GRAVITY)
    job.progress("eigen", 1, 2)
    started = time.perf_counter()
    values, shapes = eigenpairs(solver, count)
    solve_ms = (time.perf_counter() - started) * 1000

    stable = values > 0
    omega = np.sqrt(np.where(stable, values, 0.0))
    hz = omega / (2 * np.pi)
    mass = solver.nodal_mass
    energy = np.einsum("i,kia->ki", mass, shapes ** 2)  # (modes, n) kinetic energy per vertex
    force = solver.forces
    participation = np.where(stable, np.einsum("kia,ia->k", shapes, force) / np.where(stable, values, 1.0), 0.0)
    nearest = segment_distance(vertices, capsules[:, :3], capsules[:, 3:6])
    vertex_bone = nearest.argmin(axis=1)
    reach = np.array([nearest[vertex_bone == b, b].max(initial=0.0) for b in range(len(capsules))])

    out = []
    for name, mask in zip(names, masks):
        nodes = np.zeros(len(vertices), bool)
        nodes[tets[mask].ravel()] = True
        share = energy[:, nodes].sum(axis=1) / np.maximum(energy.sum(axis=1), 1e-300)
        candidates = np.flatnonzero(stable)
        chosen = [int(i) for i in candidates if share[i] >= SHARE][:PER_REGION]
        if len(chosen) < PER_REGION:
            rest = [int(i) for i in candidates[np.argsort(-share[candidates], kind="stable")] if int(i) not in chosen]
            chosen += rest[:PER_REGION - len(chosen)]
        modes = []
        for i in sorted(chosen):
            if not nodes.any():
                break
            displacement = np.linalg.norm(participation[i] * shapes[i], axis=1)
            displacement[~nodes] = 0.0
            peak = int(displacement.argmax())
            radius = float(reach[vertex_bone[peak]]) if len(capsules) else 0.0
            modes.append({
                "hz": float(hz[i]),
                "damping": float(flesh.damping_ratio(omega[i])),
                "amplitude": float(displacement[peak] / radius) if radius > 0 else None,
                "share": float(share[i]),
            })
        out.append({"region": name, "modes": modes})
    job.progress("done", 2, 2)
    return {
        "frequencies": [float(f) for f in hz],
        "regions": out,
        "unstable": int((~stable).sum()),
        "factorMs": solver.factor_ms,
        "solveMs": solve_ms,
    }
