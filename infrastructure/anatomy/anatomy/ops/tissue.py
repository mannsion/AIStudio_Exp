"""Active tissue (3d-implementation.md §13.2–13.5, S12): per joint, the flesh solve over 7 angles × its activation states, the
surface displacements reduced to PCA modes, and the gate numbers measured on the embedded surface.

Per joint (`id` names the bone that turns there; its parent bone is the other segment): the joint's muscle tets (muscle region,
nearest bone one of its two segments) are split into compartments by the side they sit on around their bone: a hinge's two by
the hinge plane (flexor, the side the joint closes toward, then extensor), a ball joint's four by its two swing axes (+, − of
the first, then of the second). The subdomain is the two segments' tets plus a margin; its border with the rest of the cage
and the cage's own pins follow their bone, and it is factored once (`anatomy.flesh`). The grid: `angles` angles over `range`
(degrees about the hinge axis, or the first swing axis) × (rest, then each compartment alone at 0.5 and 1); each activated
state starts from the one before at the same angle. Fibres run along the nearest bone (`fibre: axis`). Cage vertices outside
the subdomain move rigidly with their nearest bone.

Measured per joint, each activated state against the rest state at the same angle (Δ = surface difference, n = the rest
state's outward normals): bulge.active, the smallest mean Δ·n over an active compartment's belly (its side, 20–80% along
either segment, outside the joint zone); bulge.inside, the largest mean Δ·n over the joint zone (within 15% of the shorter
segment of the joint) on the active side (null when no surface is there); monotonicSignChanges, sign changes of
d(bulge)/da over a = 0, 0.5, 1 summed over angles and compartments; relaxedFlexed, the mean |Δ| over the active belly at
a = 1, averaged over angles and compartments; volumeRatio, the region volume ratio (Σ V·J / Σ V per region of the subdomain)
over every state.

Inputs `cage.npz` (anatomy/tets.py) and `surface.glb` (the rest surface the cage embeds, vertices in order). Params: `bones`
({ id, parent, head, tail, radius }[], the order pinnedBone indexes), `joints` ({ id, kind: 'hinge' | 'swing-twist', axis?,
swingAxes?, range: [lo, hi] degrees, compartments: 2 | 4 }[]), `angles` (7), `stiffness` ({ fat?, muscle?, deep? } Young's
modulus scales), `fatFraction` (the DNA's bwi as a fraction: the soft tets nearest the skin become fat until that shell is 80%
of it by body volume [I]; without it the cage's labels stand), `sigmaMaxPa` (0.3 MPa), `iterations` (L-BFGS cap per state, 300).

Writes per joint `<id>.modes.f32` (k × vertices × 3), `<id>.mean.f32` (vertices × 3) and `<id>.coeff.f32` (states × k), float32
little-endian: state s's surface = rest + mean + coeff[s] · modes, the states in grid order (per angle: rest, compartment 0 at
0.5, 1, compartment 1 at 0.5, 1, …). Result: { joints: [{ id, states, k, variance, volumeRatio: { min, max }, bulge: { active,
inside }, monotonicSignChanges, relaxedFlexed }], regions: { fat | muscle | deep: { tets, volumeM3, share, volumeRatio } },
segments: { [boneId]: { mass, centre, inertia } }, factorMs, solveMs }. A segment is a bone's tets (the cage's tetBone) at their
region densities (fat 900, muscle 1060, deep 1100 kg/m³) and its capsule at 1500 kg/m³: mass kg, centre m, inertia about the
centre kg·m² (3×3 row-major, world axes); the colliders and motion stages read it.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

from anatomy import flesh
from anatomy.job import Job
from anatomy.mesh import load_mesh
from anatomy.ops.repair import volume as surface_volume
from anatomy.tets import REGIONS, bones_of, load_cage, segment_distance

OP = "tissue"

CAGE = "cage.npz"
SURFACE = "surface.glb"
ANGLES = 7
LEVELS = (0.5, 1.0)
VARIANCE = 0.99
SHELL_SHARE = 0.8  # the subcutaneous shell's part of the whole-body fat fraction [I]
MARGIN = 0.25  # subdomain margin beyond the two segments, a fraction of the shorter one [U]
BELLY = (0.2, 0.8)  # a belly's span along its segment
JOINT_ZONE = 0.15  # the joint zone's radius, a fraction of the shorter segment
ITERATIONS = 300
BONE_DENSITY = 1500.0  # kg/m³, a bone capsule [I]

FAT, MUSCLE, DEEP = (REGIONS.index(name) for name in ("fat", "muscle", "deep"))


def _unit(v: Any, what: str) -> np.ndarray:
    a = np.asarray(v, np.float64)
    if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-12:
        raise ValueError(f"{what} must be three numbers, not all zero.")
    return a / np.linalg.norm(a)


def joints_of(params: dict[str, Any], ids: list[str], bones: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The joints checked: each with its child and parent bone index, sweep axis and range (degrees)."""
    joints = params.get("joints")
    if not isinstance(joints, list) or not joints:
        raise ValueError("The tissue solve needs joints: { id, kind, axis?, swingAxes?, range, compartments }[].")
    index = {bone_id: i for i, bone_id in enumerate(ids)}
    out, seen = [], set()
    for joint in joints:
        joint_id = joint.get("id") if isinstance(joint, dict) else None
        if not isinstance(joint_id, str) or joint_id not in index:
            raise ValueError(f"The joint {joint_id!r} is not a bone; a joint is named by the bone that turns there.")
        if joint_id in seen:
            raise ValueError(f"The joint {joint_id!r} is listed twice.")
        seen.add(joint_id)
        child = index[joint_id]
        parent = index.get(str(bones[child].get("parent") or ""))
        if parent is None:
            raise ValueError(f"The joint {joint_id!r} turns a root bone; it needs a parent segment.")
        kind, compartments = joint.get("kind"), joint.get("compartments")
        if kind == "hinge":
            if compartments != 2:
                raise ValueError(f"The hinge {joint_id!r} has 2 compartments.")
            axes = [_unit(joint.get("axis"), f"The hinge {joint_id!r}'s axis")]
        elif kind == "swing-twist":
            if compartments not in (2, 4):
                raise ValueError(f"The ball joint {joint_id!r} has 2 or 4 compartments.")
            swing = joint.get("swingAxes")
            if not isinstance(swing, (list, tuple)) or len(swing) != 2:
                raise ValueError(f"The ball joint {joint_id!r} needs two swing axes.")
            axes = [_unit(a, f"A swing axis of {joint_id!r}") for a in swing][:compartments // 2]
        else:
            raise ValueError(f"The joint {joint_id!r} is a {kind!r}; it must be a hinge or swing-twist.")
        span = joint.get("range")
        if not isinstance(span, (list, tuple)) or len(span) != 2 or not float(span[0]) <= float(span[1]):
            raise ValueError(f"The joint {joint_id!r} needs a range [lo, hi] in degrees.")
        out.append({"id": joint_id, "child": child, "parent": parent, "axes": axes,
                    "range": (float(span[0]), float(span[1]))})
    return out


def directions(axes: list[np.ndarray], bone: np.ndarray, span: tuple[float, float]) -> np.ndarray:
    """The compartments' outward directions (C, 3) around a bone: per axis s, d = s × bone (the side the child swings toward
    for a positive turn), flipped for the first axis when the range turns mostly negative; then +d and −d."""
    out = []
    for i, s in enumerate(axes):
        d = np.cross(s, bone)
        if np.linalg.norm(d) < 1e-6:
            raise ValueError("A joint axis runs along its bone; it cannot split the muscle into sides.")
        d /= np.linalg.norm(d)
        if i == 0 and span[0] + span[1] < 0:
            d = -d
        out += [d, -d]
    return np.asarray(out)


def segment_param(points: np.ndarray, head: np.ndarray, tail: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each point's parameter t ∈ [0, 1] along head→tail and its radial offset from the segment."""
    axis = tail - head
    t = np.clip((points - head) @ axis / max(float(axis @ axis), 1e-30), 0.0, 1.0)
    return t, points - (head + t[:, None] * axis)


def sides(points: np.ndarray, heads: np.ndarray, tails: np.ndarray, pair: tuple[int, int],
          dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per point: the compartment its radial offset from the nearer of the two segments points into, and its t on it."""
    t0, r0 = segment_param(points, heads[pair[0]], tails[pair[0]])
    t1, r1 = segment_param(points, heads[pair[1]], tails[pair[1]])
    first = np.linalg.norm(r0, axis=1) <= np.linalg.norm(r1, axis=1)
    radial = np.where(first[:, None], r0, r1)
    return np.argmax(radial @ dirs.T, axis=1), np.where(first, t0, t1)


def relabel_fat(vertices: np.ndarray, tets: np.ndarray, regions: np.ndarray, volume: np.ndarray, skin: np.ndarray,
                target: float) -> np.ndarray:
    """Soft (not deep) tets nearest the skin become fat until their volume reaches `target`; the other soft tets muscle."""
    from scipy.spatial import cKDTree

    soft = np.flatnonzero(regions != DEEP)
    depth = cKDTree(skin).query(vertices[tets[soft]].mean(axis=1))[0]
    order = soft[np.argsort(depth, kind="stable")]
    cumulative = np.cumsum(volume[order])
    if target > (cumulative[-1] if len(cumulative) else 0.0) * (1 + 1e-9):
        raise ValueError("The fat shell asked for is larger than the cage's soft volume.")
    count = int(np.searchsorted(cumulative, target)) + 1 if target > 0 else 0
    out = regions.copy()
    out[soft] = MUSCLE
    out[order[:count]] = FAT
    return out


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals (faces wound outward)."""
    n = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    out = np.zeros_like(points)
    for k in range(3):
        np.add.at(out, faces[:, k], n)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)


def principal_modes(displacements: np.ndarray, keep: float = VARIANCE) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Mean (D,), modes (k, D) and coefficients (S, k) of stacked displacements (S, D): the fewest modes that capture `keep`
    of the variance (at least one), and the share they capture."""
    mean = displacements.mean(axis=0)
    centred = displacements - mean
    _, sigma, vt = np.linalg.svd(centred, full_matrices=False)
    energy = sigma ** 2
    total = float(energy.sum())
    if total <= 1e-30:
        return mean, vt[:1], centred @ vt[:1].T, 1.0
    cumulative = np.cumsum(energy) / total
    k = min(int(np.searchsorted(cumulative, keep - 1e-12)) + 1, len(energy))
    return mean, vt[:k], centred @ vt[:k].T, float(cumulative[k - 1])


def sign_changes(values: Sequence[float]) -> int:
    """Sign changes of the successive differences of `values` (zero steps ignored)."""
    steps = np.sign(np.diff(np.asarray(values, np.float64)))
    steps = steps[steps != 0]
    return int((steps[1:] != steps[:-1]).sum())


def segment_masses(vertices: np.ndarray, tets: np.ndarray, tet_bone: np.ndarray, density: np.ndarray, capsules: np.ndarray,
                   bone_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Per bone: mass, centre and inertia about the centre of its tets (exact tet second moments, m/20 · (Σ vvᵀ + ssᵀ)) and its
    capsule (a cylinder and two hemispheres of `BONE_DENSITY`)."""
    corners = vertices[tets]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6
    mass = volume * density
    total = corners.sum(axis=1)
    second = mass[:, None, None] / 20 * (np.einsum("tia,tib->tab", corners, corners) + np.einsum("ta,tb->tab", total, total))
    out = {}
    eye = np.eye(3)
    for b, bone_id in enumerate(bone_ids):
        mine = tet_bone == b
        m = float(mass[mine].sum())
        first = (mass[mine, None] * total[mine] / 4).sum(axis=0)
        moment = second[mine].sum(axis=0)
        head, tail, r = capsules[b, :3], capsules[b, 3:6], float(capsules[b, 6])
        length = float(np.linalg.norm(tail - head))
        axis = (tail - head) / length if length > 0 else np.array([0.0, 1.0, 0.0])
        cylinder, sphere = BONE_DENSITY * np.pi * r * r * length, BONE_DENSITY * 4 / 3 * np.pi * r ** 3
        if cylinder + sphere > 0:
            arm = length / 2 + 3 * r / 8
            axial = cylinder * r * r / 2 + sphere * 2 / 5 * r * r
            transverse = cylinder * (3 * r * r + length * length) / 12 + sphere * (83 / 320 * r * r + arm * arm)
            inertia = transverse * eye + (axial - transverse) * np.outer(axis, axis)
            middle = (head + tail) / 2
            m += cylinder + sphere
            first += (cylinder + sphere) * middle
            moment += np.trace(inertia) / 2 * eye - inertia + (cylinder + sphere) * np.outer(middle, middle)
        centre = first / m if m > 0 else (head + tail) / 2
        about = moment - m * np.outer(centre, centre)
        out[str(bone_id)] = {"mass": m, "centre": [float(x) for x in centre],
                             "inertia": [float(x) for x in (np.trace(about) * eye - about).ravel()]}
    return out


def run(job: Job) -> dict[str, Any]:
    params = job.params or {}
    bones = params.get("bones") or []
    ids, heads, tails, _ = bones_of(params)
    joints = joints_of(params, ids, bones)
    angle_count = int(params.get("angles", ANGLES))
    sigma_max = float(params.get("sigmaMaxPa", flesh.SIGMA_MAX))
    iterations = int(params.get("iterations", ITERATIONS))
    if angle_count < 1:
        raise ValueError("angles must be at least 1.")
    if not sigma_max > 0:
        raise ValueError("sigmaMaxPa must be positive.")
    if iterations < 1:
        raise ValueError("iterations must be at least 1.")

    cage = load_cage(job.input(CAGE))
    skin, faces = load_mesh(job.input(SURFACE))
    vertices = np.asarray(cage["vertices"], np.float64)
    tets = np.asarray(cage["tets"], np.int64)
    embed_tet, embed_bary = np.asarray(cage["embedTet"], np.int64), np.asarray(cage["embedBary"], np.float64)
    if len(skin) != len(embed_tet):
        raise ValueError(f"surface.glb has {len(skin)} vertices; the cage embeds {len(embed_tet)}.")
    pinned_bone = np.asarray(cage["pinnedBone"], np.int64)
    if pinned_bone.max(initial=-1) >= len(bones) or pinned_bone.min(initial=0) < -1:
        raise ValueError("The cage pins a vertex to a bone that is not in the bone list.")
    regions = np.asarray(cage["tetRegion"], np.int64)
    rest_surface = flesh.embed(vertices, tets, embed_tet, embed_bary)
    a, b, c = rest_surface[faces[:, 0]], rest_surface[faces[:, 1]], rest_surface[faces[:, 2]]
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        faces = faces[:, ::-1]

    job.progress("materials", 0, 1)
    tet_volume = np.abs(np.einsum("ij,ij->i", vertices[tets[:, 1]] - vertices[tets[:, 0]],
                                  np.cross(vertices[tets[:, 2]] - vertices[tets[:, 0]],
                                           vertices[tets[:, 3]] - vertices[tets[:, 0]]))) / 6
    body = surface_volume(rest_surface, faces)
    fraction = params.get("fatFraction")
    if fraction is not None:
        fraction = float(fraction)
        if not 0 <= fraction < 1:
            raise ValueError("fatFraction must lie in [0, 1).")
        regions = relabel_fat(vertices, tets, regions, tet_volume, rest_surface, SHELL_SHARE * fraction * body)
    young, density = flesh.tet_materials(regions)
    young = flesh.scale_stiffness(young, regions, params.get("stiffness"))
    segments = segment_masses(vertices, tets, np.asarray(cage["tetBone"], np.int64), density,
                              np.asarray(cage["boneCapsules"], np.float64), [str(x) for x in cage["boneIds"]])

    centroids = vertices[tets].mean(axis=1)
    tet_distance = segment_distance(centroids, heads, tails)
    tet_near = tet_distance.argmin(axis=1)
    vertex_bone = np.where(pinned_bone >= 0, pinned_bone, segment_distance(vertices, heads, tails).argmin(axis=1))
    skin_near = segment_distance(rest_surface, heads, tails).argmin(axis=1)
    bone_axis = (tails - heads) / np.maximum(np.linalg.norm(tails - heads, axis=1, keepdims=True), 1e-30)
    fibres_all = bone_axis[tet_near]

    states_per = [angle_count * (1 + len(LEVELS) * 2 * len(j["axes"])) for j in joints]
    total, done = sum(states_per), 0
    region_ratio: dict[int, list[float]] = {r: [] for r in range(len(REGIONS))}
    report, factor_ms, solve_ms = [], 0.0, 0.0
    for joint in joints:
        p, ch = joint["parent"], joint["child"]
        pair = (p, ch)
        lengths = np.linalg.norm(tails[[p, ch]] - heads[[p, ch]], axis=1)
        short = float(lengths.min())
        dirs = directions(joint["axes"], bone_axis[ch], joint["range"])
        count = len(dirs)

        # The subdomain: the two segments' tets and every tet within the margin of them; its border is held.
        own = np.isin(tet_near, pair)
        sub = own | (tet_distance[:, pair].min(axis=1) - tet_distance.min(axis=1) <= MARGIN * short)
        sub_tets = np.flatnonzero(sub)
        sub_vertices, local = np.unique(tets[sub_tets], return_inverse=True)
        outside = np.zeros(len(vertices), bool)
        outside[tets[~sub].ravel()] = True
        held = (pinned_bone[sub_vertices] >= 0) | outside[sub_vertices]
        if not held.any():
            raise ValueError(f"Nothing holds the joint {joint['id']!r}'s subdomain in place.")
        started = time.perf_counter()
        solver = flesh.FleshSolver(vertices[sub_vertices], local.reshape(-1, 4), held, young[sub_tets],
                                   density[sub_tets], gravity=flesh.GRAVITY)
        factor_ms += (time.perf_counter() - started) * 1000
        held_bone = vertex_bone[sub_vertices][solver.fixed]
        rest_held = solver.rest[solver.fixed]

        muscle = (regions[sub_tets] == MUSCLE) & own[sub_tets]
        tet_side, _ = sides(centroids[sub_tets], heads, tails, pair, dirs)
        activation_of = [np.where(muscle & (tet_side == k), 1.0, 0.0) for k in range(count)]
        if not any(m.any() for m in activation_of):
            raise ValueError(f"The joint {joint['id']!r} has no muscle tets.")
        fibres = fibres_all[sub_tets]

        skin_side, skin_t = sides(rest_surface, heads, tails, pair, dirs)
        mine = np.isin(skin_near, pair)
        in_zone = np.linalg.norm(rest_surface - heads[ch], axis=1) <= JOINT_ZONE * short
        belly = [mine & (skin_side == k) & (skin_t >= BELLY[0]) & (skin_t <= BELLY[1]) & ~in_zone for k in range(count)]
        inside = [mine & (skin_side == k) & in_zone for k in range(count)]
        for k in range(count):
            if not belly[k].any():
                raise ValueError(f"The joint {joint['id']!r}'s compartment {k} has no surface over its belly.")

        sub_regions = regions[sub_tets]
        region_volume = {r: float(solver.volume[sub_regions == r].sum()) for r in range(len(REGIONS))}
        surfaces, ratios = [], []
        active_bulge, inside_bulge, changes, relaxed_flexed = [], [], 0, []
        lo, hi = joint["range"]
        sweep = joint["axes"][0]
        for theta in np.radians(np.linspace(lo, hi, angle_count)):
            rotation = [float(np.cos(theta / 2)), *(float(x) for x in np.sin(theta / 2) * sweep)]
            world = flesh.pose_transforms(bones, {joint["id"]: rotation})
            rigid = np.einsum("nab,nb->na", world[vertex_bone, :3, :3], vertices) + world[vertex_bone, :3, 3]
            target = np.einsum("pab,pb->pa", world[held_bone, :3, :3], rest_held) + world[held_bone, :3, 3]

            def state(solution: flesh.Solution) -> np.ndarray:
                ratio = solution.volume_ratio
                for r, v in region_volume.items():
                    if v > 0:
                        value = float((solver.volume * ratio)[sub_regions == r].sum() / v)
                        ratios.append(value)
                        region_ratio[r].append(value)
                full = rigid.copy()
                full[sub_vertices] = solution.positions
                surface = flesh.embed(full, tets, embed_tet, embed_bary)
                surfaces.append(surface)
                return surface

            job.progress("solve", done, total)
            started = time.perf_counter()
            relaxed = solver.solve(target, iterations=iterations)
            solve_ms += (time.perf_counter() - started) * 1000
            done += 1
            relaxed_surface = state(relaxed)
            normals = vertex_normals(relaxed_surface, faces)
            for k in range(count):
                bulges = [0.0]
                start = relaxed.positions
                for level in LEVELS:
                    job.progress("solve", done, total)
                    started = time.perf_counter()
                    solution = solver.solve(target, activation=level * activation_of[k], fibres=fibres, sigma_max=sigma_max,
                                            iterations=iterations, start=start)
                    solve_ms += (time.perf_counter() - started) * 1000
                    done += 1
                    start = solution.positions
                    delta = state(solution) - relaxed_surface
                    outward = np.einsum("ij,ij->i", delta, normals)
                    bulges.append(float(outward[belly[k]].mean()))
                    active_bulge.append(bulges[-1])
                    if inside[k].any():
                        inside_bulge.append(float(outward[inside[k]].mean()))
                    if level == LEVELS[-1]:
                        relaxed_flexed.append(float(np.linalg.norm(delta[belly[k]], axis=1).mean()))
                changes += sign_changes(bulges)

        displacements = (np.asarray(surfaces) - rest_surface).reshape(len(surfaces), -1)
        mean, modes, coeff, variance = principal_modes(displacements)
        k_modes = len(modes)
        modes.reshape(k_modes, len(rest_surface), 3).astype("<f4").tofile(job.output(f"{joint['id']}.modes.f32"))
        mean.reshape(len(rest_surface), 3).astype("<f4").tofile(job.output(f"{joint['id']}.mean.f32"))
        coeff.astype("<f4").tofile(job.output(f"{joint['id']}.coeff.f32"))
        report.append({
            "id": joint["id"],
            "states": len(surfaces),
            "k": k_modes,
            "variance": variance,
            "volumeRatio": {"min": float(min(ratios)), "max": float(max(ratios))},
            "bulge": {"active": float(min(active_bulge)), "inside": float(max(inside_bulge)) if inside_bulge else None},
            "monotonicSignChanges": changes,
            "relaxedFlexed": float(np.mean(relaxed_flexed)),
        })

    job.progress("done", total, total)
    regions_report = {}
    for r, name in enumerate(REGIONS):
        mask = regions == r
        regions_report[name] = {
            "tets": int(mask.sum()),
            "volumeM3": float(tet_volume[mask].sum()),
            "share": float(tet_volume[mask].sum() / body) if body > 0 else 0.0,
            "volumeRatio": ({"min": float(min(region_ratio[r])), "max": float(max(region_ratio[r]))}
                            if region_ratio[r] else None),
        }
    return {"joints": report, "regions": regions_report, "segments": segments, "factorMs": factor_ms, "solveMs": solve_ms}
