"""Simulation bakes (docs/design.md §9, spec/simulation.md §3): a state list → the tissue solve (`xpbd`) and, where a state
emits, the particle fluid (`sph`) → per-frame render-vertex positions → a PCA basis of the deltas → `bake.npz` and glTF morph
targets with a weights track.

States are plan records of kind `states` (`plans/human/states/*.json`, schema `aistudio.bodyplan.states/1`) or inline records of the
same shape: `id`, `seconds`, optional `period` (s: every curve repeats), `activation` ({ key: [[t, a], …] }: a key names a
muscle by id, by base id without its side, or a muscle group), `pose` ([{ t, joints: { key: { dof: value } } }]: a key names a
joint/bone the same way, or `root` for every root bone; dofs are the bone's own named axes (`TetMesh.bone_dofs` or the `dofs`
argument: { key: { dof: axis } }), `rx`/`ry`/`rz` (degrees about world X/Y/Z at rest) and `tx`/`ty`/`tz` (millimetres)),
`colliders` ([{ id, shape: sphere | capsule | box | plane, its field.py parameters in millimetres, friction?, path?: [[t, [x,
y, z] mm], …] }]) and `emissions` ([{ t, fluid, at (mm), dir, volume_mL?, rate_mL_s?, nozzle_mm? }]). Curves are piecewise
linear and hold their end values. Anything a state names that the body lacks is reported as unmatched, never guessed.

Every state starts from rest: the bones jump to the state's first pose, the tissue settles there under gravity for `settle`
seconds (not recorded), then frames are recorded at `fps`. With the flesh dials (`flesh.py`) the solver's materials, damping and gravity come from each tet's body region, and the report
lists the soft regions' peak displacement and settle time. Fluid particles see the colliders and the body's current skin
(`sph.MeshField` of the render surface, rebuilt each frame; one-way: tissue moves fluid).

`bake.npz`: `mean` f32 (s, 3) and `basis` f32 (k, s, 3) of the deltas from the rest render positions, `weights` f32 (frames,
k), `fps`, `names` (state ids), `starts` and `counts` (each state's first frame and frame count); with fluid, `fluidPositions`
f32 (frames, p, 3) (NaN before a particle exists), and with a splat voxel `fluidDensity` (the last frame's grid),
`fluidOrigin`, `fluidVoxel`. Frame f's positions are rest + mean + weights[f] · basis. k ≤ `PCA_MAX`, or fewer once
`PCA_VARIANCE` of the variance is explained.

`add_bake_to_glb` writes the mean and the basis as morph targets of the GLB's mesh (target 0 the mean, then the basis; the
mesh's `extras.targetNames` name them; default weights 0, so the file at rest is unchanged) and one animation per state whose
weights channel drives them (the mean at 1). The deltas include the pose, so the bake plays with the skeleton at rest.
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from anatomy import gltf_rig
from anatomy.plan import field
from anatomy.plan.sim import flesh, sph, xpbd
from anatomy.plan.sim import tets as simtets

PCA_MAX = 32
PCA_VARIANCE = 0.999
WORLD_AXES = {"rx": (1.0, 0.0, 0.0), "ry": (0.0, 1.0, 0.0), "rz": (0.0, 0.0, 1.0)}
TRANSLATIONS = {"tx": 0, "ty": 1, "tz": 2}
SIDE = re.compile(r"[._-](l|r|left|right)$", re.IGNORECASE)
BAKE_KEYS = ("mean", "basis", "weights", "fps", "names", "starts", "counts")


# ------------------------------------------------------------------------------------------------------------------ states


def standard_states(plan: str | Path = "human") -> dict[str, dict[str, Any]]:
    """The plan's state records by id."""
    from anatomy.plan.schema import load_plan

    return dict(load_plan(plan).kind("states"))


def resolve_states(requested: Sequence[str | Mapping[str, Any]], plan: str | Path = "human") -> list[dict[str, Any]]:
    """State records for ids (looked up in the plan) or inline records (each needs an id)."""
    if not requested:
        raise ValueError("The bake needs at least one state.")
    known: dict[str, dict[str, Any]] | None = None
    out = []
    for item in requested:
        if isinstance(item, str):
            known = standard_states(plan) if known is None else known
            if item not in known:
                raise ValueError(f"{item!r} is not a state of the plan ({', '.join(sorted(known))}).")
            out.append(dict(known[item]))
        elif isinstance(item, Mapping) and isinstance(item.get("id"), str) and item["id"]:
            out.append(dict(item))
        else:
            raise ValueError("A state is an id or a record with an id.")
    ids = [s["id"] for s in out]
    if len(set(ids)) != len(ids):
        raise ValueError("Two states share an id.")
    return out


def curve(keys: Sequence[Sequence[float]], t: float) -> float:
    """A piecewise-linear curve [[t, v], …] at t, holding its end values."""
    k = np.asarray(keys, np.float64).reshape(-1, 2)
    if not len(k):
        return 0.0
    order = np.argsort(k[:, 0], kind="stable")
    return float(np.interp(t, k[order, 0], k[order, 1]))


def local_time(state: Mapping[str, Any], t: float) -> float:
    period = state.get("period")
    return math.fmod(t, float(period)) if period else t


def activation_at(state: Mapping[str, Any], t: float) -> dict[str, float]:
    t = local_time(state, t)
    return {key: float(np.clip(curve(keys, t), 0.0, 1.0)) for key, keys in (state.get("activation") or {}).items()}


def pose_at(state: Mapping[str, Any], t: float) -> dict[str, dict[str, float]]:
    """Every (joint key, dof) the state's pose keyframes name, interpolated at t."""
    t = local_time(state, t)
    tracks: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for frame in state.get("pose") or []:
        for joint, dofs in (frame.get("joints") or {}).items():
            for dof, value in dofs.items():
                tracks.setdefault((joint, dof), []).append((float(frame["t"]), float(value)))
    out: dict[str, dict[str, float]] = {}
    for (joint, dof), keys in tracks.items():
        out.setdefault(joint, {})[dof] = curve(keys, t)
    return out


def matches(key: str, name: str, group: str = "") -> bool:
    """A key names `name` exactly, by its base without a side suffix, or by its group (case-insensitive)."""
    k, n = key.lower(), name.lower()
    return k == n or k == SIDE.sub("", n) or (bool(group) and k == group.lower())


def rotation(axis: Sequence[float], degrees: float) -> np.ndarray:
    a = np.asarray(axis, np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-30)
    x, y, z = a
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * (k @ k)


class Skeleton:
    """The mesh's bones as a rest-space rig: per bone its parent, pivot (rest head, metres) and named dof axes."""

    def __init__(self, mesh: simtets.TetMesh, dofs: Mapping[str, Mapping[str, Sequence[float]]] | None = None):
        self.names = list(mesh.bone_names)
        self.parents = np.asarray(mesh.bone_parents, np.int64)
        self.heads = np.asarray(mesh.bone_heads, np.float64).reshape(-1, 3)
        self.dofs = [dict(d) for d in mesh.bone_dofs]
        for key, axes in (dofs or {}).items():
            for b in self.bones(key):
                self.dofs[b].update({k: list(v) for k, v in axes.items()})

    def bones(self, key: str) -> list[int]:
        if key == "root":
            return [i for i, p in enumerate(self.parents) if p < 0]
        return [i for i, n in enumerate(self.names) if matches(key, n)]

    def transforms(self, pose: Mapping[str, Mapping[str, float]], unmatched: dict[str, set] | None = None) -> np.ndarray:
        """World-from-rest transforms (b, 4, 4): each bone turns about its rest head (its dofs in the order given), then
        translates, after its parent."""
        local = np.repeat(np.eye(4)[None], len(self.names), axis=0)
        for key, dofs in pose.items():
            bones = self.bones(key)
            if not bones and unmatched is not None:
                unmatched.setdefault("joints", set()).add(key)
            for b in bones:
                r, t = np.eye(3), np.zeros(3)
                for dof, value in dofs.items():
                    if dof in TRANSLATIONS:
                        t[TRANSLATIONS[dof]] += value / 1000.0
                    elif dof in self.dofs[b] or dof in WORLD_AXES:
                        r = rotation(self.dofs[b].get(dof, WORLD_AXES.get(dof)), value) @ r
                    elif unmatched is not None:
                        unmatched.setdefault("dofs", set()).add(f"{self.names[b]}.{dof}")
                m = np.eye(4)
                m[:3, :3] = r
                m[:3, 3] = self.heads[b] - r @ self.heads[b] + t
                local[b] = m
        world: list[np.ndarray | None] = [None] * len(self.names)

        def resolve(i: int, depth: int = 0) -> np.ndarray:
            if world[i] is None:
                if depth > len(self.names):
                    raise ValueError("The bone tree has a cycle.")
                p = int(self.parents[i])
                world[i] = local[i] if p < 0 else resolve(p, depth + 1) @ local[i]
            return world[i]

        return np.stack([resolve(i) for i in range(len(self.names))]) if self.names else np.zeros((0, 4, 4))


def tet_activation(mesh: simtets.TetMesh, levels: Mapping[str, float], unmatched: dict[str, set] | None = None) -> np.ndarray:
    """Per tet the largest activation of any key naming its muscle (0 off muscle)."""
    per_muscle = np.zeros(len(mesh.muscle_names))
    for key, value in levels.items():
        hit = [i for i, (n, g) in enumerate(zip(mesh.muscle_names, mesh.muscle_groups)) if matches(key, n, g)]
        if not hit and unmatched is not None:
            unmatched.setdefault("muscles", set()).add(key)
        for i in hit:
            per_muscle[i] = max(per_muscle[i], value)
    out = np.zeros(len(mesh.tets))
    on = mesh.muscle >= 0
    out[on] = per_muscle[mesh.muscle[on]]
    return out


def build_colliders(records: Sequence[Mapping[str, Any]]) -> list[tuple[xpbd.Collider, list]]:
    """Colliders of a state with their translation paths."""
    out = []
    for c in records or []:
        shape = c.get("shape")
        if shape == "sphere":
            node = field.Sphere(c["center"], float(c["r"]))
        elif shape == "capsule":
            node = field.Capsule(c["a"], c["b"], float(c["r"]))
        elif shape == "box":
            node = field.Box(c["center"], c["half"], round=float(c.get("round", 0.0)))
        elif shape == "plane":
            node = field.HalfSpace(c["normal"], float(c.get("offset", 0.0)))
        else:
            raise ValueError(f"The collider {c.get('id')!r} needs a shape: sphere, capsule, box or plane.")
        out.append((xpbd.Collider(node, float(c.get("friction", xpbd.FRICTION)), name=str(c.get("id", shape))),
                    list(c.get("path") or [])))
    return out


def place_colliders(colliders: Sequence[tuple[xpbd.Collider, list]], t: float) -> None:
    for collider, path in colliders:
        if path:
            times = np.array([float(k[0]) for k in path])
            points = np.array([k[1] for k in path], np.float64).reshape(-1, 3)
            order = np.argsort(times, kind="stable")
            m = np.eye(4)
            m[:3, 3] = [np.interp(t, times[order], points[order, a]) / 1000.0 for a in range(3)]
            collider.matrix = m


# -------------------------------------------------------------------------------------------------------------- simulation


def simulate(mesh: simtets.TetMesh, states: Sequence[Mapping[str, Any]], *, fps: float = 30.0, seconds: float | None = None,
             substeps: int = 16, iterations: int = 1, settle: float = 0.5, faces: np.ndarray | None = None,
             fluid_spacing: float = 1.0e-3, splat_voxel: float = 0.0,
             dofs: Mapping[str, Mapping[str, Sequence[float]]] | None = None,
             tissue: Mapping[str, np.ndarray] | None = None, stretch: Mapping[str, float] | None = None, tone: float = 0.0,
             regions: tuple[Sequence[str], np.ndarray] | None = None, jiggle: float = 1.0,
             progress: Callable[[str, float, float], None] | None = None) -> dict[str, Any]:
    """Runs every state from rest. `tissue` and `stretch` are the flesh dials' arrays for the solver (`flesh.tissue`,
    `flesh.stretch`), `tone` the resting activation of every muscle tet, `jiggle` how much of the flesh's secondary motion the
    frames keep (0: carried by the bones, 1: as solved, 2: doubled), `regions` (names, a label per render vertex) turns on
    each state's soft-region report (`regions`: per region its peak displacement from the bone-carried rest in mm and its
    settle time). Returns { frames: (F, s, 3) render positions, names, starts, counts, states: [per-state report], fluid:
    (F, p, 3) or None, density: (grid, origin) or None, soft: { index (k,), code (k,), disp: [(count, k, 3) mm per state] } or
    None, seconds }."""
    if not fps > 0 or settle < 0 or (seconds is not None and not seconds > 0):
        raise ValueError("fps must be positive, settle at least 0 and seconds positive.")
    if not 0.0 <= jiggle <= 2.0:
        raise ValueError("jiggle must be from 0 to 2.")
    if not len(mesh.embed_tet):
        raise ValueError("The tet mesh has no embedded render vertices.")
    started = time.perf_counter()
    solver = xpbd.Solver(mesh, substeps=substeps, iterations=iterations, tissue=tissue, stretch=stretch)
    rest_render = solver.render()
    carrier = solver.carrier[solver.tets[solver.embed_tet][torch.arange(len(rest_render)), solver.embed_bary.argmax(1)]]
    soft = flesh.soft_vertices(regions[1], regions[0]) if regions is not None else None
    soft_disp = []
    levels = lambda state, t, unmatched: np.maximum(
        tet_activation(mesh, activation_at(state, t), unmatched), tone * (mesh.muscle >= 0))
    skeleton = Skeleton(mesh, dofs)
    dt = 1.0 / fps
    counts = [max(2, int(round((seconds or float(s.get("seconds", 2.0))) * fps))) for s in states]
    total = sum(counts)
    frames, fluid_frames, reports = [], [], []
    density = None
    done = 0
    for state, count in zip(states, counts):
        unmatched: dict[str, set] = {}
        colliders = build_colliders(state.get("colliders") or [])
        solver.colliders = [c for c, _ in colliders]
        solver.reset()
        place_colliders(colliders, 0.0)
        solver.place(skeleton.transforms(pose_at(state, 0.0), unmatched))
        solver.set_activation(levels(state, 0.0, unmatched))
        for _ in range(int(round(settle * fps))):
            solver.step(dt)
        fluid, emitters, skin = None, [], None
        if state.get("emissions"):
            fluid, emitters, skin = _fluid(state["emissions"], solver, colliders, faces, fluid_spacing)
        rest_volume = solver.rest_volume()
        energy, drift, stretch, deepest = [], 0.0, 0.0, 0.0
        positions = np.empty((count, len(mesh.embed_tet), 3))
        particles: list[np.ndarray] = []
        disp = np.zeros((count, len(soft[0]), 3), np.float32) if soft is not None else None
        for f in range(count):
            t = f * dt
            render = solver.render()
            if jiggle != 1.0:
                # the secondary motion scaled: where the bones carry the flesh, plus `jiggle` × how far it strays from there
                carried = _carried(solver, carrier, rest_render)
                render = carried + jiggle * (render - carried)
                if disp is not None:
                    disp[f] = (render[soft[0]] - carried[soft[0]]) * 1000.0
            elif disp is not None:
                disp[f] = (render[soft[0]] - _carried(solver, carrier[soft[0]], rest_render[soft[0]])) * 1000.0
            positions[f] = render
            energy.append(solver.energy())
            drift = max(drift, abs(solver.volume() / rest_volume - 1.0))
            stretch = max(stretch, solver.max_stretch())
            deepest = max(deepest, solver.penetration())
            if fluid is not None:
                particles.append(fluid.positions())
            place_colliders(colliders, t + dt)
            solver.set_activation(levels(state, t, unmatched))
            solver.step(dt, skeleton.transforms(pose_at(state, t + dt), unmatched))
            if fluid is not None:
                if skin is not None:
                    skin.update(solver.render())
                for emitter in emitters:
                    p, v = emitter.emit(t, dt)
                    if len(p):
                        fluid.add(p, v)
                fluid.step(dt)
            done += 1
            if progress:
                progress(f"simulating {state['id']}", done, total)
        frames.append(positions)
        if fluid is not None or any(s.get("emissions") for s in states):
            fluid_frames.append(particles if fluid is not None else [np.zeros((0, 3))] * count)
            if fluid is not None and splat_voxel > 0:
                density = sph.splat(fluid.positions(), fluid.spacing, splat_voxel, fluid.density)
        if disp is not None:
            soft_disp.append(disp)
        reports.append({
            "id": state["id"], "frames": count, "volumeDrift": drift, "maxPenetrationMm": deepest * 1000.0,
            "maxStretch": stretch, "energy": energy, "particles": fluid.count if fluid is not None else 0,
            "unmatched": {k: sorted(v) for k, v in unmatched.items()},
            **({"regions": flesh.region_report(disp, soft[1], fps, flesh.motion_end(state))} if disp is not None else {}),
        })
    fluid_array = None
    if fluid_frames:
        flat = [p for state_frames in fluid_frames for p in state_frames]
        most = max((len(p) for p in flat), default=0)
        fluid_array = np.full((len(flat), most, 3), np.nan)
        for f, p in enumerate(flat):
            fluid_array[f, :len(p)] = p
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    return {"frames": np.concatenate(frames), "names": [s["id"] for s in states], "starts": starts,
            "counts": np.asarray(counts, np.int64), "fps": float(fps), "states": reports, "fluid": fluid_array,
            "density": density, "seconds": time.perf_counter() - started,
            "soft": {"index": soft[0], "code": soft[1], "disp": soft_disp} if soft is not None else None}


def _carried(solver: xpbd.Solver, carrier: torch.Tensor, rest: np.ndarray) -> np.ndarray:
    """Render points `rest` moved rigidly by their carrier bones' current transforms (unmoved where nothing carries them)."""
    moved = solver._apply_bones(solver.bones, carrier.clamp(min=0), torch.as_tensor(rest, dtype=xpbd.DTYPE)).numpy()
    return np.where((carrier >= 0).numpy()[:, None], moved, rest)


def _fluid(emissions: Sequence[Mapping[str, Any]], solver: xpbd.Solver, colliders, faces, spacing: float):
    kinds = {e.get("fluid") for e in emissions}
    if len(kinds) != 1:
        raise ValueError("A state's emissions must all be of one fluid.")
    values = sph.fluid_values(next(iter(kinds)))
    boundaries = [c for c, _ in colliders]
    skin = None
    if faces is not None and len(faces):
        skin = sph.MeshField(solver.render(), faces)
        boundaries.append(xpbd.Collider(skin, friction=0.0, name="skin"))
    fluid = sph.Fluid(spacing, density=values["density"], viscosity=values["viscosity"], yield_stress=values["yield"],
                      surface_tension=values["surface_tension"], colliders=boundaries)
    emitters = []
    for e in emissions:
        volume = float(e.get("volume_mL", values.get("volume_mL") or 0.0))
        rate = float(e.get("rate_mL_s", values.get("rate_mL_s") or 0.0))
        emitters.append(sph.Emitter(np.asarray(e["at"], np.float64) / 1000.0, e.get("dir", [0.0, 0.0, 1.0]), rate * 1e-6,
                                    volume * 1e-6, spacing, float(e.get("nozzle_mm", 2.0)) / 1000.0, float(e.get("t", 0.0))))
    return fluid, emitters, skin


# --------------------------------------------------------------------------------------------------------------------- PCA


def pca(deltas: np.ndarray, max_k: int = PCA_MAX, variance: float = PCA_VARIANCE) -> dict[str, Any]:
    """PCA of per-frame deltas (F, s, 3): mean (s, 3), basis (k, s, 3) orthonormal, weights (F, k), the variance share
    explained and the largest per-vertex reconstruction error (same unit as the deltas)."""
    d = np.asarray(deltas, np.float64)
    frames, s = d.shape[0], d.shape[1]
    x = d.reshape(frames, -1)
    mean = x.mean(axis=0)
    y = x - mean
    values, vectors = np.linalg.eigh(y @ y.T)
    order = np.argsort(values)[::-1]
    values, vectors = np.clip(values[order], 0.0, None), vectors[:, order]
    total = float(values.sum())
    if total <= 1e-300:
        k = 0
    else:
        share = np.cumsum(values) / total
        rank = int((values > total * 1e-15).sum())
        k = min(max_k, int(np.searchsorted(share, variance - 1e-12)) + 1, rank)
    sigma = np.sqrt(values[:k])
    basis = (vectors[:, :k].T @ y) / np.maximum(sigma, 1e-300)[:, None]
    weights = vectors[:, :k] * sigma[None]
    error = np.linalg.norm((y - weights @ basis).reshape(frames, s, 3), axis=2).max() if frames else 0.0
    return {"mean": mean.reshape(s, 3), "basis": basis.reshape(k, s, 3), "weights": weights,
            "explained": float(values[:k].sum() / total) if total > 1e-300 else 1.0, "error": float(error)}


def save_bake(path: str | Path, bake: Mapping[str, Any]) -> None:
    arrays = {
        "mean": np.asarray(bake["mean"], np.float32), "basis": np.asarray(bake["basis"], np.float32),
        "weights": np.asarray(bake["weights"], np.float32), "fps": np.float64(bake["fps"]),
        "names": np.asarray(list(bake["names"]), dtype=str), "starts": np.asarray(bake["starts"], np.int64),
        "counts": np.asarray(bake["counts"], np.int64),
    }
    if bake.get("fluid") is not None:
        arrays["fluidPositions"] = np.asarray(bake["fluid"], np.float32)
    if bake.get("density") is not None:
        grid, origin = bake["density"]
        arrays["fluidDensity"] = np.asarray(grid, np.float32)
        arrays["fluidOrigin"] = np.asarray(origin, np.float64)
        arrays["fluidVoxel"] = np.float64(bake["voxel"])
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **arrays)


def load_bake(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in BAKE_KEYS if k not in data.files]
        if missing:
            raise ValueError(f"{Path(path).name} is not a bake: it has no {', '.join(missing)}.")
        out = {k: data[k] for k in data.files}
    out["fps"] = float(out["fps"])
    out["names"] = [str(n) for n in out["names"]]
    return out


# -------------------------------------------------------------------------------------------------------------------- glTF


def _mesh_node(gltf: Any) -> int:
    """The node whose mesh carries the body: the first with a mesh and a skin, else the first with a mesh."""
    for want_skin in (True, False):
        for i, n in enumerate(gltf.nodes):
            if n.mesh is not None and (n.skin is not None or not want_skin):
                return i
    raise ValueError("The GLB has no mesh.")


def _blocks(gltf: Any, mesh: Any) -> tuple[list[tuple[int, int, int]], list[tuple[int, int]]]:
    """The mesh's unique POSITION accessors in primitive order as (accessor, first vertex, count) and (primitive, block) —
    the vertex order `gltf_rig.read_rig` uses."""
    blocks: list[tuple[int, int, int]] = []
    primitives: list[tuple[int, int]] = []
    for p, primitive in enumerate(mesh.primitives):
        position = primitive.attributes.POSITION
        if position is None:
            continue
        block = next((b for b, (acc, _, _) in enumerate(blocks) if acc == position), None)
        if block is None:
            block = len(blocks)
            blocks.append((position, sum(c for _, _, c in blocks), int(gltf.accessors[position].count)))
        primitives.append((p, block))
    return blocks, primitives


def glb_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray, gltf_rig.Rig | None]:
    """The body mesh of a GLB in its own (bind) space, in the vertex order the bake and its morph targets use: positions
    (s, 3), triangles (f, 3) and the rig when the mesh is skinned."""
    gltf, blob = gltf_rig.load_gltf(path)
    node = gltf.nodes[_mesh_node(gltf)]
    if node.skin is not None:
        rig = gltf_rig.read_rig(path)
        return rig.positions, rig.faces, rig
    mesh = gltf.meshes[node.mesh]
    blocks, primitives = _blocks(gltf, mesh)
    positions = np.concatenate([gltf_rig.accessor(gltf, blob, acc) for acc, _, _ in blocks]) if blocks else np.zeros((0, 3))
    faces = []
    for p, block in primitives:
        primitive = mesh.primitives[p]
        if (primitive.mode if primitive.mode is not None else gltf_rig.TRIANGLES) != gltf_rig.TRIANGLES:
            continue
        count = blocks[block][2]
        index = gltf_rig.accessor(gltf, blob, primitive.indices).reshape(-1) if primitive.indices is not None else np.arange(count)
        faces.append(index.reshape(-1, 3).astype(np.int64) + blocks[block][1])
    if not len(positions) or not faces:
        raise ValueError(f"{Path(path).name}'s mesh has no triangles.")
    return positions, np.concatenate(faces), None


def rig_bones(rig: gltf_rig.Rig, radius_scale: float = 0.25) -> list[dict[str, Any]]:
    """Bones for `tets.tetrahedralize_layers` from a skin: per joint its pivot (bind position), a segment to the mean of its
    children (a point for a leaf) whose radius is `radius_scale` × the median distance of the vertices it carries most (the
    cage op's 0.25 of the bone radius), none for a joint that carries no vertex."""
    from anatomy.tets import segment_distance

    names, seen = [], {}
    for name in rig.names:
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}#{seen[name]}")
    owner = rig.joints[np.arange(rig.vertex_count), rig.weights.argmax(axis=1)]
    bones = []
    for j, name in enumerate(names):
        head = rig.bind[j]
        children = np.flatnonzero(rig.parents == j)
        tail = rig.bind[children].mean(axis=0) if len(children) else head
        carried = rig.positions[owner == j]
        segment = None
        if len(carried):
            radius = radius_scale * float(np.median(segment_distance(carried, head[None], tail[None])[:, 0]))
            segment = (head, tail, max(radius, 1e-4))
        parent = int(rig.parents[j])
        bones.append({"id": name, "parent": names[parent] if parent >= 0 else None, "head": head.tolist(), "segment": segment})
    return bones


def add_bake_to_glb(glb_in: str | Path, glb_out: str | Path, bake: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Writes `glb_in` with the bake's mean and basis as morph targets of its body mesh and one weights animation per state;
    returns { targets, animations }."""
    from pygltflib import Animation, AnimationChannel, AnimationChannelTarget, AnimationSampler, Attributes

    data = load_bake(bake) if isinstance(bake, (str, Path)) else bake
    mean, basis, weights = (np.asarray(data[k], np.float64) for k in ("mean", "basis", "weights"))
    basis = basis.reshape(-1, *mean.shape)
    gltf, blob = gltf_rig.load_gltf(glb_in)
    node_index = _mesh_node(gltf)
    mesh = gltf.meshes[gltf.nodes[node_index].mesh]
    blocks, primitives = _blocks(gltf, mesh)
    count = sum(c for _, _, c in blocks)
    if count != len(mean):
        raise ValueError(f"The bake has {len(mean)} vertices but the GLB's mesh has {count}.")
    if any(mesh.primitives[p].targets for p, _ in primitives):
        raise ValueError("The GLB's mesh already has morph targets.")
    out = gltf_rig._Appender(gltf, blob)
    shapes = [mean, *basis]
    per_block = [[out.add(shape[first:first + n], "VEC3", gltf_rig.ARRAY_BUFFER, bounds=True) for shape in shapes]
                 for _, first, n in blocks]
    for p, block in primitives:
        mesh.primitives[p].targets = [Attributes(POSITION=acc) for acc in per_block[block]]
    mesh.weights = [0.0] * len(shapes)
    mesh.extras = {**(mesh.extras or {}), "targetNames": ["bake_mean", *[f"bake_pc{i}" for i in range(len(basis))]]}
    fps = float(data["fps"])
    names = list(data["names"])
    for name, start, n in zip(names, np.asarray(data["starts"]), np.asarray(data["counts"])):
        n = int(n)
        times = np.arange(n) / fps
        values = np.concatenate([np.ones((n, 1)), weights[int(start):int(start) + n]], axis=1)
        animation = Animation(name=f"bake_{name}")
        animation.samplers.append(AnimationSampler(input=out.add(times, "SCALAR", bounds=True),
                                                   output=out.add(values.reshape(-1), "SCALAR"), interpolation="LINEAR"))
        animation.channels.append(AnimationChannel(sampler=0, target=AnimationChannelTarget(node=node_index, path="weights")))
        gltf.animations.append(animation)
    out.finish()
    Path(glb_out).write_bytes(b"".join(gltf.save_to_bytes()))
    return {"targets": len(shapes), "animations": [f"bake_{n}" for n in names]}
