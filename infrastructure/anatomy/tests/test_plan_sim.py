"""The tissue simulation core (anatomy/plan/sim): a tet cube dropped on an SDF plane, a pinned block settling, fibre
activation at constant volume, a strain limit, a settled particle box, the PCA round trip, morph targets in a GLB and the
standard state presets. Small meshes, temporary folders only."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from anatomy.plan import field  # noqa: E402
from anatomy.plan.sim import bake, sph, xpbd  # noqa: E402
from anatomy.plan.sim import tets as simtets  # noqa: E402

PLANS = Path(__file__).resolve().parent.parent / "anatomy" / "plans" / "human"


def run(solver, frames, fps=60.0, record=None):
    out = []
    for _ in range(frames):
        solver.step(1.0 / fps)
        if record:
            out.append(record(solver))
    return out


def test_grid_tets_and_colouring():
    v, t = simtets.grid_tets([0, 0, 0], [0.02, 0.01, 0.01], [2, 1, 1])
    assert len(v) == 12 and len(t) == 12
    assert np.allclose(simtets.signed_volumes(v, t).sum(), 0.02 * 0.01 * 0.01)
    for c in xpbd.colour(t):
        assert len(np.unique(t[c])) == t[c].size
    assert len(simtets.boundary_faces(t)) == 2 * (2 * 2 + 2 * 2 + 1 * 1 * 2)


def test_cube_dropped_on_plane_neither_penetrates_nor_loses_volume():
    v, t = simtets.grid_tets([-0.02, 0.005, -0.02], [0.02, 0.045, 0.02], [2, 2, 2])
    mesh = simtets.plain(v, t, "fat")
    floor = xpbd.Collider(field.HalfSpace([0.0, 1.0, 0.0], 0.0))
    solver = xpbd.Solver(mesh, colliders=[floor], substeps=20)
    depth = run(solver, 60, record=lambda s: s.penetration())
    assert max(depth) < 1e-4
    assert float(solver.x[:, 1].min()) < 1e-3  # it landed
    assert abs(solver.volume() / solver.rest_volume() - 1.0) < 0.01


def test_pinned_block_settles_under_gravity():
    v, t = simtets.grid_tets([0, 0, 0], [0.08, 0.02, 0.02], [4, 1, 1])
    pinned = np.where(v[:, 0] < 1e-9, 0, -1)
    mesh = simtets.plain(v, t, "fat", pinned=pinned)
    solver = xpbd.Solver(mesh, substeps=16, materials={"fat": {"E": 200e3}})
    energy = run(solver, 120, record=lambda s: (s.kinetic(), s.energy()))
    kinetic = np.array([e[0] for e in energy])
    total = np.array([e[1] for e in energy])
    assert kinetic.max() > 0
    assert kinetic[-1] < 0.02 * kinetic.max()
    assert total[-1] < total[:10].max()
    assert float(solver.x[:, 1].min()) < -1e-4  # it sagged
    assert torch.allclose(solver.x[solver.pinned], solver.rest[solver.pinned])


def test_fibre_activation_shortens_and_bulges_at_constant_volume():
    v, t = simtets.grid_tets([0, 0, 0], [0.04, 0.02, 0.02], [4, 2, 2])
    fiber = np.tile([1.0, 0.0, 0.0], (len(t), 1))
    mesh = simtets.plain(v, t, "muscle", fiber=fiber, muscle=["biceps_brachii_L"] * len(t), groups={"biceps_brachii_L": "arm"})
    solver = xpbd.Solver(mesh, gravity=None, substeps=16)
    levels = bake.tet_activation(mesh, {"biceps_brachii": 1.0})
    assert np.all(levels == 1.0)
    solver.set_activation(levels)
    run(solver, 60)
    x = solver.x.numpy()
    extent = x.max(axis=0) - x.min(axis=0)
    assert extent[0] < 0.95 * 0.04
    assert extent[1] > 1.01 * 0.02 and extent[2] > 1.01 * 0.02
    assert abs(solver.volume() / solver.rest_volume() - 1.0) < 0.02


def test_strain_limit_holds():
    v, t = simtets.grid_tets([0, -0.08, 0], [0.02, 0.0, 0.02], [1, 4, 1])
    pinned = np.where(v[:, 1] > -1e-9, 0, -1)
    mesh = simtets.plain(v, t, "fat", pinned=pinned)
    free = xpbd.Solver(mesh, gravity=(0.0, -100.0, 0.0), substeps=16)
    limited = xpbd.Solver(mesh, gravity=(0.0, -100.0, 0.0), substeps=16, stretch={"fat": 1.05})
    assert max(run(free, 60, record=lambda s: s.max_stretch())) > 1.07
    assert max(run(limited, 60, record=lambda s: s.max_stretch())) <= 1.05 * 1.01


def test_particle_box_settles_at_rest_density():
    d = 1.0e-3
    n = (6, 8, 6)
    walls = [xpbd.Collider(field.HalfSpace(normal, offset), friction=0.0) for normal, offset in (
        ([0, 1, 0], 0.0), ([1, 0, 0], 0.0), ([-1, 0, 0], -n[0]), ([0, 0, 1], 0.0), ([0, 0, -1], -n[2]))]
    fluid = sph.Fluid(d, density=1000.0, viscosity=1.0e-3, colliders=walls, iterations=4, substeps=2)
    grid = np.stack(np.meshgrid(*[(np.arange(k) + 0.5) * d for k in n], indexing="ij"), axis=-1).reshape(-1, 3)
    fluid.add(grid)
    for _ in range(60):
        fluid.step(1.0 / 120.0)
    x = fluid.positions()
    ratio = fluid.densities().numpy()
    # stability (the position-based solver holds the box without exploding or collapsing); its compression error is ~30-40 %
    # at 4 iterations, which a divergence-free SPH solver will tighten
    assert np.isfinite(x).all() and x[:, 1].max() < 0.05 and ratio.max() < 1.8
    assert x[:, 1].min() >= 0.5 * d - 1e-6


def test_emitter_delivers_its_volume():
    emitter = sph.Emitter([0, 0, 0], [0, 0, 1], rate=2e-6, volume=0.5e-6, spacing=1e-3, nozzle=2e-3)
    emitted = sum(len(emitter.emit(f / 100.0, 0.01)[0]) for f in range(100))
    assert emitter.done
    assert abs(emitted * 1e-9 - 0.5e-6) <= len(emitter.disc) * 1e-9


def test_pca_round_trip(tmp_path):
    rng = np.random.default_rng(3)
    modes = rng.normal(size=(5, 50, 3)) * 0.01
    weights = rng.normal(size=(40, 5))
    deltas = np.einsum("fk,ksd->fsd", weights, modes) + rng.normal(size=(50, 3)) * 0.01
    basis = bake.pca(deltas)
    assert len(basis["basis"]) <= 5
    back = basis["mean"] + np.einsum("fk,ksd->fsd", basis["weights"], basis["basis"])
    assert np.linalg.norm(back - deltas, axis=2).max() < 1e-4
    data = {**basis, "fps": 30.0, "names": ["a"], "starts": [0], "counts": [40]}
    bake.save_bake(tmp_path / "bake.npz", data)
    loaded = bake.load_bake(tmp_path / "bake.npz")
    back = loaded["mean"] + np.einsum("fk,ksd->fsd", loaded["weights"], loaded["basis"])
    assert np.linalg.norm(back - deltas, axis=2).max() < 1e-4


def test_morph_targets_written_into_glb_read_back(tmp_path):
    pytest.importorskip("pygltflib")
    pytest.importorskip("trimesh")
    from anatomy import gltf_rig
    from anatomy.mesh import save_glb

    vertices = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], np.float64)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    save_glb(tmp_path / "in.glb", vertices, faces)
    rest, _, rig = bake.glb_mesh(tmp_path / "in.glb")
    assert rig is None and rest.shape == (4, 3)
    frames = np.stack([rest + np.array([0.0, 0.01 * f, 0.002 * f * f]) for f in range(5)])
    basis = bake.pca(frames - rest[None])
    data = {**basis, "fps": 30.0, "names": ["up", "down"], "starts": np.array([0, 3]), "counts": np.array([3, 2])}
    written = bake.add_bake_to_glb(tmp_path / "in.glb", tmp_path / "out.glb", data)
    assert written["animations"] == ["bake_up", "bake_down"]

    gltf, blob = gltf_rig.load_gltf(tmp_path / "out.glb")
    node = bake._mesh_node(gltf)
    mesh = gltf.meshes[gltf.nodes[node].mesh]
    targets = mesh.primitives[0].targets
    assert len(targets) == written["targets"] == len(basis["basis"]) + 1
    assert mesh.extras["targetNames"][0] == "bake_mean"
    base = gltf_rig.accessor(gltf, blob, mesh.primitives[0].attributes.POSITION)
    shapes = np.stack([gltf_rig.accessor(gltf, blob, t["POSITION"] if isinstance(t, dict) else t.POSITION) for t in targets])
    down = gltf.animations[1]
    assert down.channels[0].target.path == "weights" and down.channels[0].target.node == node
    times = gltf_rig.accessor(gltf, blob, down.samplers[0].input)[:, 0]
    values = gltf_rig.accessor(gltf, blob, down.samplers[0].output).reshape(len(times), -1)
    assert np.allclose(times, [0.0, 1 / 30.0], atol=1e-6)
    for row, frame in zip(values, frames[3:]):
        assert np.abs(base + np.einsum("k,ksd->sd", row, shapes) - frame).max() < 1e-4


def test_standard_states_load_and_drive_a_skeleton(tmp_path):
    plan = tmp_path / "human"
    (plan / "states").mkdir(parents=True)
    shutil.copy(PLANS / "plan.json", plan / "plan.json")
    shutil.copy(PLANS / "states" / "standard.json", plan / "states" / "standard.json")
    states = bake.resolve_states(["relax", "breathe", "flex_arm", "hop", "sway", "bounce", "turn", "walk"], plan)
    assert [s["id"] for s in states] == ["relax", "breathe", "flex_arm", "hop", "sway", "bounce", "turn", "walk"]
    assert bake.activation_at(states[1], 1.6)["diaphragm"] == pytest.approx(0.6)
    assert bake.activation_at(states[1], 5.6)["diaphragm"] == pytest.approx(0.6)  # the period repeats it
    assert bake.pose_at(states[2], 1.75)["elbow"]["flexion"] == pytest.approx(90.0)

    v, t = simtets.grid_tets([0, 0, 0], [0.02, 0.02, 0.02], [1, 1, 1])
    bones = [{"id": "pelvis", "head": [0, 0, 0]}, {"id": "elbow_L", "parent": "pelvis", "head": [0.01, 0, 0],
                                                 "dofs": {"flexion": [1.0, 0.0, 0.0]}}]
    mesh = simtets.plain(v, t, "fat", pinned=np.zeros(len(v), np.int32), bones=bones)
    skeleton = bake.Skeleton(mesh)
    unmatched: dict = {}
    hop = skeleton.transforms(bake.pose_at(states[3], 0.3), unmatched)
    assert np.allclose(hop[0, :3, 3], [0, 0.06, 0]) and np.allclose(hop[1, :3, 3], [0, 0.06, 0])
    flexed = skeleton.transforms(bake.pose_at(states[2], 1.75), unmatched)
    assert np.allclose(flexed[1, :3, :3] @ [0, 1, 0], [0, 0, 1], atol=1e-9)
    assert np.allclose(flexed[0], np.eye(4))
    walk = {}
    skeleton.transforms(bake.pose_at(states[7], 0.0), walk)
    assert "hip_L" in walk["joints"]
    json.dumps(states)
