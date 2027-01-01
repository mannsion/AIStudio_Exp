import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("scipy")

from anatomy import flesh  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.ops import passive  # noqa: E402

"""The flesh solve on a small cube cage (Freudenthal tets): pins that translate carry the cube along unchanged, a cantilever
sags smoothly under gravity, a stretch keeps its volume at ν 0.49, one factorisation serves every pose, and the passive op
turns a rotated bone into a rotated, embedded surface."""

SIZE = 0.1
CELLS = 4


def cube_cage(cells=CELLS, size=SIZE):
    g = np.linspace(0, size, cells + 1)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    def index(i, j, k):
        return (i * (cells + 1) + j) * (cells + 1) + k

    tets = []
    for i in range(cells):
        for j in range(cells):
            for k in range(cells):
                for order in permutations(range(3)):
                    corner = [0, 0, 0]
                    path = [index(i, j, k)]
                    for axis in order:
                        corner[axis] += 1
                        path.append(index(i + corner[0], j + corner[1], k + corner[2]))
                    tets.append(path)
    tets = np.array(tets, np.int64)
    e = vertices[tets[:, 1:]] - vertices[tets[:, :1]]
    flip = np.linalg.det(e) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return vertices, tets


def solver_for(pinned, gravity=None, young=3e4, density=1000.0):
    vertices, tets = cube_cage()
    m = len(tets)
    return flesh.FleshSolver(vertices, tets, pinned(vertices), np.full(m, young), np.full(m, density), poisson=0.49,
                             gravity=gravity)


def test_translated_pins_carry_the_cube_and_reuse_the_factor():
    solver = solver_for(lambda v: v[:, 0] < 1e-9, gravity=flesh.GRAVITY)
    factor = solver.factor
    rest = solver.rest[solver.fixed]
    sagged = solver.solve(rest, iterations=400)
    shift = np.array([0.0, 0.01, 0.02])
    moved = solver.solve(rest + shift, iterations=400)
    assert solver.factor is factor and solver.factorizations == 1
    assert sagged.converged and moved.converged
    np.testing.assert_allclose(moved.positions, sagged.positions + shift, atol=1e-6)
    # The cantilever hangs: the free end is lowest and every layer along x sits lower than the one before.
    drop = sagged.positions[:, 1] - solver.rest[:, 1]
    layers = [drop[np.isclose(solver.rest[:, 0], x)].mean() for x in np.linspace(0, SIZE, CELLS + 1)]
    assert layers[0] == 0 and all(b < a for a, b in zip(layers, layers[1:]))
    assert -0.02 < layers[-1] < -1e-4
    assert np.abs(sagged.volume_ratio - 1).max() < 0.02


def test_stretch_keeps_volume_at_nu_049():
    solver = solver_for(lambda v: (v[:, 0] < 1e-9) | (v[:, 0] > SIZE - 1e-9))
    rest = solver.rest[solver.fixed]
    target = rest.copy()
    target[rest[:, 0] > SIZE / 2, 0] += 0.05 * SIZE
    solution = solver.solve(target, iterations=400)
    assert solution.converged
    # §13.5 gates a region's volume (0.98–1.02); single linear tets at the clamped faces, which cannot narrow, may stray further.
    deformed = solver.volume * solution.volume_ratio
    assert abs(deformed.sum() / solver.volume.sum() - 1) < 0.02
    assert np.abs(solution.volume_ratio - 1).max() < 0.05
    # The middle of the bar narrows (lateral contraction) and its x displacement grows smoothly from one clamp to the other.
    u = solution.positions[:, 0] - solver.rest[:, 0]
    layers = [u[np.isclose(solver.rest[:, 0], x)].mean() for x in np.linspace(0, SIZE, CELLS + 1)]
    assert all(b > a for a, b in zip(layers, layers[1:]))
    middle = np.isclose(solver.rest[:, 0], SIZE / 2) & np.isclose(solver.rest[:, 1], SIZE)
    assert solution.positions[middle, 1].mean() < SIZE


def test_energy_gradient_matches_finite_differences():
    solver = solver_for(lambda v: v[:, 0] < 1e-9, gravity=flesh.GRAVITY)
    rng = np.random.default_rng(1)
    x = solver.rest + rng.normal(scale=0.003, size=solver.rest.shape)
    fibres = np.tile([1.0, 0.0, 0.0], (len(solver.tets), 1))
    activation = rng.uniform(0, 1, len(solver.tets))
    _, grad, _ = solver.energy(x, activation, fibres)
    h = 1e-7
    for vertex, axis in [(30, 0), (77, 1), (124, 2)]:
        plus, minus = x.copy(), x.copy()
        plus[vertex, axis] += h
        minus[vertex, axis] -= h
        numeric = (solver.energy(plus, activation, fibres)[0] - solver.energy(minus, activation, fibres)[0]) / (2 * h)
        assert numeric == pytest.approx(grad[vertex, axis], rel=1e-4, abs=1e-9)


def test_activation_shortens_the_fibres():
    pinned = lambda v: v[:, 0] < 1e-9  # noqa: E731
    solver = solver_for(pinned)
    rest = solver.rest[solver.fixed]
    fibres = np.tile([1.0, 0.0, 0.0], (len(solver.tets), 1))
    relaxed = solver.solve(rest)
    flexed = solver.solve(rest, activation=np.full(len(solver.tets), 0.01), fibres=fibres, iterations=400)
    tip = np.isclose(solver.rest[:, 0], SIZE)
    assert relaxed.iterations == 0
    assert flexed.positions[tip, 0].mean() < SIZE - 1e-4


def test_pose_transforms_chain_rotates_about_heads():
    bones = [
        {"id": "upper", "parent": "", "head": [0, 0, 0], "tail": [1, 0, 0], "radius": 0.1},
        {"id": "lower", "parent": "upper", "head": [1, 0, 0], "tail": [2, 0, 0], "radius": 0.1},
    ]
    quarter = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # 90° about +Z
    world = flesh.pose_transforms(bones, {"upper": quarter, "lower": quarter})
    tip = world[1] @ np.array([2.0, 0, 0, 1])
    elbow = world[0] @ np.array([1.0, 0, 0, 1])
    np.testing.assert_allclose(elbow[:3], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(tip[:3], [-1, 1, 0], atol=1e-12)
    np.testing.assert_allclose(flesh.pose_transforms(bones, {}), np.tile(np.eye(4), (2, 1, 1)))
    with pytest.raises(ValueError, match="not a bone"):
        flesh.pose_transforms(bones, {"hand": quarter})


def write_cage(path, vertices, tets, pinned_bone, embed_tet, embed_bary):
    np.savez(path, vertices=vertices, tets=tets, tetBone=np.zeros(len(tets), np.int32),
             tetRegion=np.ones(len(tets), np.uint8), pinnedBone=pinned_bone.astype(np.int32), embedTet=embed_tet,
             embedBary=embed_bary, boneCapsules=np.zeros((1, 7)))


def test_passive_op_rotates_the_embedded_surface(tmp_path):
    vertices, tets = cube_cage()
    pinned_bone = np.where(vertices[:, 0] < 1e-9, 0, -1)
    embed_tet = np.arange(0, len(tets), 7)
    embed_bary = np.tile([0.1, 0.2, 0.3, 0.4], (len(embed_tet), 1))
    write_cage(tmp_path / "cage.npz", vertices, tets, pinned_bone, embed_tet, embed_bary)
    angle = np.radians(30)
    params = {
        "bones": [{"id": "root", "parent": "", "head": [0, 0.05, 0.05], "tail": [-0.1, 0.05, 0.05], "radius": 0.02}],
        "poses": [{"id": "rest", "rotations": {}},
                  {"id": "turn", "rotations": {"root": [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]}}],
        "gravity": False,
        "iterations": 500,
    }
    progress = []
    job = Job("j", "passive", params, ["cage.npz"], tmp_path, report=lambda stage, value, maximum: progress.append(stage))
    result = passive.run(job)
    assert job.outputs == ["passive.f32"] and progress[-1] == "done"
    out = np.fromfile(tmp_path / "passive.f32", dtype="<f4").reshape(2, len(embed_tet), 3)
    surface = flesh.embed(vertices, tets, embed_tet, embed_bary)
    np.testing.assert_allclose(out[0], surface, atol=1e-6)
    r = flesh.quaternion_matrix(params["poses"][1]["rotations"]["root"])
    head = np.array(params["bones"][0]["head"])
    np.testing.assert_allclose(out[1], (surface - head) @ r.T + head, atol=1e-4)
    assert [p["id"] for p in result["poses"]] == ["rest", "turn"]
    assert result["poses"][0]["iterations"] == 0
    turn = result["poses"][1]["volumeRatio"]
    assert 0.999 < turn["min"] <= turn["max"] < 1.001
    assert result["factorMs"] > 0 and result["solveMs"] > 0


def test_passive_op_rejects_a_pin_to_a_missing_bone(tmp_path):
    vertices, tets = cube_cage(cells=1)
    write_cage(tmp_path / "cage.npz", vertices, tets, np.where(vertices[:, 0] < 1e-9, 3, -1), np.array([0]),
               np.array([[0.25] * 4]))
    params = {"bones": [{"id": "root", "parent": "", "head": [0, 0, 0], "tail": [1, 0, 0], "radius": 0.1}],
              "poses": [{"id": "rest", "rotations": {}}]}
    with pytest.raises(ValueError, match="not in the bone list"):
        passive.run(Job("j", "passive", params, ["cage.npz"], tmp_path))


def test_active_energy_is_the_integrated_hill_curve():
    solver = solver_for(lambda v: v[:, 0] < 1e-9)
    m = len(solver.tets)
    fibres = np.tile([1.0, 0.0, 0.0], (m, 1))
    for stretch in (0.8, 1.0, 1.15):
        x = solver.rest * [stretch, 1.0, 1.0]
        passive_only = solver.energy(x)[0]
        active = solver.energy(x, np.full(m, 0.5), fibres, sigma_max=2e4)[0] - passive_only
        expected = 0.5 * 2e4 * solver.volume.sum() * float(flesh._hill_integral(np.array([stretch]))[0])
        assert active == pytest.approx(expected, rel=1e-9, abs=1e-15)
    # A fibre across the stretch does not feel it.
    across = np.tile([0.0, 1.0, 0.0], (m, 1))
    x = solver.rest * [1.2, 1.0, 1.0]
    assert solver.energy(x, np.ones(m), across)[0] == pytest.approx(solver.energy(x)[0], rel=1e-12)
    assert flesh.hill(np.array([1.0]))[0] == 1 and flesh.hill(np.array([0.7, 1.3])) == pytest.approx([np.exp(-1)] * 2)


def test_sigma_max_per_tet_matches_the_gradient_and_the_scalar():
    solver = solver_for(lambda v: v[:, 0] < 1e-9)
    m = len(solver.tets)
    rng = np.random.default_rng(4)
    x = solver.rest + rng.normal(scale=0.003, size=solver.rest.shape)
    fibres = rng.normal(size=(m, 3))
    activation = rng.uniform(0, 1, m)
    same = solver.energy(x, activation, fibres, sigma_max=np.full(m, 1e4))
    assert same[0] == pytest.approx(solver.energy(x, activation, fibres, sigma_max=1e4)[0], rel=1e-12)
    sigma = rng.uniform(0.5e4, 2e4, m)
    _, grad, _ = solver.energy(x, activation, fibres, sigma)
    h = 1e-7
    for vertex, axis in [(31, 2), (62, 0), (93, 1)]:
        plus, minus = x.copy(), x.copy()
        plus[vertex, axis] += h
        minus[vertex, axis] -= h
        numeric = (solver.energy(plus, activation, fibres, sigma)[0] - solver.energy(minus, activation, fibres, sigma)[0]) / (2 * h)
        assert numeric == pytest.approx(grad[vertex, axis], rel=1e-4, abs=1e-9)
    with pytest.raises(ValueError, match="per tet"):
        solver.energy(x, activation[:-1], fibres)


def test_activation_contracts_more_with_more_effort():
    solver = solver_for(lambda v: v[:, 0] < 1e-9)
    m = len(solver.tets)
    rest = solver.rest[solver.fixed]
    fibres = np.tile([1.0, 0.0, 0.0], (m, 1))
    tip = np.isclose(solver.rest[:, 0], SIZE)
    ends = [solver.solve(rest, activation=np.full(m, a), fibres=fibres, sigma_max=3e3, iterations=400).positions[tip, 0].mean()
            for a in (0.25, 0.5, 1.0)]
    assert SIZE > ends[0] > ends[1] > ends[2]


def test_rayleigh_damping_and_region_stiffness():
    omega = np.array([2 * np.pi * 2, 2 * np.pi * 12])
    expected = flesh.RAYLEIGH_ALPHA / (2 * omega) + flesh.RAYLEIGH_BETA * omega / 2
    np.testing.assert_allclose(flesh.damping_ratio(omega), expected)
    assert flesh.damping_ratio(np.array([0.0]))[0] == np.inf
    young = np.array([1.0, 2.0, 3.0, 4.0])
    regions = np.array([0, 1, 2, 1])
    np.testing.assert_allclose(flesh.scale_stiffness(young, regions, {"muscle": 2, "deep": 0.5}), [1.0, 4.0, 1.5, 8.0])
    np.testing.assert_allclose(flesh.scale_stiffness(young, regions, None), young)
    with pytest.raises(ValueError, match="not a region"):
        flesh.scale_stiffness(young, regions, {"bone": 2})
    with pytest.raises(ValueError, match="positive"):
        flesh.scale_stiffness(young, regions, {"fat": 0})
    solver = solver_for(lambda v: v[:, 0] < 1e-9, density=1000.0)
    assert solver.nodal_mass.sum() == pytest.approx(1000.0 * SIZE ** 3)
    assert solver.stiffness.shape == (len(solver.free_dofs), len(solver.free_dofs))
