import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("scipy")

from anatomy import flesh  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.ops import modal  # noqa: E402
from anatomy.tets import save_cage  # noqa: E402

"""Modal analysis on a uniform bar clamped at x = 0: its first axial mode matches the analytic fixed–free bar, f = √(E/ρ) / 4L,
and the op reports per region the lowest modes with their Rayleigh damping and a bounded amplitude."""

LENGTH = 0.2
HALF = 0.02


def bar_cage(cells=(10, 2, 2)):
    axes = [np.linspace(0, LENGTH, cells[0] + 1), np.linspace(-HALF, HALF, cells[1] + 1), np.linspace(-HALF, HALF, cells[2] + 1)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    def index(i, j, k):
        return (i * (cells[1] + 1) + j) * (cells[2] + 1) + k

    tets = []
    for i in range(cells[0]):
        for j in range(cells[1]):
            for k in range(cells[2]):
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


def test_first_axial_mode_of_a_bar_matches_the_analytic_one():
    vertices, tets = bar_cage()
    young, density = 3e4, 1000.0
    solver = flesh.FleshSolver(vertices, tets, vertices[:, 0] < 1e-9, np.full(len(tets), young), np.full(len(tets), density),
                               poisson=0.01, gravity=None)
    values, shapes = modal.eigenpairs(solver, 12)
    assert len(values) == 12 and (np.diff(values) >= 0).all() and (values > 0).all()
    np.testing.assert_allclose(shapes[:, solver.fixed], 0)
    mass = solver.nodal_mass
    along = np.einsum("i,ki->k", mass, shapes[:, :, 0] ** 2) / np.einsum("i,kia->k", mass, shapes ** 2)
    axial = int(np.flatnonzero(along > 0.9)[0])
    hz = np.sqrt(values[axial]) / (2 * np.pi)
    analytic = np.sqrt(young / density) / (4 * LENGTH)
    assert hz == pytest.approx(analytic, rel=0.1)
    # Lumped-mass orthonormality.
    flat = shapes.reshape(len(values), -1)
    gram = (flat * np.repeat(mass, 3)) @ flat.T
    np.testing.assert_allclose(gram, np.eye(len(values)), atol=1e-5)


def test_op_reports_soft_regions(tmp_path):
    vertices, tets = bar_cage(cells=(10, 4, 4))
    depth = np.abs(vertices[tets].mean(axis=1)[:, 1:]).max(axis=1)
    region = np.where(depth < 0.01, 1, 0).astype(np.uint8)
    save_cage(tmp_path / "cage.npz", {
        "vertices": vertices, "tets": tets, "tetBone": np.zeros(len(tets), np.int32), "tetRegion": region,
        "pinnedBone": np.where(vertices[:, 0] < 1e-9, 0, -1).astype(np.int32), "embedTet": np.array([0]),
        "embedBary": np.array([[0.25] * 4]), "boneCapsules": np.array([[0, 0, 0, LENGTH, 0, 0, 0.005]]),
        "boneIds": np.array(["bar"]),
    })
    progress = []
    job = Job("j", "modal", {"regions": ["fat", "muscle", "bar"], "stiffness": {"fat": 1.5}}, ["cage.npz"], tmp_path,
              report=lambda stage, value, maximum: progress.append(stage))
    result = modal.run(job)
    assert progress[-1] == "done" and job.outputs == []
    hz = np.array(result["frequencies"])
    assert len(hz) == modal.COUNT and (np.diff(hz) >= 0).all() and (hz > 0).all()
    assert result["unstable"] == 0
    assert [r["region"] for r in result["regions"]] == ["fat", "muscle", "bar"]
    for entry in result["regions"]:
        assert len(entry["modes"]) == modal.PER_REGION
        assert [m["hz"] for m in entry["modes"]] == sorted(m["hz"] for m in entry["modes"])
        for mode in entry["modes"]:
            omega = 2 * np.pi * mode["hz"]
            assert mode["damping"] == pytest.approx(flesh.RAYLEIGH_ALPHA / (2 * omega) + flesh.RAYLEIGH_BETA * omega / 2)
            assert 0 <= mode["share"] <= 1 + 1e-9
            assert mode["amplitude"] is not None and 0 <= mode["amplitude"] < np.inf
    with pytest.raises(ValueError, match="neither a tissue region"):
        modal.run(Job("j", "modal", {"regions": ["belly"]}, ["cage.npz"], tmp_path))
