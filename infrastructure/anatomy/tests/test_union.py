import math

import numpy as np
import pytest

pytest.importorskip("pymeshlab")
pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import union  # noqa: E402

"""The union op on two overlapping spheres (a body of radius 0.5 at the origin, a part of radius 0.3 at x 0.6): the result is a
closed manifold of the union's volume, the seam lies on the circle where the spheres meet, and the band remesh leaves the rest alone."""

R, r, D = 0.5, 0.3, 0.6
# where the spheres meet: the plane x = SEAM_X, a circle of radius SEAM_R
SEAM_X = (D * D + R * R - r * r) / (2 * D)
SEAM_R = math.sqrt(R * R - SEAM_X * SEAM_X)
BAND = {"centre": [SEAM_X, 0.0, 0.0], "radius": SEAM_R + 0.1}


def union_volume() -> float:
    lens = math.pi * (R + r - D) ** 2 * (D * D + 2 * D * r - 3 * r * r + 2 * D * R + 6 * r * R - 3 * R * R) / (12 * D)
    return 4 / 3 * math.pi * (R ** 3 + r ** 3) - lens


def run_on(tmp_path, params):
    body = trimesh.creation.icosphere(subdivisions=4, radius=R)
    part = trimesh.creation.icosphere(subdivisions=4, radius=r)
    save_glb(tmp_path / "body.glb", np.asarray(body.vertices), np.asarray(body.faces))
    save_glb(tmp_path / "part.glb", np.asarray(part.vertices) + [D, 0.0, 0.0], np.asarray(part.faces))
    progress = []
    job = Job("j", "union", params, ["body.glb", "part.glb"], tmp_path, report=lambda stage, value, maximum: progress.append(stage))
    return union.run(job), job, progress


def test_two_spheres_join_closed_with_the_seam_on_their_circle(tmp_path):
    result, job, progress = run_on(tmp_path, {"part": "head", "band": BAND})
    assert result["part"] == "head" and result["watertight"] is True
    assert job.outputs == ["body.detail.glb"] and progress[-1] == "done"
    v, f = load_mesh(tmp_path / "body.detail.glb")
    assert len(f) == result["triangles"]
    written = trimesh.Trimesh(v, f, process=True)
    assert written.is_watertight
    assert abs(written.volume - union_volume()) / union_volume() < 0.03
    loop = result["seamLoop"]
    assert len(loop) >= 16 and len(set(loop)) == len(loop) and max(loop) < len(v)
    seam = v[loop]
    radial = np.hypot(seam[:, 1], seam[:, 2])
    assert np.all(np.abs(seam[:, 0] - SEAM_X) < 0.03) and np.all(np.abs(radial - SEAM_R) < 0.03)
    assert math.isfinite(result["seamStepM"]) and result["seamStepM"] >= 0
    # outside the band nothing moved: the far poles of both spheres are still there
    assert v[:, 0].max() == pytest.approx(D + r, abs=0.01) and v[:, 0].min() == pytest.approx(-R, abs=0.01)


def test_relax_band_drives_seam_step_below_threshold_without_moving_outside():
    xs, ys = np.meshgrid(np.linspace(-0.05, 0.05, 21), np.linspace(-0.05, 0.05, 21))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(441)], axis=1)
    f = []
    for y in range(20):
        for x in range(20):
            a = y * 21 + x
            f += [[a, a + 1, a + 22], [a, a + 22, a + 21]]
    f = np.array(f)
    centre = np.array([0.0, 0.0, 0.0])
    v[220, 2] = 0.004
    assert union.seam_step(v, f, centre, 0.03) > union.STEP_M
    relaxed = union.relax_band(v, f, centre, 0.03)
    assert union.seam_step(relaxed, f, centre, 0.03) <= union.STEP_M
    outside = np.linalg.norm(v - centre, axis=1) >= 0.03
    assert np.allclose(relaxed[outside], v[outside])


def test_seam_step_is_zero_on_a_flat_grid_and_sees_a_bump():
    xs, ys = np.meshgrid(np.arange(5.0), np.arange(5.0))
    v = np.stack([xs.ravel(), ys.ravel(), np.zeros(25)], axis=1)
    f = []
    for y in range(4):
        for x in range(4):
            a = y * 5 + x
            f += [[a, a + 1, a + 6], [a, a + 6, a + 5]]
    f = np.array(f)
    centre = np.array([2.0, 2.0, 0.0])
    assert union.seam_step(v, f, centre, 1.5) == pytest.approx(0.0, abs=1e-12)
    v[12, 2] = 0.01
    assert union.seam_step(v, f, centre, 1.5) > 0.005


def test_chain_walks_nearest_first():
    points = np.array([[0.0, 0, 0], [3, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert union.chain(points) == [0, 2, 3, 1]


def test_rejects_an_unknown_part_and_a_bad_band(tmp_path):
    with pytest.raises(ValueError, match="part"):
        union.run(Job("j", "union", {"part": "foot", "band": BAND}, [], tmp_path))
    with pytest.raises(ValueError, match="band"):
        union.run(Job("j", "union", {"part": "hand.l", "band": {"centre": [0, 0], "radius": 1}}, [], tmp_path))
