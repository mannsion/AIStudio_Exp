import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import skull  # noqa: E402

"""The skull op on a sphere head (radius 0.1 m at y 1.6): landmarks on its front, the depths reached exactly at their vertices and
bounded between them, the skull inside the skin, the condyles where the offsets put them, the jaw weight 1 at the chin and 0 at
the brow, a rigid pivot inside the search box and the disagreement measured as the condyle pivot's distance from that axis."""

R = 0.1
CENTRE = np.array([0.0, 1.6, 0.0])


def on_sphere(direction):
    d = np.asarray(direction, np.float64)
    return (CENTRE + R * d / np.linalg.norm(d)).tolist()


LANDMARKS = {
    "chin": on_sphere([0, -0.8, 0.6]),
    "lip.lower": on_sphere([0, -0.5, 0.85]),
    "lip.upper": on_sphere([0, -0.3, 0.95]),
    "nose": on_sphere([0, 0, 1]),
    "brow.l": on_sphere([0.3, 0.45, 0.85]),
    "brow.r": on_sphere([-0.3, 0.45, 0.85]),
    "eye.l": on_sphere([0.35, 0.2, 0.9]),
    "eye.r": on_sphere([-0.35, 0.2, 0.9]),
    "ear.l": on_sphere([1, 0, 0]),
    "ear.r": on_sphere([-1, 0, 0]),
}
DEPTHS = {"chin": 0.008, "lip.lower": 0.013, "lip.upper": 0.012, "brow.l": 0.0065, "brow.r": 0.0065}


def params(**over):
    base = {
        "mesh": "surface.glb", "landmarks": LANDMARKS, "depths": DEPTHS,
        "ears": {"l": LANDMARKS["ear.l"], "r": LANDMARKS["ear.r"]},
        "condyle": {"forwardM": 0.012, "downM": 0.004, "medialM": 0.015},
        "jaw": {"chin": "chin", "moving": ["chin", "lip.lower"], "still": ["eye.l", "eye.r", "ear.l", "ear.r", "nose", "brow.l", "brow.r", "lip.upper"], "dropM": 0.02},
        "search": {"y": [1.52, 1.62], "z": [-0.02, 0.04], "stepM": 0.004},
    }
    base.update(over)
    return base


def run_on(tmp_path, p=None):
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=R)
    save_glb(tmp_path / "surface.glb", np.asarray(sphere.vertices) + CENTRE, np.asarray(sphere.faces))
    job = Job("j", "skull", p or params(), ["surface.glb"], tmp_path)
    return skull.run(job), job


def read(tmp_path, ref):
    return np.frombuffer((tmp_path / ref["file"]).read_bytes(), "<f4").reshape(ref["shape"])


def test_depths_hold_at_landmarks_and_stay_between_them(tmp_path):
    result, job = run_on(tmp_path)
    assert sorted(job.outputs) == ["jaw.f32", "skull.f32"]
    for name, depth in DEPTHS.items():
        assert result["landmarkDepths"][name] == pytest.approx(depth, abs=1e-9)
    bone = read(tmp_path, result["skull"]).astype(np.float64)
    skin = read(tmp_path, result["jawWeight"])[:, :3].astype(np.float64)
    moved = np.linalg.norm(skin - bone, axis=1)
    assert moved.min() >= min(DEPTHS.values()) - 1e-5 and moved.max() <= max(DEPTHS.values()) + 1e-5
    # inward: the skull is nearer the head's centre than the skin
    assert np.all(np.linalg.norm(bone - CENTRE, axis=1) < np.linalg.norm(skin - CENTRE, axis=1))


def test_jaw_weight_runs_from_chin_to_brow(tmp_path):
    result, _ = run_on(tmp_path)
    table = read(tmp_path, result["jawWeight"]).astype(np.float64)
    skin, weight = table[:, :3], table[:, 3]
    at = lambda name: weight[int(np.argmin(np.linalg.norm(skin - LANDMARKS[name], axis=1)))]
    assert at("chin") == pytest.approx(1.0) and at("brow.l") == pytest.approx(0.0)
    assert weight.min() >= 0 and weight.max() <= 1


def test_condyles_and_the_two_axes(tmp_path):
    result, _ = run_on(tmp_path)
    l, r = np.array(result["condyles"]["l"]), np.array(result["condyles"]["r"])
    np.testing.assert_allclose(l, [R - 0.015, 1.6 - 0.004, 0.012], atol=1e-9)
    np.testing.assert_allclose(r, [-R + 0.015, 1.6 - 0.004, 0.012], atol=1e-9)
    np.testing.assert_allclose(result["condyleAxis"]["axis"], [1, 0, 0], atol=1e-9)
    pivot = np.array(result["rigidAxis"]["pivot"])
    assert 1.52 - 1e-9 <= pivot[1] <= 1.62 + 1e-9 and -0.02 - 1e-9 <= pivot[2] <= 0.04 + 1e-9
    expected = float(np.hypot(*(np.array(result["condyleAxis"]["pivot"])[1:] - pivot[1:])))
    assert result["disagreementM"] == pytest.approx(expected, abs=1e-9)


def test_rigid_pivot_prefers_the_pivot_nearest_the_band():
    skin = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.01]])
    weight = np.array([0.5, 0.5])
    pivot, _ = skull.rigid_pivot(skin, weight, np.array([0.0, -0.1, 0.05]), np.array([1.0, 0, 0]), 0.0,
                                 np.array([-0.05, 0.0, 0.05]), np.array([0.0, 0.01]), 0.02)
    assert pivot[1] == 0.0


def test_weld_closes_seams():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float64)
    f = np.array([[0, 1, 2], [3, 5, 4]])
    wv, wf = skull.weld(v, f)
    assert len(wv) == 4 and len(np.unique(wf)) == 4


def test_rejects_a_depth_without_a_landmark(tmp_path):
    with pytest.raises(ValueError, match="not a landmark"):
        run_on(tmp_path, params(depths={"pogonion": 0.01}))


def test_rejects_a_depth_beyond_the_tables(tmp_path):
    with pytest.raises(ValueError, match="depths.chin"):
        run_on(tmp_path, params(depths={"chin": 0.2}))
