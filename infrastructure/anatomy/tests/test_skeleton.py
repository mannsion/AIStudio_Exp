"""The skeleton op on a synthetic star body (a capsule trunk, two horizontal capsule arms, two capsule legs below and a sphere
head, smooth-unioned and marched): the three computations find the shoulder and hip junctions where they are and agree, the
graph has four limbs and a head, and every vertex lies on an arc, the arm's vertices on the arm's."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("potpourri3d")
measure = pytest.importorskip("skimage.measure")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import skeleton  # noqa: E402

SHOULDER = 0.4
ENDS = {"arm.r": (0.95, 0.4, 0.0), "arm.l": (-0.95, 0.4, 0.0), "leg.r": (0.11, -1.45, 0.0), "leg.l": (-0.11, -1.45, 0.0),
        "head": (0.0, 0.75, 0.0)}


def capsule(p, a, b, r):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    pa, ba = p - a, b - a
    h = np.clip((pa @ ba) / (ba @ ba), 0.0, 1.0)
    return np.linalg.norm(pa - h[..., None] * ba, axis=-1) - r


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def march(sdf, lo, hi, step):
    axes = [np.arange(lo[i], hi[i] + step, step) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    vertices, faces, _, _ = measure.marching_cubes(sdf(grid), 0.0, spacing=(step, step, step))
    return vertices + np.asarray(lo, np.float64), faces.astype(np.int64)


def star_sdf(p):
    d = capsule(p, (0, -0.45, 0), (0, 0.45, 0), 0.18)
    parts = [
        capsule(p, (0, SHOULDER, 0), (0.95, SHOULDER, 0), 0.07),
        capsule(p, (0, SHOULDER, 0), (-0.95, SHOULDER, 0), 0.07),
        capsule(p, (0.11, -0.5, 0), (0.11, -1.45, 0), 0.07),
        capsule(p, (-0.11, -0.5, 0), (-0.11, -1.45, 0), 0.07),
        np.linalg.norm(p - np.array([0.0, 0.75, 0.0]), axis=-1) - 0.17,
    ]
    for part in parts:
        d = smin(d, part, 0.04)
    return d


def star():
    return march(star_sdf, (-1.1, -1.6, -0.3), (1.1, 1.0, 0.3), 0.02)


def test_min_curvature_of_a_sphere_is_its_inverse_radius_whatever_the_winding():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
    v, f = np.asarray(sphere.vertices), np.asarray(sphere.faces, np.int64)
    for faces in (f, f[:, [0, 2, 1]]):
        kmin = skeleton.min_curvature(v, skeleton.orient(v, faces))
        assert abs(float(np.median(kmin)) - 2.0) < 0.1


def test_the_star_has_four_limbs_and_agreeing_junctions(tmp_path):
    vertices, faces = star()
    save_glb(tmp_path / "body.glb", vertices, faces)
    v, _ = load_mesh(tmp_path / "body.glb")
    progress = []
    job = Job("j", "skeleton", {"root": [0.0, -0.1, 0.0]}, ["body.glb"], tmp_path,
              report=lambda stage, value, maximum: progress.append(stage))
    result = skeleton.run(job)
    height = float(np.ptp(v[:, 1]))

    assert result["limbs"] == 4
    kinds = [node["kind"] for node in result["nodes"]]
    assert kinds.count("root") == 1 and kinds.count("junction") == 2 and kinds.count("leaf") == 5
    assert result["nodes"][result["root"]]["kind"] == "root"
    assert len(result["junctions"]["reeb"]) == 2 and len(result["junctions"]["mcf"]) == 2
    assert len(result["junctions"]["concavity"]) == 2
    assert result["junctionSpread"] < 0.06
    heights = sorted(p[1] for p in result["junctions"]["reeb"])
    assert abs(heights[1] - SHOULDER) < 0.06 * height and abs(heights[0] - (-0.6)) < 0.08 * height

    leaves = [np.asarray(n["position"]) for n in result["nodes"] if n["kind"] == "leaf"]
    for name, end in ENDS.items():
        assert min(np.linalg.norm(leaf - end) for leaf in leaves) < 0.35, name

    assert len(result["arcs"]) == len(result["nodes"]) - 1
    for arc in result["arcs"]:
        assert len(arc["centreline"]) == len(arc["radii"]) >= 2 and arc["length"] > 0
        assert all(r > 0 for r in arc["radii"])

    assert job.outputs == ["vertex-arc.u32"] and progress[-1] == "done"
    assert result["vertexArc"] == {"file": "vertex-arc.u32", "dtype": "u32", "shape": [len(v)]}
    arc = np.fromfile(tmp_path / "vertex-arc.u32", dtype="<u4")
    assert len(arc) == len(v) and np.all(arc < len(result["arcs"]))
    for side in (1, -1):
        on_arm = side * v[:, 0] > 0.6
        ids = np.unique(arc[on_arm])
        assert len(ids) == 1
        tip = result["nodes"][result["arcs"][int(ids[0])]["to"]]
        assert tip["kind"] == "leaf" and side * tip["position"][0] > 0.5
    left = np.unique(arc[v[:, 0] < -0.6])
    right = np.unique(arc[v[:, 0] > 0.6])
    assert left[0] != right[0]


def test_needs_a_root(tmp_path):
    vertices, faces = trimesh.creation.icosphere(subdivisions=2).vertices, trimesh.creation.icosphere(subdivisions=2).faces
    save_glb(tmp_path / "body.glb", vertices, faces)
    with pytest.raises(ValueError):
        skeleton.run(Job("j", "skeleton", {}, ["body.glb"], tmp_path))
