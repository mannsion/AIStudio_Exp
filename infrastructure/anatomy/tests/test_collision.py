"""The collision stop between two capsules on the X axis with a gap at the joint (the origin): the upper one from −GAP to −LENGTH,
the lower one from GAP to LENGTH, both of radius RADIUS. Turning the lower one about Z, they meet when the distance between their
axis segments falls below 2·RADIUS − tolerance; the op's hinge stop must match that angle within one step, both ways. The pair is
round about X, so every swing azimuth stops at the same angle and twisting never collides."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("open3d")
pytest.importorskip("scipy")
trimesh = pytest.importorskip("trimesh")

from anatomy import binding  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import collision  # noqa: E402

GAP = 0.3
LENGTH = 1.0
RADIUS = 0.1
STEP = 2.0


def capsule_on_x(start, end):
    """A capsule whose axis runs from x = start to x = end."""
    mesh = trimesh.creation.capsule(height=abs(end - start), radius=RADIUS, count=[32, 32])
    v = np.asarray(mesh.vertices, np.float64)
    assert abs(np.ptp(v[:, 2]) - (abs(end - start) + 2 * RADIUS)) < 1e-6  # trimesh builds it along Z
    v = v[:, [2, 1, 0]] * [1, 1, -1]  # Z onto X (a proper rotation: swap X and Z, flip the new Z)
    v[:, 0] += (start + end) / 2
    return v, np.asarray(mesh.faces, np.int64)


def pair():
    v1, f1 = capsule_on_x(-LENGTH, -GAP)
    v2, f2 = capsule_on_x(GAP, LENGTH)
    labels = np.concatenate([np.full(len(v1), binding.PROXIMAL), np.full(len(v2), binding.DISTAL)]).astype(np.uint8)
    return np.concatenate([v1, v2]), np.concatenate([f1, f2 + len(v1)]), labels


def geometric_stop(tolerance):
    """The first angle (0.01° resolution) at which the turned axis segment comes nearer than 2·RADIUS − tolerance."""
    a0, a1 = np.array([-GAP, 0.0, 0.0]), np.array([-LENGTH, 0.0, 0.0])
    for theta in np.arange(0.0, 180.0, 0.01):
        r = binding.rotation([0, 0, 1], theta)
        b0, b1 = r @ [GAP, 0.0, 0.0], r @ [LENGTH, 0.0, 0.0]
        # Coplanar segments that do not cross are nearest at an endpoint of one of them.
        d = min(binding.segment_distance(np.array([a0, a1]), b0, b1).min(), binding.segment_distance(np.array([b0, b1]), a0, a1).min())
        if d < 2 * RADIUS - tolerance:
            return float(theta)
    raise AssertionError("The capsules never meet.")


def run_on(tmp_path, **more):
    vertices, faces, labels = pair()
    save_glb(tmp_path / binding.SURFACE, vertices, faces)
    labels.tofile(tmp_path / binding.SEGMENTS)
    params = {"joint": [0.0, 0.0, 0.0], "proximal": [-LENGTH, 0.0, 0.0], "distal": [LENGTH, 0.0, 0.0], "stepDeg": STEP, **more}
    return collision.run(Job("j", "collision_stop", params, [binding.SURFACE, binding.SEGMENTS], tmp_path))


def test_hinge_stop_matches_the_geometric_angle(tmp_path):
    expected = geometric_stop(collision.DEPTH_TOLERANCE * LENGTH)
    assert 120 < expected < 170
    result = run_on(tmp_path, kind="hinge", axis=[0.0, 0.0, 1.0])
    low, high = result["hinge"]
    assert abs(high - expected) <= STEP and abs(-low - expected) <= STEP
    assert [s["direction"] for s in result["samples"]] == [1, -1]


def test_swing_is_round_and_twist_never_collides(tmp_path):
    expected = geometric_stop(collision.DEPTH_TOLERANCE * LENGTH)
    result = run_on(tmp_path, kind="swing-twist")
    low, high = result["swing"]
    assert abs(low - expected) <= STEP and abs(high - expected) <= STEP
    assert result["twist"] == [-180.0, 180.0]
    assert len([s for s in result["samples"] if s["kind"] == "swing"]) == collision.SWING_AZIMUTHS


def test_a_hinge_needs_its_axis(tmp_path):
    with pytest.raises(ValueError):
        run_on(tmp_path, kind="hinge")
