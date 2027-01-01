"""The bend test on an 'arm': two tubes meeting at a mitred elbow bent 30° about +Z, their cross-section an ellipse wide along Z
(as an elbow is wide across its hinge). Bending under the quick binding deforms least about the Z line, so among the 24 axes
on the circle round the forearm the winner lies along Z; the binding is 0 on the upper arm, 1 on the forearm and rises across
the band; the intersection counter sees a crossing pair and ignores neighbours."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("scipy")
pytest.importorskip("trimesh")

from anatomy import binding  # noqa: E402
from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import bend  # noqa: E402

BEND_DEG = 30.0
LENGTH = 1.0
SPACING = 0.05
SIDES = 24
WIDE = 0.2
THIN = 0.1
BAND = 0.2
Z = np.array([0.0, 0.0, 1.0])
U = np.array([1.0, 0.0, 0.0])
D = np.array([np.cos(np.radians(BEND_DEG)), np.sin(np.radians(BEND_DEG)), 0.0])


def arm():
    """Vertices, faces, labels and the arc station of every ring (negative on the upper arm)."""
    phi = np.radians(np.arange(SIDES) * 360.0 / SIDES)

    def ring(centre, m, stretch=1.0):
        return centre + (stretch * THIN * np.cos(phi))[:, None] * m + (WIDE * np.sin(phi))[:, None] * Z

    count = int(round(LENGTH / SPACING))
    rings, labels, stations = [], [], []
    for k in range(count):
        s = (count - k) * SPACING
        rings.append(ring(-s * U, np.cross(Z, U)))
        labels.append(binding.BAND if s <= BAND + 1e-9 else binding.PROXIMAL)
        stations.append(-s)
    mitre = binding.unit(U + D)
    rings.append(ring(np.zeros(3), np.cross(Z, mitre), 1 / np.cos(np.radians(BEND_DEG / 2))))
    labels.append(binding.BAND)
    stations.append(0.0)
    for k in range(1, count + 1):
        s = k * SPACING
        rings.append(ring(s * D, np.cross(Z, D)))
        labels.append(binding.BAND if s <= BAND + 1e-9 else binding.DISTAL)
        stations.append(s)
    vertices = np.concatenate(rings + [[-LENGTH * U], [LENGTH * D]])
    vertex_labels = np.concatenate([np.full(SIDES, label) for label in labels] + [[binding.PROXIMAL], [binding.DISTAL]])
    faces = []
    for i in range(len(rings) - 1):
        for k in range(SIDES):
            k1 = (k + 1) % SIDES
            a, b, c, e = i * SIDES + k, (i + 1) * SIDES + k, (i + 1) * SIDES + k1, i * SIDES + k1
            faces += [(a, b, c), (a, c, e)]
    start, end, last = len(rings) * SIDES, len(rings) * SIDES + 1, (len(rings) - 1) * SIDES
    for k in range(SIDES):
        k1 = (k + 1) % SIDES
        faces += [(start, k1, k), (end, last + k, last + k1)]
    return vertices, np.asarray(faces, np.int64), vertex_labels.astype(np.uint8), np.asarray(stations)


def params(**more):
    return {"joint": [0.0, 0.0, 0.0], "proximal": (-LENGTH * U).tolist(), "distal": (LENGTH * D).tolist(), **more}


def write(tmp_path, vertices, faces, labels):
    save_glb(tmp_path / binding.SURFACE, vertices, faces)
    labels.astype(np.uint8).tofile(tmp_path / binding.SEGMENTS)


def test_binding_runs_from_the_upper_arm_to_the_forearm():
    vertices, faces, labels, stations = arm()
    joint, proximal, distal = binding.points(params())
    w = binding.weights(vertices, faces, labels, joint, proximal, distal)
    assert np.all(w[labels == binding.PROXIMAL] == 0) and np.all(w[labels == binding.DISTAL] == 1)
    band = labels == binding.BAND
    assert np.all((w[band] > 0) & (w[band] < 1))
    per_ring = w[: len(stations) * SIDES].reshape(len(stations), SIDES).mean(axis=1)
    inside = (np.abs(stations) <= BAND + 1e-9)
    assert np.all(np.diff(per_ring[inside]) > 0)
    assert abs(per_ring[np.flatnonzero(stations == 0.0)[0]] - 0.5) < 0.1


def test_the_true_hinge_axis_wins(tmp_path):
    vertices, faces, labels, _ = arm()
    write(tmp_path, vertices, faces, labels)
    axes = binding.circle_axes(D, 24, Z)
    progress = []
    job = Job("j", "bend", params(axes=axes.tolist()), [binding.SURFACE, binding.SEGMENTS], tmp_path,
              report=lambda stage, value, maximum: progress.append(stage))
    result = bend.run(job)
    assert len(result["axes"]) == 24 and result["angles"] == [30.0, 60.0, 90.0, 120.0]
    best = np.asarray(result["axes"][result["best"]]["axis"])
    assert abs(best @ Z) > 0.999
    costs = [a["cost"] for a in result["axes"]]
    z_line = min(costs[0], costs[12])
    across = min(costs[6], costs[18])  # the in-plane axes, perpendicular to Z
    assert z_line < across
    assert bend.axis_line_angle(np.asarray(result["axes"][result["second"]]["axis"]), best) > bend.SECOND_APART_DEG
    for entry in result["axes"]:
        assert len(entry["pinch"]) == len(entry["volumeRatio"]) == len(entry["intersections"]) == 4
        assert all(0 < r <= 1.5 for r in entry["volumeRatio"])
    assert progress[-1] == "done"


def test_intersections_count_crossings_not_neighbours():
    vertices = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],             # a flat triangle
        [0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5],  # a triangle piercing it
        [0.1, 0.1, 0.0],                             # with vertices 1 and 2, a neighbour folded onto the flat one
    ], np.float64)
    faces = np.array([[0, 1, 2], [3, 4, 5], [1, 2, 6]], np.int64)
    assert bend.intersecting_pairs(vertices, faces, np.array([0]), np.array([0, 1, 2])) == 1
    assert bend.intersecting_pairs(vertices, faces, np.array([0]), np.array([2])) == 0
