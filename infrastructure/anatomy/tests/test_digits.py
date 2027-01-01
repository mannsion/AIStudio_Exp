import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("scipy")
manifold3d = pytest.importorskip("manifold3d")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import load_mesh, save_glb  # noqa: E402
from anatomy.ops import digits  # noqa: E402

"""The digits op on a made hand (a forearm, an ellipsoid palm, four finger capsules and a thumb): free fingers are counted and
left alone; fingers fused side by side are cut apart along their valleys with round cross-sections; a count that cannot be
met leaves the hand fused and says what it found."""

WRIST = [0.0, 0.0, 0.0]


def capsule(a, b, radius):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    height = float(np.linalg.norm(axis))
    rotation = trimesh.geometry.align_vectors([0, 0, 1], axis / height)
    body = manifold3d.Manifold.cylinder(height, radius, -1.0, 24).transform(np.asarray(rotation, np.float64)[:3, :4])
    body = body.translate(tuple(a))
    return body + manifold3d.Manifold.sphere(radius, 24).translate(tuple(a)) + manifold3d.Manifold.sphere(radius, 24).translate(tuple(b))


def made_hand(spacing, radius):
    """Vertices, faces and the fingertips (four fingers along +Y, the thumb out to +X)."""
    hand = capsule((0, -0.32, 0), (0, -0.02, 0), 0.025)
    hand = hand + manifold3d.Manifold.sphere(1.0, 48).scale((0.04, 0.06, 0.013)).translate((0, 0.05, 0))
    tips = []
    for x in (np.arange(4) - 1.5) * spacing:
        hand = hand + capsule((x, 0.07, 0), (x, 0.16, 0), radius)
        tips.append([float(x), 0.16 + radius, 0.0])
    thumb_base, thumb_end, thumb_radius = np.array([0.03, 0.03, 0]), np.array([0.075, 0.09, 0]), 0.009
    hand = hand + capsule(thumb_base, thumb_end, thumb_radius)
    tips.append((thumb_end + thumb_radius * (thumb_end - thumb_base) / np.linalg.norm(thumb_end - thumb_base)).tolist())
    mesh = hand.refine_to_length(0.0025).to_mesh()
    return np.asarray(mesh.vert_properties, np.float64)[:, :3], np.asarray(mesh.tri_verts, np.int64), tips


def run_on(tmp_path, spacing, radius, expected=5, tips=True):
    vertices, faces, fingertips = made_hand(spacing, radius)
    save_glb(tmp_path / "body.glb", vertices, faces)
    params = {"hands": [{"side": "l", "wrist": WRIST, "tips": fingertips if tips else [], "expected": expected}]}
    progress = []
    job = Job("j", "digits", params, ["body.glb"], tmp_path, report=lambda stage, value, maximum: progress.append(stage))
    return digits.run(job), job, progress, (vertices, faces)


def test_free_fingers_are_counted_and_left_alone(tmp_path):
    result, job, progress, (vertices, faces) = run_on(tmp_path, spacing=0.018, radius=0.007)
    hand = result["hands"][0]
    assert hand["side"] == "l" and hand["expected"] == 5
    assert hand["found"] == 5 and hand["cut"] is False and hand["roundness"] == []
    assert result["watertight"] is True and result["manifold"] is True
    assert job.outputs == ["body.digits.glb"] and progress[-1] == "done"
    v, f = load_mesh(tmp_path / "body.digits.glb")
    assert len(v) == len(vertices) and len(f) == len(faces)


def test_fused_fingers_are_cut_along_their_valleys(tmp_path):
    result, _, _, (vertices, faces) = run_on(tmp_path, spacing=0.013, radius=0.0075)
    hand = result["hands"][0]
    assert hand["cut"] is True, hand["reason"]
    assert hand["found"] == 5 and hand["tips"] == 5
    assert len(hand["roundness"]) == 4 * len(digits.SECTIONS)
    assert min(hand["roundness"]) >= digits.MIN_ROUNDNESS and min(hand["convexity"]) >= digits.MIN_CONVEXITY
    assert result["watertight"] is True and result["manifold"] is True
    v, _ = load_mesh(tmp_path / "body.digits.glb")
    assert len(v) != len(vertices)


def test_a_count_that_cannot_be_met_leaves_the_hand_fused(tmp_path):
    result, _, _, (vertices, faces) = run_on(tmp_path, spacing=0.013, radius=0.0075, expected=6)
    hand = result["hands"][0]
    assert hand["cut"] is False and hand["found"] == 2 and hand["expected"] == 6
    assert "expected" in hand["reason"]
    v, f = load_mesh(tmp_path / "body.digits.glb")
    assert len(v) == len(vertices) and len(f) == len(faces)


def test_persistence_on_a_path():
    # A path 0-1-2-3-4 with heights 0, 2, 1, 3, 0: peaks at 3 (the elder) and 1, which dies at the saddle 2.
    from scipy.sparse import coo_matrix

    rows = np.array([0, 1, 2, 3, 1, 2, 3, 4])
    cols = np.array([1, 2, 3, 4, 0, 1, 2, 3])
    graph = coo_matrix((np.ones(8), (rows, cols)), shape=(5, 5)).tocsr()
    height = np.array([0.0, 2.0, 1.0, 3.0, 0.0])
    found = digits.extremities(graph, height, np.arange(5))
    assert found[0] == (3, 3.0, -1)
    assert (1, 1.0, 2) in found


def test_a_square_section_is_convex_and_less_round_than_a_circle():
    box = trimesh.creation.box(extents=(0.02, 0.02, 0.1))
    loops = digits.section(np.asarray(box.vertices), np.asarray(box.faces, np.int64), np.zeros(3), np.array([0.0, 0.0, 1.0]))
    assert len(loops) == 1
    roundness, convexity = digits.shape_of(loops[0], np.array([0.0, 0.0, 1.0]))
    assert abs(roundness - np.pi / 4) < 1e-6 and abs(convexity - 1) < 1e-6


def test_rejects_a_hand_without_a_side(tmp_path):
    job = Job("j", "digits", {"hands": [{"side": "x", "wrist": WRIST, "tips": [], "expected": 5}]}, ["body.glb"], tmp_path)
    with pytest.raises(ValueError, match="side"):
        digits.run(job)
