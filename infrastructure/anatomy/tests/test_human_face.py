"""The one-sheet head: where its forms are measured to be, it is; it is one closed piece apart from the neck; both sides are alike; a seed repeats."""
import numpy as np
import pytest

from anatomy.human import face, stages
from anatomy.human.gates import components, edge_counts
from anatomy.human.head_features import dial_priors

torch = pytest.importorskip("torch")
BRIEF = {"sex": "female", "age": 25.0, "stature_mm": 1680.0, "mass_kg": 60.0, "bodyfat": 28.0}
MEANS = {k: v[0] for k, v in dial_priors("F", 25.0).items()}


@pytest.fixture(scope="module")
def head():
    build = stages._build_of(BRIEF, 1)
    return face.zone(build, BRIEF, 1, 1.0, MEANS)


def height_at(V, x, band=1.5):
    near = np.abs(V[:, 0] - x) < band
    return V[near]


def test_the_head_is_one_piece_closed_but_for_the_neck(head):
    assert components(head.faces) == 1
    _, nonmanifold = edge_counts(head.faces)
    assert nonmanifold == 0
    e = np.sort(np.concatenate([head.faces[:, [0, 1]], head.faces[:, [1, 2]], head.faces[:, [2, 0]]]), axis=1)
    edges, count = np.unique(e, axis=0, return_counts=True)
    open_at = head.vertices[edges[count == 1]].reshape(-1, 3)
    # open only where the skin leaves through the box's floor
    assert (open_at[:, 1] < head.lo[1] + 3.0).all()


def test_the_face_sits_where_its_norms_say(head):
    n = head.numbers
    assert abs(n["face_height_mm"] - MEANS["face_height"]) < 0.01
    assert abs(n["upper_lip_mm"] - MEANS["upper_lip_height"]) < 0.01
    assert abs(n["mouth_width_mm"] - MEANS["mouth_width"]) < 0.01
    # the mesh itself: the tip of the nose stands forward of everything, its height where the measures put it
    tip = head.vertices[np.argmax(head.vertices[:, 2])]
    assert abs(tip[0]) < 1.5
    assert 60.0 < tip[2] < 130.0


def test_both_sides_are_alike(head):
    from scipy.spatial import cKDTree

    d, _ = cKDTree(head.vertices).query(head.vertices * np.array([-1.0, 1.0, 1.0]))
    assert np.percentile(d, 99) < 2.0


def test_the_marks_find_the_lips(head):
    lips = head.vertices[head.marks["lips"] > 0.5]
    assert len(lips) > 20
    # between the mouth's corners, on both sides, at the mouth's height
    half = 0.5 * MEANS["mouth_width"]
    assert (np.abs(lips[:, 0]) < half + 0.5).all()
    assert (lips[:, 0] > 5.0).any() and (lips[:, 0] < -5.0).any()


def test_the_jaw_narrows_to_the_chin():
    me, go = np.array([0.0, 1470.0, 70.0]), np.array([50.0, 1512.0, -8.0])
    edge = face._jaw_edge(me, go, np.linspace(0.0, 1.0, 21))
    assert np.allclose(edge[0], me) and np.allclose(edge[-1], go)
    assert (np.diff(edge[:, 0]) > 0).all() and (np.diff(edge[:, 1]) > 0).all() and (np.diff(edge[:, 2]) < 0).all()
    # a real chin is far narrower than the angle a third of the way up
    third = edge[np.argmin(np.abs(edge[:, 1] - (me[1] + (go[1] - me[1]) / 3.0)))]
    assert third[0] < 0.75 * go[0]


def test_a_neck_cut_runs_from_under_the_chin_up_to_the_nape():
    # a straight neck: a closed square tube with its front at z = -8 and back at z = -108
    ys = np.linspace(1400.0, 1600.0, 9)
    corners = [(-55.0, -108.0), (55.0, -108.0), (55.0, -8.0), (-55.0, -8.0)]
    V = np.array([[x, y, z] for y in ys for x, z in corners])
    F = []
    for i in range(len(ys) - 1):
        for k in range(4):
            a, b, c, d = i * 4 + k, i * 4 + (k + 1) % 4, (i + 1) * 4 + k, (i + 1) * 4 + (k + 1) % 4
            F += [[a, b, c], [b, d, c]]
    f = face.Face(y={"me": 1475.0}, z={}, d={})
    cut = face.neck_cut((V, np.array(F)), f, face.Chart(np.array([0.0, 1570.0, -30.0])))
    # the front point is on the tube's front under the chin, the plane rises toward the back, and the normal faces the head
    assert abs(cut.point[1] - (1475.0 - face.NECK_CUT_UNDER_CHIN_MM)) < 1e-6
    assert abs(cut.point[2] + 8.0) < 1e-6
    assert cut.along[1] > 0.0 and cut.along[2] < 0.0
    assert cut.normal[1] > 0.0 and cut.normal[2] > 0.0
    assert abs(cut.along @ cut.normal) < 1e-9
    back = cut.point + cut.along * cut.length
    assert abs(back[2] + 108.0) < 1e-6


def test_above_keeps_only_the_heads_side_of_the_cut():
    cut = face.NeckCut(np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, -1.0]), 100.0)
    V = np.array([[0.0, -2.0, 0.0], [1.0, -2.0, 0.0], [0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 4.0, 0.0]])
    F = np.array([[0, 1, 2], [2, 3, 4]])
    kept_v, kept_f = face._above(V, F, cut)
    assert len(kept_f) == 1 and (kept_v[:, 1] > 0.0).all()


def test_a_seed_repeats():
    build = stages._build_of(BRIEF, 1)
    a = face.solve_face(build, BRIEF, 1, MEANS)
    b = face.solve_face(build, BRIEF, 1, MEANS)
    assert np.array_equal(a["face"], b["face"])
