"""The `weights` op's core: the twist and volume helpers placed from the joints, the per-vertex caps, the finger leak test, the
skinned GLB written onto an unskinned body, and the bounded biharmonic solve on a two-finger hand that leaks nothing."""

import numpy as np
import pytest

from anatomy.ops import weights as op  # noqa: E402


def frame(origin):
    m = np.eye(4)
    m[:3, 3] = origin
    return m.tolist()


class Arm:
    """A deform skeleton (anatomy.plan.rig.Deform's fields) of one left arm: thorax root, shoulder, elbow, wrist."""
    ids = ["thorax", "glenohumeral_L", "humeroulnar_L", "wrist_L"]
    bases = ["thorax", "glenohumeral", "humeroulnar", "wrist"]
    bones = ["thorax", "humerus_L", "ulna_L", "hand_L"]
    parents = [-1, 0, 1, 2]
    members = [["thorax"], ["humerus_L"], ["ulna_L"], ["hand_L"]]

    def children(self):
        kids = [[] for _ in self.ids]
        for i, p in enumerate(self.parents):
            if p >= 0:
                kids[p].append(i)
        return kids


def arm_skeleton():
    origins = {"thorax": [0, 0, 0], "humerus_L": [200, 0, 0], "ulna_L": [500, 0, 0], "hand_L": [750, 0, 0]}
    return {
        "schema": op.SKELETON_SCHEMA,
        "bones": {b: {"frame": frame(o)} for b, o in origins.items()},
        "joints": {"humeroulnar_L": {"center": [500, 0, 0], "frame": frame([500, 0, 0])},
                   "wrist_L": {"center": [750, 0, 0], "frame": frame([750, 0, 0])}},
        "landmarks": {"hand_L.tip": [930, 0, 0], "hand_L.base": [770, 0, 0]},
    }


def test_helpers_are_placed_from_the_joints():
    skin = np.array([[x, y, 0.0] for x in np.linspace(0, 950, 96) for y in (-40.0, 40.0)])
    handles = op.handles_of(arm_skeleton(), Arm(), [None, "L", "L", "L"], skin)
    by = {h.id: h for h in handles}
    assert [h.id for h in handles[:4]] == Arm.ids
    upper, twist = by["glenohumeral_L"], by["twist_upperarm_L"]
    assert twist.kind == "twist" and twist.parent == 1
    np.testing.assert_allclose(upper.head, [200, 0, 0])
    np.testing.assert_allclose(twist.head, [350, 0, 0])
    assert by["twist_forearm_L"].of == "humeroulnar_L"  # no radioulnar group: the ulna's segment is the forearm
    elbow, wrist = by["volume_elbow_L"], by["volume_wrist_L"]
    np.testing.assert_allclose(elbow.head, [500, 0, 0])
    np.testing.assert_allclose(elbow.tail, [500, 0, 0])
    assert elbow.parent == 1 and wrist.parent == 2
    # every other handle is clipped out of the elbow's ball (half the 40 mm to the skin)
    assert np.linalg.norm(twist.tail - [500, 0, 0]) == pytest.approx(20, abs=1e-6)
    assert np.linalg.norm(by["humeroulnar_L"].head - [500, 0, 0]) == pytest.approx(20, abs=1e-6)
    np.testing.assert_allclose(by["wrist_L"].tail, [850, 0, 0])  # a leaf ends at its landmarks' centre


def test_clip_out_moves_only_an_end_inside_the_ball():
    head, tail = op.clip_out(np.zeros(3), np.array([10.0, 0, 0]), np.zeros(3), 2.0)
    np.testing.assert_allclose(head, [2, 0, 0])
    np.testing.assert_allclose(tail, [10, 0, 0])
    head, tail = op.clip_out(np.zeros(3), np.array([10.0, 0, 0]), np.array([10.0, 0, 0]), 3.0)
    np.testing.assert_allclose(tail, [7, 0, 0])
    head, tail = op.clip_out(np.zeros(3), np.array([1.0, 0, 0]), np.zeros(3), 5.0)
    np.testing.assert_allclose(tail, [1, 0, 0])


def test_caps_keep_the_strongest_and_renormalise():
    rng = np.random.default_rng(3)
    W = rng.random((200, 20)) ** 4
    face = np.arange(200) % 3 == 0
    joints, weights = op.cap_weights(W, face, 8, 12)
    assert joints.shape == weights.shape == (200, 12)
    used = (weights > 0).sum(axis=1)
    assert used[~face].max() <= 8 and used[face].max() <= 12 and used[face].max() > 8
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-9)
    assert (np.diff(weights, axis=1) <= 1e-12).all()
    assert (weights[weights > 0] >= op.PRUNE).all()
    strongest = W.argmax(axis=1)
    assert (joints[:, 0] == strongest).all()


def two_finger_handles():
    """mm: a palm handle and two fingers of two bones each (left index L2 and middle L3), fingers along +Y."""
    def handle(i, parent, head, tail, finger):
        return op.Handle(i, parent, "group", i, np.array(head, float), np.array(tail, float), np.asarray(frame(head)), finger)

    return [handle("palm", -1, [0, -35, 0], [0, 20, 0], None),
            handle("mcp2_L", 0, [-16, 25, 0], [-16, 65, 0], "L2"), handle("pip2_L", 1, [-16, 65, 0], [-16, 105, 0], "L2"),
            handle("mcp3_L", 0, [16, 25, 0], [16, 65, 0], "L3"), handle("pip3_L", 3, [16, 65, 0], [16, 105, 0], "L3")]


def test_a_finger_bones_weight_on_another_finger_is_a_leak():
    handles = two_finger_handles()
    V = np.array([[-16.0, 90, 9], [16.0, 90, 9], [16.0, 30, 9], [0.0, 0, 9]])  # finger 2, finger 3, finger 3's web, palm
    near, t = op.nearest_handles(V, handles)
    assert near.tolist() == [2, 4, 3, 0]
    joints = np.array([[2, 0], [4, 2], [3, 1], [0, 1]])
    weights = np.array([[1.0, 0], [0.95, 0.05], [0.6, 0.4], [0.7, 0.3]])
    leaks, on = op.finger_leaks(joints, weights, near, t, handles)
    assert on == 2  # the web and the palm are not finger vertices
    assert leaks == [{"bone": "pip2_L", "share": pytest.approx(0.05)}]


def test_the_skinned_body_reads_back(tmp_path):
    pytest.importorskip("pygltflib")
    pytest.importorskip("trimesh")
    from anatomy import gltf_rig
    from anatomy.mesh import save_glb

    V = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]], float)
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    save_glb(tmp_path / "in.glb", V, F)
    body = op.read_body(tmp_path / "in.glb")
    np.testing.assert_allclose(body.V, V)
    handles = two_finger_handles()[:3]
    W = np.array([[1, 0, 0], [0.5, 0.5, 0], [0.2, 0.3, 0.5], [0, 0, 1.0]])
    joints, weights = op.cap_weights(W, np.array([False, False, True, False]), 2, 3)
    op.write_skinned(tmp_path / "body.glb", body, handles, joints, weights, {"caps": {"body": 2, "face": 3}})
    rig = gltf_rig.read_rig(tmp_path / "body.glb")
    assert rig.names == ["palm", "mcp2_L", "pip2_L"]
    assert rig.parents.tolist() == [-1, 0, 1]
    np.testing.assert_allclose(rig.positions, V, atol=1e-6)
    np.testing.assert_allclose(rig.bind, [[0, -0.035, 0], [-0.016, 0.025, 0], [-0.016, 0.065, 0]], atol=1e-6)
    dense = np.zeros((4, 3))
    np.add.at(dense, (np.repeat(np.arange(4), rig.joints.shape[1]), rig.joints.reshape(-1)), rig.weights.reshape(-1))
    np.testing.assert_allclose(dense, weights_dense(joints, weights, 3), atol=1e-6)
    np.testing.assert_allclose(dense.sum(axis=1), 1.0, atol=1e-6)


def weights_dense(joints, weights, bones):
    out = np.zeros((len(joints), bones))
    np.add.at(out, (np.repeat(np.arange(len(joints)), joints.shape[1]), joints.reshape(-1)), weights.reshape(-1))
    return out


def hand_mesh():
    """A two-finger hand (metres): a rounded palm and two finger capsules 14 mm apart, one closed surface, outward."""
    measure = pytest.importorskip("skimage.measure")
    trimesh = pytest.importorskip("trimesh")
    h = 0.002
    xs, ys, zs = np.arange(-0.05, 0.05 + h, h), np.arange(-0.06, 0.13 + h, h), np.arange(-0.025, 0.025 + h, h)
    P = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    q = np.abs(P - [0, -0.005, 0]) - [0.03, 0.035, 0.006]
    d = np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0) - 0.006
    for x in (-0.016, 0.016):
        a, b = np.array([x, 0.02, 0]), np.array([x, 0.11, 0])
        t = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        d = np.minimum(d, np.linalg.norm(P - (a + t[..., None] * (b - a)), axis=-1) - 0.009)
    verts, faces, _, _ = measure.marching_cubes(d, 0.0, spacing=(h, h, h))
    verts = verts + [xs[0], ys[0], zs[0]]
    mesh = trimesh.Trimesh(verts, faces, process=False)
    if mesh.volume < 0:
        faces = faces[:, ::-1]
    return np.asarray(verts, np.float64), np.asarray(faces, np.int64)


@pytest.fixture(scope="module")
def hand_weights():
    pytest.importorskip("wildmeshing")
    pytest.importorskip("igl")
    pytest.importorskip("open3d")
    pytest.importorskip("torch")
    V, F = hand_mesh()
    V_mm = V * 1000
    handles = two_finger_handles()
    W = op.solve(V_mm, F, handles, 6000)
    return V_mm, handles, W


def test_two_finger_hand_has_no_leak_and_respects_the_caps(hand_weights):
    V_mm, handles, W = hand_weights
    near, t = op.nearest_handles(V_mm, handles)
    face = np.zeros(len(V_mm), bool)
    joints, weights = op.cap_weights(W, face, 8, 12)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-9)
    assert (weights > 0).sum(axis=1).max() <= 8
    leaks, on = op.finger_leaks(joints, weights, near, t, handles)
    assert on > 0
    assert leaks == []

    face = V_mm[:, 1] < 0  # the palm's lower half stands in for a face region
    joints, weights = op.cap_weights(W, face, 2, 3)
    used = (weights > 0).sum(axis=1)
    assert used[~face].max() <= 2 and used[face].max() <= 3
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-9)
