"""The tet cage on a two-bone arm (a capsule along Z, upper bone below z = 0, forearm above): no inverted tets, a hollow
around each bone, every surface vertex embedded, both bones pinned; and the cage helpers on a single regular tet."""

import numpy as np
import pytest

pytest.importorskip("wildmeshing")
pytest.importorskip("open3d")
trimesh = pytest.importorskip("trimesh")

from anatomy.job import Job  # noqa: E402
from anatomy.mesh import save_glb  # noqa: E402
from anatomy.ops import cage  # noqa: E402
from anatomy.tets import REGIONS, barycentric, embed, keep_top, load_cage, min_dihedral, segment_distance, signed_volumes  # noqa: E402

RADIUS = 0.05
BONES = [
    {"id": "upper", "parent": None, "head": [0, 0, -0.3], "tail": [0, 0, 0], "radius": RADIUS},
    {"id": "fore", "parent": "upper", "head": [0, 0, 0], "tail": [0, 0, 0.3], "radius": RADIUS},
]


def arm():
    mesh = trimesh.creation.capsule(height=0.6, radius=RADIUS, count=[24, 24])
    v, f = trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=0.01)
    return np.asarray(v, np.float64), np.asarray(f, np.int64)


def build(tmp_path, **params):
    vertices, faces = arm()
    save_glb(tmp_path / "surface.glb", vertices, faces)
    job = Job("j", "cage", {"bones": BONES, "targetTets": 3000, **params}, ["surface.glb"], tmp_path)
    return cage.run(job), job, vertices


def test_cage_is_valid_hollow_and_embeds_every_vertex(tmp_path):
    result, job, vertices = build(tmp_path)
    assert job.outputs == ["cage.npz"]
    assert result["inverted"] == 0 and result["minDihedralDeg"] > 0
    assert result["embedded"] == len(vertices)
    assert result["snapM"] < 0.005
    c = load_cage(tmp_path / "cage.npz")
    assert len(c["vertices"]) == result["vertices"] and len(c["tets"]) == result["tets"]
    assert (signed_volumes(c["vertices"], c["tets"]) > 0).all()
    np.testing.assert_allclose(c["boneCapsules"][:, 6], 0.25 * RADIUS)
    assert [str(x) for x in c["boneIds"]] == ["upper", "fore"]

    skin = np.pi * RADIUS ** 2 * 0.6 + 4 / 3 * np.pi * RADIUS ** 3
    r_b = 0.25 * RADIUS
    hollow = np.pi * r_b ** 2 * 0.6 + 4 / 3 * np.pi * r_b ** 3
    assert abs(result["volume"] - (skin - hollow)) / (skin - hollow) < 0.1

    # Nothing of the cage lies inside a bone capsule.
    centroids = c["vertices"][c["tets"]].mean(axis=1)
    assert segment_distance(centroids, np.array([[0, 0, -0.3]]), np.array([[0, 0, 0.3]])).min() > 0.9 * r_b

    # Every surface vertex sits in its tet: the embedding gives the vertex back.
    back = np.einsum("nk,nkd->nd", c["embedBary"], c["vertices"][c["tets"][c["embedTet"]]])
    assert np.abs(back - vertices).max() < 0.005
    np.testing.assert_allclose(c["embedBary"].sum(axis=1), 1.0, atol=1e-9)
    assert c["embedBary"].min() >= -1e-6

    assert set(c["pinnedBone"][c["pinnedBone"] >= 0].tolist()) == {0, 1}
    assert result["pinned"] == int((c["pinnedBone"] >= 0).sum())
    assert set(c["tetBone"].tolist()) == {0, 1}
    assert (c["tetBone"][centroids[:, 2] > 0.1] == 1).all() and (c["tetBone"][centroids[:, 2] < -0.1] == 0).all()
    assert REGIONS.index("deep") in c["tetRegion"].tolist() and REGIONS.index("fat") in c["tetRegion"].tolist()


def test_rejects_a_bone_radius_outside_the_band(tmp_path):
    with pytest.raises(ValueError, match="boneRadiusScale"):
        build(tmp_path, boneRadiusScale=0.5)


def test_regular_tet_quality_and_barycentric():
    v = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float64)
    t = np.array([[0, 1, 2, 3]])
    if signed_volumes(v, t)[0] < 0:
        t = t[:, [0, 2, 1, 3]]
    assert signed_volumes(v, t)[0] > 0
    np.testing.assert_allclose(min_dihedral(v, t), np.degrees(np.arccos(1 / 3)), atol=1e-9)
    b = barycentric(v.mean(axis=0, keepdims=True), v[t])
    np.testing.assert_allclose(b, 0.25, atol=1e-12)
    tet, bary, snapped, moved = embed(np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]]), v, t)
    assert tet.tolist() == [0, 0] and snapped.tolist() == [False, True]
    assert moved[0] < 1e-12 and bary[1].min() >= 0 and abs(bary[1].sum() - 1) < 1e-12


def test_keep_top_sorts_caps_and_renormalises():
    joints, weights = keep_top(np.array([[0.1, 0.5, 0.2, 0.15, 0.05], [0, 0, 0, 0, 0], [0, 2, 0, 0, 0]]), 3)
    assert joints.dtype == np.uint16 and weights.dtype == np.float32
    assert joints[0].tolist() == [1, 2, 3]
    np.testing.assert_allclose(weights[0], np.array([0.5, 0.2, 0.15]) / 0.85, rtol=1e-6)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    assert weights[2].tolist() == [1.0, 0.0, 0.0] and joints[2].tolist() == [1, 0, 0]
