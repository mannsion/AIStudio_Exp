import json
import struct

import numpy as np
import pytest
import trimesh

from anatomy.mesh import load_mesh, save_glb

V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, 0.25, 0.25]], np.float64)
F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], np.int64)


def glb_json(path):
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + length])


def test_glb_round_trip_keeps_order_normals_and_extras(tmp_path):
    p = tmp_path / "m.glb"
    normals = np.tile([0.0, 0.0, 1.0], (len(V), 1))
    save_glb(p, V, F, normals=normals, extras={"frame": "canonical", "heightM": 1.8})
    v, f = load_mesh(p)
    assert v.dtype == np.float64 and f.dtype == np.int64
    assert v.shape == V.shape and f.shape == F.shape
    np.testing.assert_allclose(v, V, atol=1e-6)  # glTF stores float32
    np.testing.assert_array_equal(f, F)  # unused vertex 4 kept, nothing merged or reordered
    tree = glb_json(p)
    assert tree["scenes"][tree.get("scene", 0)]["extras"]["heightM"] == 1.8
    assert "NORMAL" in tree["meshes"][0]["primitives"][0]["attributes"]
    assert trimesh.load_scene(str(p)).metadata["frame"] == "canonical"


def test_no_normals_written_unless_given(tmp_path):
    p = tmp_path / "m.glb"
    save_glb(p, V, F)
    assert "NORMAL" not in glb_json(p)["meshes"][0]["primitives"][0]["attributes"]


def test_scene_nodes_are_concatenated_with_transforms(tmp_path):
    scene = trimesh.Scene()
    a = trimesh.Trimesh(V[:4], F, process=False)
    b = trimesh.Trimesh(V[:4], F[:2], process=False)
    scene.add_geometry(a, node_name="a", geom_name="a")
    scene.add_geometry(b, node_name="b", geom_name="b", transform=trimesh.transformations.translation_matrix([0, 2, 0]))
    p = tmp_path / "s.glb"
    p.write_bytes(trimesh.exchange.gltf.export_glb(scene))
    v, f = load_mesh(p)
    assert v.shape == (8, 3) and f.shape == (6, 3)
    assert f.max() == 7
    first, second = (0, 4) if np.allclose(v[:4], V[:4]) else (4, 0)
    np.testing.assert_allclose(v[second:second + 4], V[:4] + [0, 2, 0], atol=1e-6)
    np.testing.assert_allclose(v[first:first + 4], V[:4], atol=1e-6)


@pytest.mark.parametrize("ext", ["obj", "ply", "stl"])
def test_other_formats(tmp_path, ext):
    p = tmp_path / f"m.{ext}"
    trimesh.Trimesh(V[:4], F, process=False).export(p)
    v, f = load_mesh(p)
    assert f.shape == (4, 3) and v.shape[1] == 3
    # the same surface whatever the format did with shared vertices
    np.testing.assert_allclose(np.sort(v[f].reshape(-1, 3), axis=0), np.sort(V[:4][F].reshape(-1, 3), axis=0), atol=1e-6)


def test_errors(tmp_path):
    p = tmp_path / "points.ply"
    trimesh.PointCloud(V).export(p)
    with pytest.raises(ValueError, match="no triangles"):
        load_mesh(p)
    with pytest.raises(ValueError, match="does not exist"):
        save_glb(tmp_path / "x.glb", V, F + 10)
    with pytest.raises(ValueError, match="Normals"):
        save_glb(tmp_path / "x.glb", V, F, normals=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="vertices"):
        save_glb(tmp_path / "x.glb", V[:, :2], F)
