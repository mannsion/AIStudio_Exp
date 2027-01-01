"""Mesh files of the grow ops (anatomy/grow/meshio.py)."""

import numpy as np
import pytest

from anatomy.grow.meshio import Part, read_mesh, read_parts, write_glb


def test_parts_round_trip(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], np.float32)
    fuv = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [4, 2, 3]])  # a seam: vertex 1 has two UVs
    colors = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float)
    path = tmp_path / "two.glb"
    write_glb(path, [Part("textured", V, F, uv=uv, face_uv=fuv), Part("painted", V + 2.0, F, colors=colors)])
    parts = {p.name: p for p in read_parts(path)}
    assert set(parts) == {"textured", "painted"}
    assert len(parts["textured"].faces) == 4 and parts["textured"].uv is not None
    assert len(parts["textured"].vertices) == 5  # split at the seam
    np.testing.assert_allclose(parts["painted"].vertices, V + 2.0, atol=1e-6)
    np.testing.assert_allclose(parts["painted"].colors[:, :3], colors, atol=1 / 255)
    allV, allF, allC = read_mesh(path)
    assert len(allF) == 8 and allC is None  # one part has no vertex colours


def test_names_must_be_unique(tmp_path):
    V = np.eye(3)
    with pytest.raises(ValueError):
        write_glb(tmp_path / "x.glb", [Part("a", V, np.array([[0, 1, 2]])), Part("a", V, np.array([[0, 1, 2]]))])
    with pytest.raises(ValueError):
        write_glb(tmp_path / "y.glb", [Part("a", V, np.array([[0, 1, 5]]))])


def test_colours_are_stored_linear_and_read_back_as_given(tmp_path):
    """A mid grey (sRGB 0.5) is 0.214 linear: that is what the file holds (so a viewer shows the grey that was meant), and
    reading gives 0.5 back; a material's colour likewise. Dark colours keep their look within the file's 8 bits."""
    import json
    import struct

    from anatomy.grow.meshio import linear_to_srgb, srgb_to_linear

    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    colors = np.array([[0.5, 0.5, 0.5], [0.12, 0.10, 0.09], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], float)
    path = tmp_path / "c.glb"
    write_glb(path, [Part("painted", V, F, colors=colors), Part("plain", V + 2.0, F, material={"color": [0.5, 0.25, 1.0, 1.0]})])
    parts = {p.name: p for p in read_parts(path)}
    np.testing.assert_allclose(parts["painted"].colors[:, :3], colors, atol=0.02)
    # the file itself: COLOR_0 and the base colour factor are linear
    data = path.read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + length])
    factor = next(m["pbrMetallicRoughness"]["baseColorFactor"] for m in doc["materials"] if m.get("name") == "plain")
    np.testing.assert_allclose(factor[:3], srgb_to_linear(np.array([0.5, 0.25, 1.0])), atol=1 / 255)  # the writer keeps 8 bits
    binary = data[20 + length + 8:]
    mesh = next(m for m in doc["meshes"] if "COLOR_0" in m["primitives"][0]["attributes"])
    accessor = doc["accessors"][mesh["primitives"][0]["attributes"]["COLOR_0"]]
    view = doc["bufferViews"][accessor["bufferView"]]
    stored = np.frombuffer(binary, np.uint8, count=4 * accessor["count"], offset=view.get("byteOffset", 0)).reshape(-1, 4)
    assert accessor["componentType"] == 5121
    np.testing.assert_allclose(stored[0, :3] / 255.0, srgb_to_linear(np.array([0.5, 0.5, 0.5])), atol=1 / 255)
    np.testing.assert_allclose(linear_to_srgb(srgb_to_linear(colors)), colors, atol=1e-9)


def test_a_normal_map_with_its_tangents_and_normals_round_trips(tmp_path):
    """normalTexture, TANGENT (per UV vertex, split with the corners) and NORMAL as given, and read back with the texture."""
    import json
    import struct

    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]], np.float32)
    fuv = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [4, 2, 3]])  # vertex 1 has two UVs
    normals = V - V.mean(axis=0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    tangents = np.array([[1, 0, 0, 1], [0, 1, 0, -1], [0, 0, 1, 1], [1, 1, 0, 1], [0, 1, 1, -1]], np.float32)
    tangents[:, :3] /= np.linalg.norm(tangents[:, :3], axis=1, keepdims=True)
    rng = np.random.default_rng(3)
    nmap = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    albedo = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    path = tmp_path / "mapped.glb"
    write_glb(path, [Part("skin", V, F, uv=uv, face_uv=fuv, texture=albedo, normals=normals, tangents=tangents, normal_map=nmap)])
    data = path.read_bytes()
    length = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + length])
    attributes = doc["meshes"][0]["primitives"][0]["attributes"]
    assert "TANGENT" in attributes and not any(k.startswith("_") for k in attributes)
    assert doc["accessors"][attributes["TANGENT"]]["type"] == "VEC4"
    assert "normalTexture" in doc["materials"][0]
    part = read_parts(path)[0]
    np.testing.assert_array_equal(part.normal_map, nmap)
    np.testing.assert_array_equal(part.texture, albedo)
    # each glTF vertex is a (vertex, UV) pair: its tangent is its UV's, its normal its vertex's
    for k in range(len(part.vertices)):
        source = int(np.argmin(np.linalg.norm(V - part.vertices[k], axis=1)))
        at = int(np.argmin(np.linalg.norm(uv - part.uv[k], axis=1)))
        np.testing.assert_allclose(part.tangents[k], tangents[at], atol=1e-6)
        np.testing.assert_allclose(part.normals[k], normals[source], atol=1e-6)


def test_a_normal_map_needs_its_tangents_and_uvs(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2]])
    uv = np.array([[0, 0], [1, 0], [0, 1]], float)
    nmap = np.full((4, 4, 3), 128, np.uint8)
    with pytest.raises(ValueError):
        write_glb(tmp_path / "a.glb", [Part("p", V, F, uv=uv, normal_map=nmap)])
    with pytest.raises(ValueError):
        write_glb(tmp_path / "b.glb", [Part("p", V, F, normal_map=nmap, tangents=np.zeros((3, 4)))])
    with pytest.raises(ValueError):
        write_glb(tmp_path / "c.glb", [Part("p", V, F, uv=uv, normal_map=nmap, tangents=np.zeros((2, 4)))])
    write_glb(tmp_path / "d.glb", [Part("p", V, F, uv=uv)])
    assert read_parts(tmp_path / "d.glb")[0].tangents is None
