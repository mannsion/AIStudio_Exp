"""The rigged GLB round trip: a skinned, textured cube read into arrays (two weight sets merged, bind positions, the image's
bytes), written back with a `_SOFTNESS` attribute, scene extras and an animation, and read again unchanged."""

import struct
import zlib

import numpy as np
import pytest

pygltflib = pytest.importorskip("pygltflib")

from anatomy import gltf_rig  # noqa: E402


def png(width=2, height=2, rgb=(200, 120, 90)):
    raw = b"".join(b"\0" + bytes(rgb) * width for _ in range(height))

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def rigged_glb(path, vertices, faces, names, parents, bind, joints, weights, uvs=None, image=None):
    """A GLB of one skinned mesh: joints as nodes (identity rotations, translations from their parents), the inverse bind
    matrices from `bind` (j, 3), influences (n, 4) or (n, 8) as JOINTS_0/1 + WEIGHTS_0/1, an optional base colour texture."""
    from pygltflib import (GLTF2, Accessor, Asset, Attributes, Buffer, BufferView, Image, Material, Mesh, Node,
                           PbrMetallicRoughness, Primitive, Scene, Skin, Texture, TextureInfo)

    data = bytearray()
    gltf = GLTF2(asset=Asset())

    def add(array, kind, component, target=None, bounds=False):
        array = np.ascontiguousarray(array)
        data.extend(b"\0" * (-len(data) % 4))
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(data), byteLength=array.nbytes, target=target))
        data.extend(array.tobytes())
        acc = Accessor(bufferView=len(gltf.bufferViews) - 1, componentType=component, count=len(array), type=kind)
        if bounds:
            flat = array.reshape(len(array), -1)
            acc.min, acc.max = flat.min(axis=0).tolist(), flat.max(axis=0).tolist()
        gltf.accessors.append(acc)
        return len(gltf.accessors) - 1

    vertices = np.asarray(vertices, "<f4")
    attrs = Attributes(POSITION=add(vertices, "VEC3", 5126, 34962, True))
    joints, weights = np.asarray(joints), np.asarray(weights, "<f4")
    attrs.JOINTS_0 = add(joints[:, :4].astype("<u2"), "VEC4", 5123, 34962)
    attrs.WEIGHTS_0 = add(weights[:, :4], "VEC4", 5126, 34962)
    if joints.shape[1] > 4:
        attrs.JOINTS_1 = add(joints[:, 4:8].astype("<u2"), "VEC4", 5123, 34962)
        attrs.WEIGHTS_1 = add(weights[:, 4:8], "VEC4", 5126, 34962)
    material = None
    if uvs is not None:
        attrs.TEXCOORD_0 = add(np.asarray(uvs, "<f4"), "VEC2", 5126, 34962)
    if image is not None:
        data.extend(b"\0" * (-len(data) % 4))
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(data), byteLength=len(image)))
        data.extend(image)
        gltf.images.append(Image(bufferView=len(gltf.bufferViews) - 1, mimeType="image/png"))
        gltf.textures.append(Texture(source=0))
        gltf.materials.append(Material(pbrMetallicRoughness=PbrMetallicRoughness(baseColorTexture=TextureInfo(index=0))))
        material = 0
    indices = add(np.asarray(faces, "<u4").reshape(-1), "SCALAR", 5125, 34963)
    gltf.meshes.append(Mesh(primitives=[Primitive(attributes=attrs, indices=indices, material=material)]))
    bind = np.asarray(bind, np.float64)
    for j, name in enumerate(names):
        offset = bind[j] - (bind[parents[j]] if parents[j] >= 0 else 0)
        gltf.nodes.append(Node(name=name, translation=[float(x) for x in offset], children=[]))
    for j, p in enumerate(parents):
        if p >= 0:
            gltf.nodes[p].children.append(j)
    ibm = np.repeat(np.eye(4)[None], len(names), axis=0)
    ibm[:, :3, 3] = -bind
    skin_ibm = add(ibm.transpose(0, 2, 1).astype("<f4").reshape(len(names), 16), "MAT4", 5126)
    gltf.skins.append(Skin(joints=list(range(len(names))), inverseBindMatrices=skin_ibm))
    gltf.nodes.append(Node(name="body", mesh=0, skin=0))
    roots = [j for j, p in enumerate(parents) if p < 0]
    gltf.scenes.append(Scene(nodes=roots + [len(gltf.nodes) - 1]))
    gltf.scene = 0
    data.extend(b"\0" * (-len(data) % 4))
    gltf.buffers.append(Buffer(byteLength=len(data)))
    gltf.set_binary_blob(bytes(data))
    path.write_bytes(b"".join(gltf.save_to_bytes()))


def cube():
    v = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (0.0, 1.0) for z in (-0.5, 0.5)], np.float64)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
                  [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def test_rigged_cube_round_trip(tmp_path):
    v, f = cube()
    names, parents = ["root", "top"], [-1, 0]
    bind = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    joints = np.zeros((8, 8), np.int64)
    weights = np.zeros((8, 8))
    joints[:, 0], joints[:, 4] = 0, 1
    weights[:, 0] = 1 - v[:, 1] * 0.5
    weights[:, 4] = v[:, 1] * 0.5
    uvs = v[:, [0, 2]] + 0.5
    image = png()
    rigged_glb(tmp_path / "in.glb", v, f, names, parents, bind, joints, weights, uvs=uvs, image=image)

    rig = gltf_rig.read_rig(tmp_path / "in.glb")
    np.testing.assert_allclose(rig.positions, v, atol=1e-6)
    np.testing.assert_array_equal(rig.faces, f)
    np.testing.assert_allclose(rig.uvs, uvs, atol=1e-6)
    np.testing.assert_allclose(rig.weights[:, 0] + rig.weights[:, 4], 1.0, atol=1e-6)
    assert rig.joints[:, 4].tolist() == [1] * 8 and rig.names == names and rig.parents.tolist() == parents
    np.testing.assert_allclose(rig.bind, bind, atol=1e-6)
    np.testing.assert_allclose(rig.translation, bind, atol=1e-6)
    assert rig.images == [("image/png", image)]

    softness = np.linspace(0, 1, 8)
    times = np.linspace(0, 1, 5)
    turn = gltf_rig.axis_angle([0, 1, 0], np.linspace(0, np.pi, 5))
    lift = np.stack([np.zeros(5), 1 + 0.1 * times, np.zeros(5)], axis=1)
    gltf_rig.write_rig(tmp_path / "out.glb", rig, attributes={"_SOFTNESS": softness}, extras={"aistudioFlesh": {"regions": []}},
                       animations=[{"name": "turn", "times": times, "channels": [
                           {"joint": 0, "path": "rotation", "values": turn}, {"joint": 1, "path": "translation", "values": lift}]}])

    back = gltf_rig.read_rig(tmp_path / "out.glb")
    np.testing.assert_allclose(back.positions, rig.positions)
    np.testing.assert_array_equal(back.faces, rig.faces)
    np.testing.assert_allclose(back.weights, rig.weights)
    np.testing.assert_allclose(back.attributes["_SOFTNESS"], softness, atol=1e-7)
    assert back.images == rig.images and back.animations == ["turn"]
    gltf = back.gltf
    assert gltf.scenes[0].extras["aistudioFlesh"] == {"regions": []}
    assert gltf.materials[0].pbrMetallicRoughness.baseColorTexture.index == 0
    animation = gltf.animations[0]
    assert [(c.target.node, c.target.path) for c in animation.channels] == [(0, "rotation"), (1, "translation")]
    track = gltf_rig.accessor(gltf, back.blob, animation.samplers[0].input)[:, 0]
    np.testing.assert_allclose(track, times, atol=1e-7)
    assert gltf.accessors[animation.samplers[0].input].max == [1.0]
    np.testing.assert_allclose(gltf_rig.accessor(gltf, back.blob, animation.samplers[0].output), turn, atol=1e-6)
    np.testing.assert_allclose(gltf_rig.accessor(gltf, back.blob, animation.samplers[1].output), lift, atol=1e-6)


def test_rejects_an_attribute_without_an_underscore(tmp_path):
    v, f = cube()
    rigged_glb(tmp_path / "in.glb", v, f, ["root"], [-1], np.zeros((1, 3)), np.zeros((8, 4)), np.tile([1, 0, 0, 0], (8, 1)))
    rig = gltf_rig.read_rig(tmp_path / "in.glb")
    with pytest.raises(ValueError, match="start with '_'"):
        gltf_rig.write_rig(tmp_path / "out.glb", rig, attributes={"SOFT": np.zeros(8)})


def test_quaternions_and_matrix_nodes():
    q = gltf_rig.axis_angle([0, 0, 1], [np.pi / 2])[0]
    m = gltf_rig.quaternion_to_matrix(q)
    np.testing.assert_allclose(m @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(gltf_rig.matrix_to_quaternion(m), q, atol=1e-12)
    both = gltf_rig.quaternion_multiply(q, q)
    np.testing.assert_allclose(gltf_rig.quaternion_to_matrix(both) @ [1, 0, 0], [-1, 0, 0], atol=1e-12)

    node = pygltflib.Node(matrix=gltf_rig.node_matrix(np.array([1.0, 2, 3]), q, np.array([2.0, 2, 2])).T.reshape(-1).tolist())
    t, r, s = gltf_rig.node_trs(node)
    np.testing.assert_allclose(t, [1, 2, 3], atol=1e-12)
    np.testing.assert_allclose(r, q, atol=1e-12)
    np.testing.assert_allclose(s, [2, 2, 2], atol=1e-12)
