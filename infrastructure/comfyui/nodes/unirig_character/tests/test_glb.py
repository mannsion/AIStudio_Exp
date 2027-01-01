import base64
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from pygltflib import Attributes, Buffer, BufferView, GLTF2, Image, Material, Mesh, Node, PbrMetallicRoughness, Primitive, Scene, Texture, TextureInfo


spec = importlib.util.spec_from_file_location("unirig_glb_geometry", Path(__file__).resolve().parents[1] / "geometry" / "glb.py")
geometry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geometry)

root = Path(__file__).resolve().parents[1]
package_spec = importlib.util.spec_from_file_location("unirig_character_test_package", root / "__init__.py", submodule_search_locations=[str(root)])
package = importlib.util.module_from_spec(package_spec)
sys.modules[package_spec.name] = package
package_spec.loader.exec_module(package)
native = sys.modules["unirig_character_test_package.processing.native"]


class RigGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="aistudio-unirig-test-")
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name) / "character.glb"
        self.target = Path(self.temporary.name) / "character-rigged.glb"
        gltf = GLTF2()
        blob = bytearray()
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        normals = np.tile([0, 0, 1], (4, 1)).astype(np.float32)
        tangent = np.tile([1, 0, 0, 1], (4, 1)).astype(np.float32)
        uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
        triangles = np.array([0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2], dtype=np.uint32)
        refs = [geometry._append_accessor(gltf, blob, values, component, kind, target)
                for values, component, kind, target in (
                    (positions, 5126, "VEC3", 34962), (normals, 5126, "VEC3", 34962),
                    (tangent, 5126, "VEC4", 34962), (uv, 5126, "VEC2", 34962),
                    (triangles, 5125, "SCALAR", 34963))]
        image = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAIAAAADCAIAAAA2iEnWAAAAFElEQVR4nGPkUbJgYGBgYmBgQFAAB7oAbJms7TsAAAAASUVORK5CYII=")
        gltf.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=len(image)))
        image_view = len(gltf.bufferViews) - 1
        blob.extend(image)
        while len(blob) % 4:
            blob.append(0)
        gltf.images = [Image(bufferView=image_view, mimeType="image/png")]
        gltf.textures = [Texture(source=0)]
        gltf.materials = [Material(name="original PBR", pbrMetallicRoughness=PbrMetallicRoughness(baseColorTexture=TextureInfo(index=0), roughnessFactor=0.37))]
        gltf.meshes = [Mesh(primitives=[Primitive(attributes=Attributes(POSITION=refs[0], NORMAL=refs[1], TANGENT=refs[2], TEXCOORD_0=refs[3]), indices=refs[4], material=0, mode=4)])]
        # Include a nonuniform mirrored mesh transform beneath a translated
        # parent. A world-space/identity-only bind export would change its pose.
        gltf.nodes = [Node(translation=[2, 3, 4], children=[1]), Node(mesh=0, scale=[-2, 3, 4], rotation=[0, 0, np.sqrt(0.5), np.sqrt(0.5)])]
        gltf.scenes = [Scene(nodes=[0])]
        gltf.scene = 0
        gltf.buffers = [Buffer(byteLength=len(blob))]
        gltf.set_binary_blob(bytes(blob))
        gltf.save_binary(str(self.source))
        self.surface = geometry.load_surface(self.source)
        self.joints = np.array([[2, 3, 4], [2, 4, 4], [2, 5, 4]], dtype=np.float32)
        self.parents = np.array([-1, 0, 1])
        self.names = ["mixamorig:Hips", "mixamorig:Spine", "mixamorig:Head"]
        self.weights = np.array([[1, 0, 0], [0.2, 0.8, 0], [0, 0.2, 0.8], [0, 0, 1]], dtype=np.float32)
        geometry.attach_rig(self.surface, self.joints, self.parents, self.names, self.weights, self.target)

    def mutate_accessor(self, name, change):
        gltf = GLTF2().load_binary(str(self.target))
        ref = gltf.skins[0].inverseBindMatrices if name == "IBM" else getattr(gltf.meshes[0].primitives[0].attributes, name)
        definition = gltf.accessors[ref]
        view = gltf.bufferViews[definition.bufferView]
        blob = bytearray(gltf.binary_blob())
        dtype = np.dtype(geometry._DTYPES[definition.componentType])
        components = geometry._COMPONENTS[definition.type]
        values = np.ndarray((definition.count, components), dtype=dtype, buffer=blob,
                            offset=(view.byteOffset or 0)+(definition.byteOffset or 0),
                            strides=(view.byteStride or dtype.itemsize*components, dtype.itemsize))
        change(values)
        gltf.set_binary_blob(bytes(blob))
        gltf.save_binary(str(self.target))

    def test_preserves_original_surface_and_transforms_with_valid_bind(self):
        before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        self.assertEqual(geometry.validate_rig(self.source, self.target), {"joints": 3, "vertices": 4, "skins": 1})
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), before)
        original = GLTF2().load_binary(str(self.source))
        rigged = GLTF2().load_binary(str(self.target))
        for name in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"):
            first = getattr(original.meshes[0].primitives[0].attributes, name)
            second = getattr(rigged.meshes[0].primitives[0].attributes, name)
            np.testing.assert_array_equal(geometry._read(original, original.binary_blob(), first), geometry._read(rigged, rigged.binary_blob(), second))

    def test_rejects_non_normalized_weights(self):
        self.mutate_accessor("WEIGHTS_0", lambda values: values.__setitem__((0, slice(None)), 0))
        with self.assertRaisesRegex(ValueError, "normalized"):
            geometry.validate_rig(self.source, self.target)

    def test_rejects_invalid_joint_indices(self):
        self.mutate_accessor("JOINTS_0", lambda values: values.__setitem__((0, 0), 65535))
        with self.assertRaisesRegex(ValueError, "joint indices"):
            geometry.validate_rig(self.source, self.target)

    def test_rejects_invalid_bind_pose(self):
        self.mutate_accessor("IBM", lambda values: values.__setitem__((0, 12), 100))
        with self.assertRaisesRegex(ValueError, "rest pose"):
            geometry.validate_rig(self.source, self.target)

    def test_rejects_surface_or_texture_payload_changes(self):
        self.mutate_accessor("TEXCOORD_0", lambda values: values.__setitem__((0, 0), 0.5))
        with self.assertRaisesRegex(ValueError, "payload"):
            geometry.validate_rig(self.source, self.target)

    def test_rejects_material_changes(self):
        gltf = GLTF2().load_binary(str(self.target))
        gltf.materials[0].pbrMetallicRoughness.roughnessFactor = 1.0
        gltf.save_binary(str(self.target))
        with self.assertRaisesRegex(ValueError, "materials"):
            geometry.validate_rig(self.source, self.target)

    def test_rejects_generated_hierarchy_cycles(self):
        parents = np.array([1, 0, -1])
        with self.assertRaisesRegex(ValueError, "cycle"):
            geometry._hierarchy(self.joints, parents, self.names)

    def test_inference_basis_maps_source_front_and_reverses_exactly(self):
        for front, rotation in native.SOURCE_TO_UNIRIG.items():
            np.testing.assert_array_equal(rotation @ [0, 0, 1 if front == "+z" else -1], [0, -1, 0])
            np.testing.assert_array_equal(rotation @ [0, 1, 0], [0, 0, 1])
            np.testing.assert_allclose(np.linalg.det(rotation), 1)
            np.testing.assert_array_equal(self.joints @ rotation.T @ rotation, self.joints)


if __name__ == "__main__":
    unittest.main()
