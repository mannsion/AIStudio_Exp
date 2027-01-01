import base64
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from pygltflib import Attributes, Buffer, BufferView, GLTF2, Image, Material, Mesh, Node, PbrMetallicRoughness, Primitive, Scene, Texture, TextureInfo


ROOT = Path(__file__).resolve().parents[1]
# the pinned SkinTokens package the image bakes (container/cuda/Dockerfile)
DEPENDENCY = Path(os.environ["AISTUDIO_SKINTOKENS_SOURCE"])
if str(DEPENDENCY) not in sys.path:
    sys.path.insert(0, str(DEPENDENCY))
PACKAGE = "aistudio_skintokens_test_package"
if PACKAGE not in sys.modules:
    spec = importlib.util.spec_from_file_location(PACKAGE, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)
from skintokens.glb_io import _accessor
from skintokens.transfer import transfer_rigging

validation = sys.modules[f"{PACKAGE}.validation.transfer"]
rigging = sys.modules[f"{PACKAGE}.nodes.rigging"]


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="aistudio-skintokens-test-")
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name) / "character.glb"
        self.target = Path(self.temporary.name) / "rigged.glb"
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.uint32)
        model = GLTF2()
        blob = bytearray()
        position = _accessor(model, blob, positions, 5126, "VEC3", 34962, with_minmax=True)
        normal = _accessor(model, blob, np.tile([0, 0, 1], (4, 1)).astype(np.float32), 5126, "VEC3", 34962)
        tangent = _accessor(model, blob, np.tile([1, 0, 0, 1], (4, 1)).astype(np.float32), 5126, "VEC4", 34962)
        uv = _accessor(model, blob, np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32), 5126, "VEC2", 34962)
        index = _accessor(model, blob, faces.reshape(-1), 5125, "SCALAR", 34963)
        png = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9ZlUAAAAAASUVORK5CYII=")
        model.bufferViews.append(BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png)))
        image_view = len(model.bufferViews) - 1
        blob.extend(png)
        while len(blob) % 4:
            blob.append(0)
        model.images = [Image(bufferView=image_view, mimeType="image/png")]
        model.textures = [Texture(source=0)]
        model.materials = [Material(name="original surface", pbrMetallicRoughness=PbrMetallicRoughness(baseColorTexture=TextureInfo(index=0), roughnessFactor=0.4))]
        model.meshes = [Mesh(primitives=[Primitive(attributes=Attributes(POSITION=position, NORMAL=normal, TANGENT=tangent, TEXCOORD_0=uv), indices=index, material=0, mode=4)])]
        # A mirrored, rotated, translated transform exposes upstream's omitted
        # tangent bake; correct output must also flip tangent handedness.
        transform = np.array([[0, -2, 0, 3], [-2, 0, 0, 4], [0, 0, 2, 5], [0, 0, 0, 1]], dtype=np.float64)
        model.nodes = [Node(mesh=0, matrix=transform.T.reshape(-1).tolist())]
        model.scenes = [Scene(nodes=[0])]
        model.scene = 0
        model.buffers = [Buffer(byteLength=len(blob))]
        model.set_binary_blob(bytes(blob))
        model.save_binary(str(self.source))
        asset = SimpleNamespace(
            vertices=positions, joints=np.array([[0, 0, 0], [0, 0.5, 0], [0, 1, 0]], dtype=np.float32),
            parents=np.array([-1, 0, 1]), skin=np.array([[1, 0, 0], [0.2, 0.8, 0], [0, 0.2, 0.8], [0, 0, 1]]),
            joint_names=["mixamorig:Hips", "mixamorig:Spine", "mixamorig:Head"],
        )
        transfer_rigging(asset, self.source, self.target)

    def mutate_accessor(self, attribute, change):
        model = GLTF2().load_binary(str(self.target))
        primitive = model.meshes[0].primitives[0]
        reference = model.skins[0].inverseBindMatrices if attribute == "IBM" else getattr(primitive.attributes, attribute)
        definition = model.accessors[reference]
        view = model.bufferViews[definition.bufferView]
        data = bytearray(model.binary_blob())
        dtype = np.dtype(validation._DTYPES[definition.componentType])
        components = validation._COMPONENTS[definition.type]
        values = np.ndarray((definition.count, components), dtype=dtype, buffer=data,
                            offset=(view.byteOffset or 0) + (definition.byteOffset or 0),
                            strides=(view.byteStride or components * dtype.itemsize, dtype.itemsize))
        change(values)
        model.set_binary_blob(bytes(data))
        model.save_binary(str(self.target))

    def test_preserves_original_surface_materials_and_bakes_tangents(self):
        original = hashlib.sha256(self.source.read_bytes()).hexdigest()
        result = validation.validate_transfer(self.source, self.target)
        self.assertEqual(result, {"joints": 3, "vertices": 4, "skins": 1})
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), original)
        model = GLTF2().load_binary(str(self.target))
        tangent = validation._read(model, model.binary_blob(), model.meshes[0].primitives[0].attributes.TANGENT)
        np.testing.assert_allclose(tangent, np.tile([0, -1, 0, -1], (4, 1)), atol=1e-6)

    def test_rejects_non_normalized_weights(self):
        self.mutate_accessor("WEIGHTS_0", lambda values: values.__setitem__((0, slice(None)), 0))
        with self.assertRaisesRegex(ValueError, "normalized"):
            validation.validate_transfer(self.source, self.target)

    def test_rejects_out_of_range_joints(self):
        self.mutate_accessor("JOINTS_0", lambda values: values.__setitem__((0, 0), 99))
        with self.assertRaisesRegex(ValueError, "joint indices"):
            validation.validate_transfer(self.source, self.target)

    def test_rejects_invalid_bind_matrix(self):
        self.mutate_accessor("IBM", lambda values: values.__setitem__((0, 12), 100))
        with self.assertRaisesRegex(ValueError, "rest pose"):
            validation.validate_transfer(self.source, self.target)

    def test_rejects_changed_surface(self):
        self.mutate_accessor("POSITION", lambda values: values.__setitem__((0, 0), 100))
        with self.assertRaisesRegex(ValueError, "surface positions"):
            validation.validate_transfer(self.source, self.target)

    def test_rejects_changed_material(self):
        model = GLTF2().load_binary(str(self.target))
        model.materials[0].name = "replacement"
        model.save_binary(str(self.target))
        with self.assertRaisesRegex(ValueError, "materials"):
            validation.validate_transfer(self.source, self.target)

    def test_fixed_export_always_regenerates_when_present_changed_or_deleted(self):
        folders = SimpleNamespace(get_output_directory=lambda: self.temporary.name)
        destination = Path(self.temporary.name) / rigging.AIStudioSkinTokensRig.OUTPUT_FILENAME
        with patch.dict(sys.modules, {"folder_paths": folders}):
            destination.write_bytes(b"existing export")
            unchanged = rigging.AIStudioSkinTokensRig.IS_CHANGED("character.glb")
            repeated = rigging.AIStudioSkinTokensRig.IS_CHANGED("character.glb")
            destination.write_bytes(b"external replacement")
            changed = rigging.AIStudioSkinTokensRig.IS_CHANGED("character.glb")
            destination.unlink()
            missing = rigging.AIStudioSkinTokensRig.IS_CHANGED("character.glb")
            for marker in (unchanged, repeated, changed, missing):
                self.assertTrue(math.isnan(marker))
            self.assertNotEqual(unchanged, repeated)
            self.assertNotEqual(repeated, changed)
            self.assertNotEqual(changed, missing)

    def test_cache_probe_still_requires_valid_existing_source(self):
        folders = SimpleNamespace(get_output_directory=lambda: self.temporary.name)
        with patch.dict(sys.modules, {"folder_paths": folders}):
            with self.assertRaises(ValueError):
                rigging.AIStudioSkinTokensRig.IS_CHANGED("../character.glb")
            with self.assertRaises(FileNotFoundError):
                rigging.AIStudioSkinTokensRig.IS_CHANGED("missing.glb")


if __name__ == "__main__":
    unittest.main()
