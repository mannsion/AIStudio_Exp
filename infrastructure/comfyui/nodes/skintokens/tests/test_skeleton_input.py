import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from pygltflib import GLTF2


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "aistudio_skintokens_skeleton_test_package"
if f"{PACKAGE}.nodes.rigging" not in sys.modules:
    # The skeleton helpers do not touch the transfer validation; a stub stands in so they load on their own.
    for name, path in ((PACKAGE, ROOT), (f"{PACKAGE}.nodes", ROOT / "nodes"), (f"{PACKAGE}.validation", ROOT / "validation")):
        package = ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    stub = ModuleType(f"{PACKAGE}.validation.transfer")
    stub.validate_transfer = lambda source, target: {}
    sys.modules[stub.__name__] = stub
    spec = importlib.util.spec_from_file_location(f"{PACKAGE}.nodes.rigging", ROOT / "nodes" / "rigging.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
rigging = sys.modules[f"{PACKAGE}.nodes.rigging"]

SKELETON = [
    {"name": "hips", "parent": -1, "head": [0, 1, 0]},
    {"name": "spine.1", "parent": 0, "head": [0, 1.2, 0.05]},
    {"name": "hip.l", "parent": 0, "head": [0.1, 0.95, 0]},
]


def accessor(model, index):
    definition = model.accessors[index]
    view = model.bufferViews[definition.bufferView]
    dtype = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[definition.componentType]
    components = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[definition.type]
    data = model.binary_blob()[view.byteOffset:view.byteOffset + view.byteLength]
    return np.frombuffer(data, dtype=dtype).reshape(definition.count, components)


class SkeletonInputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="aistudio-skintokens-skeleton-")
        self.addCleanup(self.temporary.cleanup)

    def test_parses_a_valid_skeleton(self):
        joints = rigging.parse_skeleton(json.dumps(SKELETON))
        self.assertEqual([joint["name"] for joint in joints], ["hips", "spine.1", "hip.l"])
        self.assertEqual(joints[1], {"name": "spine.1", "parent": 0, "head": [0.0, 1.2, 0.05]})

    def test_refuses_malformed_skeletons(self):
        cases = {
            "not json": "{",
            "one joint": json.dumps(SKELETON[:1]),
            "duplicate name": json.dumps([SKELETON[0], {**SKELETON[1], "name": "hips"}]),
            "later parent": json.dumps([SKELETON[0], {**SKELETON[1], "parent": 2}, SKELETON[2]]),
            "second root": json.dumps([SKELETON[0], {**SKELETON[1], "parent": -1}]),
            "rooted child": json.dumps([{**SKELETON[0], "parent": 0}, SKELETON[1]]),
            "boolean parent": json.dumps([SKELETON[0], {**SKELETON[1], "parent": False}]),
            "short head": json.dumps([SKELETON[0], {**SKELETON[1], "head": [0, 1]}]),
            "infinite head": '[{"name": "hips", "parent": -1, "head": [0, 1, 0]}, {"name": "a", "parent": 0, "head": [Infinity, 0, 0]}]',
            "odd name": json.dumps([SKELETON[0], {**SKELETON[1], "name": "a b"}]),
        }
        for label, text in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                rigging.parse_skeleton(text)

    def test_writes_the_skeleton_as_the_surface_armature(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.uint32)
        target = Path(self.temporary.name) / "skeleton-input.glb"
        joints = rigging.parse_skeleton(json.dumps(SKELETON))
        rigging.skeleton_glb(vertices, faces, joints, target)
        model = GLTF2().load_binary(str(target))
        skin = model.skins[0]
        self.assertEqual([model.nodes[node].name for node in skin.joints], ["hips", "spine.1", "hip.l"])
        self.assertEqual(model.nodes[0].skin, 0)
        self.assertEqual(model.scenes[0].nodes, [0, skin.joints[0]])
        # world heads: the root's translation plus each child's offset
        root = np.array(model.nodes[skin.joints[0]].translation)
        np.testing.assert_allclose(root, [0, 1, 0])
        self.assertEqual(model.nodes[skin.joints[0]].children, [skin.joints[1], skin.joints[2]])
        np.testing.assert_allclose(root + model.nodes[skin.joints[1]].translation, [0, 1.2, 0.05], atol=1e-9)
        np.testing.assert_allclose(root + model.nodes[skin.joints[2]].translation, [0.1, 0.95, 0], atol=1e-9)
        # the inverse bind matrices (column-major) undo each head
        bind = accessor(model, skin.inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
        np.testing.assert_allclose(bind[2][:3, 3], [-0.1, -0.95, 0], atol=1e-6)
        np.testing.assert_allclose(bind[2][:3, :3], np.eye(3))
        attributes = model.meshes[0].primitives[0].attributes
        np.testing.assert_allclose(accessor(model, attributes.POSITION), vertices)
        np.testing.assert_array_equal(accessor(model, attributes.JOINTS_0), np.zeros((4, 4)))
        np.testing.assert_allclose(accessor(model, attributes.WEIGHTS_0), np.tile([1, 0, 0, 0], (4, 1)))
        np.testing.assert_array_equal(accessor(model, model.meshes[0].primitives[0].indices).reshape(-1), faces.reshape(-1))
        self.assertEqual(rigging.skin_joint_names(target), ["hips", "spine.1", "hip.l"])

    def test_refuses_a_surface_without_whole_triangles(self):
        joints = rigging.parse_skeleton(json.dumps(SKELETON))
        with self.assertRaises(ValueError):
            rigging.skeleton_glb(np.zeros((3, 3)), np.array([0, 1, 5]), joints, Path(self.temporary.name) / "bad.glb")

    def test_kept_skeleton_check(self):
        joints = rigging.parse_skeleton(json.dumps(SKELETON))
        rigging.check_skeleton_kept(joints, ["hip.l", "hips", "spine.1"])
        with self.assertRaisesRegex(ValueError, "changed the given skeleton"):
            rigging.check_skeleton_kept(joints, ["mixamorig:Hips", "spine.1", "hip.l"])
        with self.assertRaisesRegex(ValueError, "changed the given skeleton"):
            rigging.check_skeleton_kept(joints, ["hips", "spine.1"])

    def test_source_accepts_a_job_mesh_but_no_other_annotated_path(self):
        uploaded = Path(self.temporary.name) / "0123abcd-mesh.glb"
        uploaded.write_bytes(b"glb")
        folders = SimpleNamespace(
            get_output_directory=lambda: self.temporary.name,
            get_annotated_filepath=lambda name: str(Path(self.temporary.name) / name.removesuffix(" [temp]").removeprefix("aistudio/")),
        )
        with patch.dict(sys.modules, {"folder_paths": folders}):
            self.assertEqual(rigging._source_path("aistudio/0123abcd-mesh.glb [temp]"), uploaded.resolve())
            with self.assertRaises(FileNotFoundError):
                rigging._source_path("aistudio/missing-mesh.glb [temp]")
            with self.assertRaises(ValueError):
                rigging._source_path("aistudio/../secret.glb [temp]")
            with self.assertRaises(ValueError):
                rigging._source_path("0123abcd-mesh.glb [input]")


if __name__ == "__main__":
    unittest.main()
