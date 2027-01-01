"""Node schemas and a full Normal and Parts run on CPU, with ComfyUI's registration stubbed and a stand-in network."""

import asyncio
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

PACKAGE_PATH = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "sapiens2_contract_tests"


class TypeSchema:
    def __init__(self, name):
        self.name = name

    def Input(self, name, **options):
        return SimpleNamespace(id=name, type=self.name, **options)

    def Output(self, **options):
        return SimpleNamespace(type=self.name, **options)


class NodeOutput:
    def __init__(self, *result):
        self.result = result


class Progress:
    updates = []

    def __init__(self, total):
        self.total = total

    def update_absolute(self, value, total=None, preview=None):
        Progress.updates.append((value, total, preview))


def registration_modules():
    io = SimpleNamespace(ComfyNode=object, Schema=lambda **options: SimpleNamespace(**options),
                         NodeOutput=NodeOutput, Custom=TypeSchema)
    for name in ("Image", "Int", "Mask", "Combo"):
        setattr(io, name, TypeSchema(name))
    comfy_api = ModuleType("comfy_api")
    latest = ModuleType("comfy_api.latest")
    latest.IO = io
    latest.ComfyExtension = object
    comfy = ModuleType("comfy")
    utils = ModuleType("comfy.utils")
    utils.ProgressBar = Progress
    management = ModuleType("comfy.model_management")
    management.get_torch_device = lambda: torch.device("cpu")
    management.unet_offload_device = lambda: torch.device("cpu")
    management.module_size = lambda module: 0
    management.free_memory = lambda *args, **kwargs: None
    management.soft_empty_cache = lambda *args, **kwargs: None
    management.throw_exception_if_processing_interrupted = lambda: None
    comfy.utils = utils
    comfy.model_management = management
    folder_paths = ModuleType("folder_paths")
    folder_paths.models_dir = "/nonexistent"
    return {
        "comfy_api": comfy_api, "comfy_api.latest": latest, "comfy": comfy, "comfy.utils": utils,
        "comfy.model_management": management, "folder_paths": folder_paths,
    }


class TowardCamera(torch.nn.Module):
    """Stands in for Sapiens2's normal head: every pixel faces the camera, unnormalised."""

    def forward(self, pixel_values):
        batch, _, height, width = pixel_values.shape
        field = torch.zeros(batch, 3, height, width, dtype=pixel_values.dtype)
        field[:, 2] = 4.0
        return SimpleNamespace(normals=field)


class RightHalfIsTorso(torch.nn.Module):
    """Stands in for the segmentation head: class 22 (torso) on the right half, background on the left."""

    def forward(self, pixel_values):
        batch, _, height, width = pixel_values.shape
        logits = torch.zeros(batch, 29, height, width, dtype=pixel_values.dtype)
        logits[:, 0, :, : width // 2] = 1.0
        logits[:, 22, :, width // 2:] = 1.0
        return SimpleNamespace(logits=logits)


class NodeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(sys.modules, registration_modules()):
            spec = importlib.util.spec_from_file_location(
                PACKAGE_NAME, PACKAGE_PATH / "__init__.py", submodule_search_locations=[str(PACKAGE_PATH)],
            )
            cls.package = importlib.util.module_from_spec(spec)
            sys.modules[PACKAGE_NAME] = cls.package
            spec.loader.exec_module(cls.package)
            # patch.dict puts sys.modules back on leaving: the package's own modules are put back after it
            kept = {name: module for name, module in sys.modules.items() if name == PACKAGE_NAME or name.startswith(PACKAGE_NAME + ".")}
        sys.modules.update(kept)
        cls.load = sys.modules[PACKAGE_NAME + ".nodes.load"]

    @classmethod
    def tearDownClass(cls):
        for name in tuple(sys.modules):
            if name == PACKAGE_NAME or name.startswith(PACKAGE_NAME + "."):
                del sys.modules[name]

    def model(self, task, module):
        return self.load.Sapiens2Model("normal-1b" if task == "normal" else "seg-1b", task, module, torch.float32)

    def test_registered_nodes(self):
        extension = asyncio.run(self.package.comfy_entrypoint())
        nodes = asyncio.run(extension.get_node_list())
        self.assertEqual([node.define_schema().node_id for node in nodes],
                         ["AIStudioSapiens2Load", "AIStudioSapiens2Normal", "AIStudioSapiens2Parts"])

    def test_schemas(self):
        load = self.package.AIStudioSapiens2Load.define_schema()
        self.assertEqual(load.inputs[0].options, ["normal-1b", "normal-5b", "seg-1b"])
        self.assertEqual(load.outputs[0].type, "SAPIENS2_MODEL")
        normal = self.package.AIStudioSapiens2Normal.define_schema()
        inputs = {item.id: item for item in normal.inputs}
        self.assertEqual(list(inputs), ["model", "image", "size", "mask"])
        self.assertEqual(inputs["size"].default, 2048)
        self.assertTrue(inputs["mask"].optional)
        self.assertEqual([output.type for output in normal.outputs], ["Image"])
        parts = self.package.AIStudioSapiens2Parts.define_schema()
        self.assertIn("22 Torso: gray 198", parts.description)
        self.assertEqual([output.type for output in parts.outputs], ["Image", "Mask"])

    def test_normal_run_is_at_the_input_size_with_background_outside_the_mask(self):
        Progress.updates.clear()
        image = torch.rand(2, 900, 600, 3)
        mask = torch.zeros(1, 900, 600)
        mask[:, 100:800, 200:400] = 1
        result = self.package.AIStudioSapiens2Normal.execute(
            self.model("normal", TowardCamera()), image, 2048, mask=mask).result[0]
        self.assertEqual(tuple(result.shape), (2, 900, 600, 3))
        torch.testing.assert_close(result[:, 450, 300], torch.tensor([[0.5, 0.5, 1.0]] * 2))
        torch.testing.assert_close(result[:, 0, 0], torch.tensor([[0.5, 0.5, 1.0]] * 2))
        windows = len(sys.modules[PACKAGE_NAME + ".processing.tiling"].plan_tiles(900, 600, 2048).windows)
        self.assertEqual([update[0] for update in Progress.updates], list(range(1, 2 * windows + 1)))
        self.assertTrue(all(update[2][0] == "JPEG" for update in Progress.updates))

    def test_parts_run_labels_and_person_mask(self):
        image = torch.rand(1, 64, 48, 3)
        parts, person = self.package.AIStudioSapiens2Parts.execute(self.model("seg", RightHalfIsTorso()), image).result
        self.assertEqual(tuple(parts.shape), (1, 64, 48, 3))
        self.assertEqual(tuple(person.shape), (1, 64, 48))
        self.assertAlmostEqual(float(parts[0, 10, 40, 0]), 198 / 255, places=6)
        self.assertEqual(float(parts[0, 10, 5, 0]), 0.0)
        self.assertEqual(float(person[0, 10, 40]), 1.0)
        self.assertEqual(float(person[0, 10, 5]), 0.0)

    def test_wrong_model_task_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "normal model"):
            self.package.AIStudioSapiens2Normal.execute(self.model("seg", RightHalfIsTorso()), torch.rand(1, 8, 8, 3), 1024)
        with self.assertRaisesRegex(ValueError, "seg model"):
            self.package.AIStudioSapiens2Parts.execute(self.model("normal", TowardCamera()), torch.rand(1, 8, 8, 3))


if __name__ == "__main__":
    unittest.main()
