"""The sapiens2-normals workflow's parameter and output contract (3d-plan.md section 5b)."""

import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapiens2_helpers import load  # noqa: E402

models = load("models")
tiling = load("tiling")

WORKFLOW = Path(__file__).resolve().parents[4] / "configuration" / "workflows" / "comfyui" / "sapiens2-normals.json"
PLACEHOLDER = re.compile(r"\{\{([a-z_][a-z0-9_]*)\}\}")


@unittest.skipUnless(WORKFLOW.is_file(), "runs from the repository checkout, where the workflow file is")
class WorkflowContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflow = json.loads(WORKFLOW.read_text(encoding="utf-8"))

    def test_parameters(self):
        parameters = self.workflow["parameters"]
        self.assertEqual(set(parameters), {"image", "model", "size"})
        self.assertEqual(parameters["image"], {"type": "image", "required": True})
        self.assertEqual(parameters["model"]["type"], "string")
        self.assertEqual(parameters["model"]["default"], "normal-1b")
        size = parameters["size"]
        self.assertEqual(size["type"], "integer")
        self.assertEqual(size["default"], 2048)
        self.assertEqual((size["min"], size["max"]), (tiling.MIN_SIZE, tiling.MAX_SIZE))
        self.assertEqual(size["default"] % size["multiple"], 0)

    def test_outputs_are_the_normal_and_parts_previews(self):
        graph = self.workflow["graph"]
        outputs = self.workflow["outputs"]
        self.assertEqual(set(outputs), {"normal", "parts"})
        for name, source in (("normal", "AIStudioSapiens2Normal"), ("parts", "AIStudioSapiens2Parts")):
            output = outputs[name]
            self.assertEqual(output["kind"], "images")
            node = graph[str(output["node"])]
            self.assertEqual(node["class_type"], "PreviewImage")
            upstream, slot = node["inputs"]["images"]
            self.assertEqual(graph[upstream]["class_type"], source)
            self.assertEqual(slot, 0)

    def test_models_and_placeholders(self):
        graph = self.workflow["graph"]
        declared = set(self.workflow["parameters"])
        used = set()
        for node_id, node in graph.items():
            for value in node["inputs"].values():
                if isinstance(value, str):
                    used.update(PLACEHOLDER.findall(value))
                elif isinstance(value, list):
                    self.assertIn(value[0], graph, f"node {node_id} links a missing node")
        self.assertEqual(used, declared)
        loaders = {node["inputs"]["model"] for node in graph.values() if node["class_type"] == "AIStudioSapiens2Load"}
        self.assertEqual(loaders, {"seg-1b", "{{model}}"})
        normal = next(node for node in graph.values() if node["class_type"] == "AIStudioSapiens2Normal")
        self.assertEqual(graph[normal["inputs"]["model"][0]]["inputs"]["model"], "{{model}}")
        self.assertEqual(graph[normal["inputs"]["mask"][0]]["class_type"], "AIStudioSapiens2Parts")
        self.assertEqual(normal["inputs"]["mask"][1], 1)
        self.assertEqual(normal["inputs"]["size"], "{{size}}")

    def test_every_normal_choice_is_a_known_normal_model(self):
        self.assertEqual(models.MODELS[self.workflow["parameters"]["model"]["default"]][0], "normal")
        self.assertEqual({name for name, (task, _) in models.MODELS.items() if task == "normal"}, {"normal-1b", "normal-5b"})
        self.assertEqual(models.MODELS["seg-1b"][0], "seg")


class ModelFilesTests(unittest.TestCase):
    def test_files_and_missing_stage(self):
        import tempfile

        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(FileNotFoundError, "sapiens2-5b"):
                models.model_files(root, "normal-5b")
            folder = Path(root) / "sapiens2" / "seg-1b"
            folder.mkdir(parents=True)
            (folder / "config.json").write_text("{}")
            (folder / "sapiens2_1b_seg.safetensors").write_bytes(b"")
            files = models.model_files(root, "seg-1b")
            self.assertEqual(files.task, "seg")
            self.assertEqual(files.checkpoint, folder / "sapiens2_1b_seg.safetensors")
        with self.assertRaises(ValueError):
            models.model_files("/nonexistent", "pointmap-1b")


if __name__ == "__main__":
    unittest.main()
