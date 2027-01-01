"""CPU tests for face evidence output without model weights."""
import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import render
import wrap


class FaceEvidenceTests(unittest.TestCase):
    def test_detail_sheet_dimensions(self):
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sheet.jpg'
            render.sheet([(str(i), image) for i in range(6)], str(path), size=512, cols=3)
            with Image.open(path) as sheet:
                self.assertEqual(sheet.size, (1536, 1068))

    def test_grafted_rim_metrics_are_json_serializable(self):
        # Exercise the same metric statements used by face(), with synthetic rims.
        source = ast.parse(Path('/engine/run.py').read_text())
        face = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == 'face')
        first = next(i for i, node in enumerate(face.body) if isinstance(node, ast.FunctionDef) and node.name == 'rim_gap')
        last = next(i for i, node in enumerate(face.body[first:], first)
                    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'jaw_opening' for t in node.targets))
        code = compile(ast.Module(body=face.body[first:last + 1], type_ignores=[]), '/engine/run.py', 'exec')
        loop = np.array([[0, 0, 0], [1, 1, 0], [2, 0, 0], [1, -1, 0]], dtype=float)
        positions = np.vstack([loop, loop + [3, 0, 0], loop + [0, -3, 0]])
        delta = np.zeros_like(positions)
        delta[[1, 5], 1] = -1
        delta[[3, 7], 1] = 1
        jaw = np.zeros_like(positions)
        jaw[11, 1] = -1
        context = {'np': np, 'wrap': wrap, 'sewn': {'at': positions, 'moves': np.ones(12)},
                   'ids': np.arange(12), 'dt': {'eyeBlinkRight': delta, 'eyeBlinkLeft': delta, 'jawOpen': jaw},
                   'lift': {'eyeBlinkRight': delta, 'eyeBlinkLeft': delta, 'jawOpen': jaw},
                   'eye_rims': {'eyeR': np.arange(4), 'eyeL': np.arange(4, 8)},
                   'mouth': np.arange(8, 12), 'hh': 2.0}
        exec(code, context)
        self.assertEqual(context['blink_gaps'], {'eyeBlinkRight': 0.0, 'eyeBlinkLeft': 0.0})
        self.assertEqual(context['jaw_opening'], 0.25)
        json.dumps({'blinkGapRatio': context['blink_gaps'], 'jawOpeningHeadHeight': context['jaw_opening']}, allow_nan=False)
        context['ids'] = np.array([], dtype=int)
        exec(code, context)
        self.assertEqual(context['blink_gaps'], {'eyeBlinkRight': None, 'eyeBlinkLeft': None})
        self.assertIsNone(context['jaw_opening'])
        json.dumps({'blinkGapRatio': context['blink_gaps'], 'jawOpeningHeadHeight': context['jaw_opening']}, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
