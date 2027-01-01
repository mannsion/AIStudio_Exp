"""Synthetic foot crop and alignment checks, without model or GPU access."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
from references import foot


class FootTests(unittest.TestCase):
    def test_boxes_record_pixel_coverage_and_missing_foot(self):
        mask = np.zeros((1000, 600), bool)
        mask[100:850, 240:360] = True
        mask[820:970, 200:280] = True
        mask[820:970, 320:400] = True
        boxes, error = foot.boxes_of(mask)
        self.assertIsNone(error)
        self.assertEqual(set(boxes), {'left', 'right'})
        self.assertGreater(boxes['left']['sourcePixels'][0], 0)
        mask[840:, :300] = False
        boxes, _ = foot.boxes_of(mask)
        self.assertIn('left', boxes)
        self.assertEqual(foot.boxes_of(np.zeros((8, 8), bool))[0], {})

    def test_alignment_rejects_changed_lower_outline(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            base = Image.new('RGB', (1024, 1024), 'white')
            draw = ImageDraw.Draw(base)
            draw.rectangle((400, 180, 624, 700), fill=(140, 90, 70))
            draw.rectangle((300, 700, 700, 850), fill=(140, 90, 70))
            changed = base.copy()
            ImageDraw.Draw(changed).rectangle((300, 760, 700, 850), fill='white')
            for name in ('left', 'right'):
                base.save(root / f'{name}_crop.png')
                (base if name == 'left' else changed).save(root / f'{name}_drawn.png')
            outcomes = []
            entry = {'available': True, 'box': [0, 0, 1024, 1024]}
            args = {'hero': [1024, 1024], 'left': entry, 'right': entry}
            with patch.object(foot, 'IN', str(root)), patch.object(foot, 'OUT', str(root)), \
                 patch.object(foot, 'result', side_effect=outcomes.append):
                foot.footalign(args)
            self.assertTrue(outcomes[0]['metrics']['left']['kept'])
            self.assertFalse(outcomes[0]['metrics']['right']['kept'])
            self.assertTrue((root / 'foot_left.png').exists())
            self.assertFalse((root / 'foot_right.png').exists())


if __name__ == '__main__':
    unittest.main()
