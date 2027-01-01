import importlib.util
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hunyuan_images", ROOT / "processing" / "images.py")
images = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = images
spec.loader.exec_module(images)


def figure(height=300, width=200, top=40, left=120, rows=120, columns=30):
    image = torch.full((1, height, width, 3), 0.5)
    mask = torch.zeros((1, height, width))
    image[0, top:top + rows, left:left + columns] = torch.tensor([0.9, 0.2, 0.1])
    mask[0, top:top + rows, left:left + columns] = 1
    return image, mask


class RecenterViewTests(unittest.TestCase):
    def test_centers_longer_side_inside_border(self):
        image, mask = figure()
        result, coverage = images.recenter_view(image, mask, 100, 0.15, -1)
        self.assertEqual(tuple(result.shape), (1, 100, 100, 4))
        self.assertEqual(tuple(coverage.shape), (1, 100, 100))
        rows = torch.nonzero(coverage[0].amax(dim=1) > 0.5).flatten()
        columns = torch.nonzero(coverage[0].amax(dim=0) > 0.5).flatten()
        self.assertAlmostEqual(int(rows[-1] - rows[0] + 1), 70, delta=1)
        self.assertAlmostEqual(float(rows.float().mean()), 49.5, delta=1)
        self.assertAlmostEqual(float(columns.float().mean()), 49.5, delta=1)

    def test_side_views_keep_the_same_height_scale(self):
        front, front_mask = figure(columns=60)
        side, side_mask = figure(columns=20)
        _, front_coverage = images.recenter_view(front, front_mask, 120, 0.15, -1)
        _, side_coverage = images.recenter_view(side, side_mask, 120, 0.15, -1)
        height = lambda coverage: int((coverage[0].amax(dim=1) > 0.5).sum())
        self.assertEqual(height(front_coverage), height(side_coverage))

    def test_gray_background_composite_is_rgb(self):
        image, mask = figure()
        result, _ = images.recenter_view(image, mask, 64, 0.15, 0.8)
        self.assertEqual(result.shape[-1], 3)
        self.assertTrue(torch.allclose(result[0, 0, 0], torch.full((3,), 0.8)))

    def test_rejects_empty_mask(self):
        image, mask = figure()
        with self.assertRaisesRegex(ValueError, "no object"):
            images.recenter_view(image, torch.zeros_like(mask), 64, 0.15, -1)


if __name__ == "__main__":
    unittest.main()
