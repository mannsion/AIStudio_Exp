"""Portrait-calibrated eye atlas preserves the native pupil and sclera."""
import sys
import unittest

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, '/engine/tools')
from anatomy.face.eye_appearance import calibrate_atlas, portrait_iris


class EyeAppearanceTests(unittest.TestCase):
    def test_portrait_iris_calibrates_only_iris_annuli(self):
        image = np.full((120, 160, 3), 240, dtype=np.uint8)
        marks = np.zeros((478, 2), dtype=float)
        yy, xx = np.indices(image.shape[:2])
        for first, center in ((468, (40, 60)), (473, (120, 60))):
            x, y = center
            marks[first] = center
            marks[first + 1:first + 5] = [(x + 8, y), (x, y + 8), (x - 8, y), (x, y - 8)]
            distance = np.hypot(xx - x, yy - y)
            image[distance < 8] = (125, 112, 50)
            image[distance < 3] = 0
        target = portrait_iris(Image.fromarray(image), marks)
        atlas = Image.open('/opt/mpfb-assets/native-face/eyes/materials/brown_eye.png').convert('RGBA')
        before = np.asarray(atlas)
        result, metrics = calibrate_atlas(atlas, target)
        after = np.asarray(result)
        self.assertEqual(metrics['pupils'], 2)
        labels, count = ndimage.label(before[:, :, :3].max(axis=2) < 26)
        sizes = np.bincount(labels.ravel())
        pupils = sorted(range(1, count + 1), key=lambda label: sizes[label], reverse=True)[:2]
        mask = np.isin(labels, pupils)
        self.assertTrue(np.array_equal(before[mask], after[mask]))
        self.assertTrue(np.array_equal(before[:, :, 3], after[:, :, 3]))
        y, x = np.indices(before.shape[:2])
        iris_region = np.zeros(before.shape[:2], dtype=bool)
        for label in pupils:
            cy, cx = ndimage.center_of_mass(labels == label)
            radius = (float(sizes[label]) / np.pi) ** .5
            iris_region |= np.hypot(x - cx, y - cy) <= 3.15 * radius
        self.assertTrue(np.array_equal(before[~iris_region], after[~iris_region]))
        self.assertGreater(np.count_nonzero(np.any(before != after, axis=2)), 1000)
        self.assertEqual(metrics['method'], 'portrait-chroma-native-luminance-v1')
        core = iris_region & ~mask
        samples = after[core][:, :3].astype(float)
        self.assertLess(np.quantile(samples[:, 1] - samples[:, 0], .95), 20.)
        self.assertGreater(np.std(samples.mean(axis=1)), 10.)

    def test_invalid_landmarks_fail_closed(self):
        with self.assertRaises(ValueError):
            portrait_iris(Image.new('RGB', (64, 64)), np.zeros((478, 2)))


if __name__ == '__main__':
    unittest.main()
