"""Pose-bounded cervical compression preserves non-neck support."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'anatomy'))
from neck_compression import compress


class NeckCompressionTests(unittest.TestCase):
    def test_parent_merge_is_bounded_and_preserves_shoulder_support(self):
        weights = [('Spine2', .2), ('Neck', .2), ('Shoulder', .1), ('Arm', .016), ('Head', .025)]
        point = np.array([.025, 0, .34])
        head = np.array([0, 0, .375])
        result = compress(weights, point, (0, 0, .33), head, (0, 0, 1), 1., 'Head', 'Neck', {'Shoulder', 'Arm'})
        self.assertIsNotNone(result)
        compressed, child, bound = result
        actual = dict(compressed)
        self.assertEqual(child, 'Head')
        self.assertEqual(set(actual), {'Spine2', 'Neck', 'Shoulder', 'Arm'})
        self.assertAlmostEqual(sum(actual.values()), 1.)
        total = sum(weight for _, weight in weights)
        self.assertAlmostEqual(actual['Arm'], .016 / total)
        self.assertAlmostEqual(actual['Shoulder'], .1 / total)
        angle = np.deg2rad(30)
        for axis in np.eye(3):
            v = point - head
            rotated = v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * np.dot(axis, v) * (1 - np.cos(angle))
            error = .025 / total * np.linalg.norm(rotated - v)
            self.assertLessEqual(error, bound + 1e-12)

    def test_spatial_bounds_and_vanishing_fifth_influence(self):
        base = [('Spine2', .2), ('Neck', .2), ('Shoulder', .1), ('Arm', .016)]
        args = ((0, 0, .33), (0, 0, .375), (0, 0, 1), 1., 'Head', 'Neck', {'Shoulder', 'Arm'})
        self.assertIsNone(compress(base + [('Head', .01)], (0, 0, .45), *args))
        self.assertIsNone(compress(base, (0, 0, .34), *args))
        compressed, _, _ = compress(base + [('Head', 1e-8)], (0, 0, .34), *args)
        total = sum(weight for _, weight in base)
        baseline = {name: weight / total for name, weight in base}
        self.assertLess(max(abs(dict(compressed)[name] - value) for name, value in baseline.items()), 3e-8)


if __name__ == '__main__':
    unittest.main()
