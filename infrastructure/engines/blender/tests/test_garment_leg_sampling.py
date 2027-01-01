"""Neck art direction must not move leg-derived garment cuts."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import body


class LegSamplingTests(unittest.TestCase):
    def test_shortened_head_keeps_crotch_and_ankle_sampling(self):
        angles = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        points = []
        for z in np.linspace(0, .48, 140):
            for center in (-.08, .08):
                points.extend((center + .04 * np.cos(a), .04 * np.sin(a), z) for a in angles)
        for z in np.linspace(.48, .9, 60):
            points.extend((.16 * np.cos(a), .08 * np.sin(a), z) for a in angles)
        points.append((0, 0, 1.))
        original = np.asarray(points)
        shortened = original.copy()
        shortened[shortened[:, 2] > .9, 2] -= .015
        before = body.measure(original)
        after = body.measure(shortened, leg_sampling_height=np.ptp(shortened[:, 2]) + .015)
        self.assertEqual(before['crotch'], after['crotch'])
        self.assertEqual(before['ankle'], after['ankle'])
        self.assertNotEqual(body.measure(shortened)['crotch'], before['crotch'])
        with self.assertRaises(ValueError):
            body.measure(shortened, leg_sampling_height=float('nan'))


if __name__ == '__main__':
    unittest.main(argv=[__file__])
