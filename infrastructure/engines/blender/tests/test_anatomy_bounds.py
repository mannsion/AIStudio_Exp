"""Bounds used for close-up rendering of upright person meshes."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from anatomy_bounds import extremity_bounds


class AnatomyBoundsTests(unittest.TestCase):
    def test_separates_feet_and_hands(self):
        points = [[-1, 0, 2], [1, 0, 2], [0, 0, 2.4], [0, 0, .5]]
        for x in (-.2, .2):
            for dx in (-.05, .05):
                for y in (-.15, .1):
                    for z in (0, .1):
                        points.append([x + dx, y, z])
        for x in (-1, 1):
            for dx in (-.02, .02):
                for y in (-.04, .04):
                    for z in (1.8, 2):
                        points.append([x + dx, y, z])
        result = extremity_bounds(points)
        self.assertGreater(result['footLeft']['low'][0], 0)
        self.assertLess(result['footRight']['high'][0], 0)
        self.assertGreater(result['handDetailLeft']['low'][0], 0)
        self.assertLess(result['handDetailRight']['high'][0], 0)
        self.assertLessEqual(result['footLeft']['high'][2], .14 * 2.4)

    def test_missing_region_and_invalid_input_are_unavailable(self):
        points = np.array([[0, 0, 0], [0, 0, 2], [.2, .1, 0], [.2, -.1, .1]])
        self.assertIsNone(extremity_bounds(points)['footRight'])
        self.assertTrue(all(value is None for value in extremity_bounds(np.array([[float('nan'), 0, 0]])).values()))


if __name__ == '__main__':
    unittest.main()
