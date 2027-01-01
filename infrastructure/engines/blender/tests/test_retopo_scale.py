"""The calibrated retry uses the requested QuadWild scale, not a new search."""
import math
import unittest

import run


class RetopoScaleTests(unittest.TestCase):
    def test_default_and_explicit_scale(self):
        self.assertAlmostEqual(run.retopo_initial_scale({}, 512000, 100000), .25 * math.sqrt(5.12))
        self.assertEqual(run.retopo_initial_scale({'initialScale': .237}, 512000, 100000), .237)

    def test_invalid_scales_are_rejected(self):
        for value in (0, -1, float('inf'), float('nan'), True, '0.237'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                run.retopo_initial_scale({'initialScale': value}, 512000, 100000)


if __name__ == '__main__':
    unittest.main()
