import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from uv_quality import raster_coverage, validity


class UVValidityTests(unittest.TestCase):
    def test_valid_and_tiny_nonzero_triangles_are_accepted(self):
        triangles = np.array([[[0, 0], [1, 0], [0, 1]], [[0, 0], [1e-8, 0], [0, 1e-8]]])
        result = validity(triangles, np.ones(2))
        self.assertTrue(result['quality']['accepted'])
        self.assertEqual(result['uvDegenerate'], 0)

    def test_invalid_coordinates_and_collapsed_surface_are_reported(self):
        triangles = np.array([[[0, 0], [1, 0], [np.nan, 1]], [[0, 0], [1.1, 0], [0, 1]], [[0, 0], [.5, 0], [1, 0]]])
        result = validity(triangles, np.ones(3))
        self.assertFalse(result['quality']['accepted'])
        self.assertEqual(result['uvNonfinite'], 1)
        self.assertEqual(result['uvOutside'], 1)
        self.assertEqual(result['uvDegenerate'], 1)
        self.assertEqual(len(result['quality']['findings']), 3)

    def test_raster_ignores_shared_edges_but_detects_overlapping_triangles(self):
        triangles = np.array([[[0, 0], [1, 0], [0, 1]], [[1, 1], [0, 1], [1, 0]]], dtype=float)
        covered, overlap = raster_coverage(triangles, 64)
        self.assertGreater(covered, 0)
        self.assertEqual(overlap, 0)
        _, overlap = raster_coverage(np.array([triangles[0], triangles[0]]), 64)
        self.assertGreater(overlap, 0)

    def test_zero_area_geometry_does_not_claim_a_uv_failure(self):
        result = validity(np.zeros((1, 3, 2)), np.zeros(1))
        self.assertTrue(result['quality']['accepted'])


if __name__ == '__main__':
    unittest.main()
