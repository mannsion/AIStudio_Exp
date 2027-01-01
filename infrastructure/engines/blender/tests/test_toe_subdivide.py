"""Conforming subdivision preserves untouched faces and surface area."""
import importlib.util
import os
import unittest
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location('toe_subdivide', os.environ.get('TOE_SUBDIVIDE', str(Path(__file__).resolve().parents[1] / 'tools' / 'toes' / 'subdivide.py')))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ToeSubdivisionTests(unittest.TestCase):
    def test_neighboring_faces_share_split_edge(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
        result, triangles, count = module.subdivide_bad_faces(points, faces, [0], np.ones(len(points), dtype=bool))
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(result[:len(points)], points)
        np.testing.assert_array_equal(triangles[2], faces[2])
        corners = result[triangles]
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2
        self.assertAlmostEqual(area, 1.5)
        edges = np.sort(np.concatenate((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1)
        midpoint = len(points) + np.flatnonzero((result[len(points):] == [.5, .5, 0]).all(axis=1))[0]
        self.assertEqual(np.count_nonzero((edges == sorted([1, midpoint])).all(axis=1)), 2)
        with self.assertRaises(ValueError):
            module.subdivide_bad_faces(points, faces, [0], np.array([True, True, True, False, True, True, True]))


if __name__ == '__main__':
    unittest.main()
