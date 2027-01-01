"""Facial morphs must carry authored normals with the changing surface."""
import unittest

import numpy as np

from deformation.morph_normals import normal_deltas


class MorphNormalsTests(unittest.TestCase):
    def test_bent_triangle_rotates_normal_and_keeps_unaffected_vertex(self):
        neutral = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [4, 0, 0], [5, 0, 0], [4, 1, 0]], float)
        posed = neutral.copy()
        posed[2] = [0, 0, 1]
        triangles = np.array([[0, 1, 2], [3, 4, 5]])
        normals = np.tile([0., 0., 1.], (6, 1))
        result = normals + normal_deltas(neutral, posed, triangles, normals)
        np.testing.assert_allclose(result[:3], np.tile([0., -1., 0.], (3, 1)), atol=1e-12)
        np.testing.assert_array_equal(result[3:], normals[3:])

    def test_identity_and_degenerate_surface_produce_zero_deltas(self):
        neutral = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [4, 0, 0]], float)
        normals = np.tile([0., 0., 1.], (4, 1))
        faces = np.array([[0, 1, 2]])
        np.testing.assert_array_equal(normal_deltas(neutral, neutral, faces, normals), np.zeros_like(normals))
        posed = neutral.copy()
        posed[2, 1] = 1
        np.testing.assert_array_equal(normal_deltas(neutral, posed, faces, normals), np.zeros_like(normals))

    def test_authored_normal_and_opposite_surface_rotation(self):
        neutral = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
        posed = neutral.copy()
        posed[2, 1] = -1
        normals = np.tile([0., 0., 1.], (3, 1))
        result = normals + normal_deltas(neutral, posed, np.array([[0, 1, 2]]), normals)
        np.testing.assert_allclose(result, np.tile([0., 0., -1.], (3, 1)), atol=1e-12)


if __name__ == '__main__':
    unittest.main()
