"""Jaw morphs extend continuously while distant skin stays fixed."""
import unittest
import numpy as np
from deformation.jaw_transfer import extend_jaw, relax_jaw


class JawTransferTests(unittest.TestCase):
    def test_constant_motion_and_distant_anchors(self):
        source = np.array([[-.1, .5, 0], [.1, .5, 0], [-.1, .6, 0], [.1, .6, 0]])
        fields = np.tile(np.array([[[0., -.2, .03]]]), (2, 4, 1))
        query = np.array([[-.1, .5, 0], [0., .5, 1.], [0., 1., 0], [0., 0., 0]])
        moved = extend_jaw(source, fields, query, .5, .3, 1.)
        np.testing.assert_allclose(moved[:, 0], fields[:, 0])
        np.testing.assert_array_equal(moved[:, 1:], 0)

    def test_nearby_surface_points_receive_nearby_motion(self):
        source = np.array([[-.1, .5, 0], [.1, .5, 0], [-.1, .6, 0], [.1, .6, 0]])
        fields = np.zeros((1, 4, 3))
        fields[0, :, 1] = [-.1, -.2, -.1, -.2]
        query = np.array([[0., .5, 0], [.00001, .5, 0]])
        moved = extend_jaw(source, fields, query, .5, .3, 1.)
        self.assertLess(np.linalg.norm(moved[0, 0] - moved[0, 1]), .001)

    def test_relaxation_smooths_transition_and_preserves_anchors(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        fields = np.zeros((1, 4, 3))
        fields[0, 0, 1] = 1
        result = relax_jaw(points, faces, fields, [False, True, True, False], 1e-8)
        self.assertEqual(result[0, 0, 1], 1)
        self.assertEqual(result[0, 3, 1], 0)
        self.assertGreater(result[0, 1, 1], 0)
        self.assertLess(result[0, 1, 1], 1)


if __name__ == '__main__':
    unittest.main()
