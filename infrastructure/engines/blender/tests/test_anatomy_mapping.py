import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from anatomy.mapping import smooth_displacements, uniform_alignment
from anatomy.face_field import deform, portrait_to_hero, prevent_inversion


class AnatomyAlignmentTests(unittest.TestCase):
    def test_global_alignment_preserves_hand_and_hip_distances(self):
        points = np.array([[-1., 0., .5], [1., 0., .5], [0., 0., 0.], [0., 0., 1.], [.7, 0., .8], [.8, .02, .8], [.2, 0., .45]])
        result = uniform_alignment(points, (np.array([-2., -1., 0.]), np.array([2., 1., 2.])), (points.min(0), points.max(0)))
        np.testing.assert_allclose(result[5] - result[4], 2 * (points[5] - points[4]))
        np.testing.assert_allclose(result[6] - result[2], 2 * (points[6] - points[2]))

    def test_invalid_height_is_rejected(self):
        with self.assertRaises(ValueError):
            uniform_alignment(np.zeros((1, 3)), (np.zeros(3), np.ones(3)), (np.zeros(3), np.zeros(3)))

    def test_portrait_anchor_maps_through_registered_crop(self):
        mapped = portrait_to_hero([[0, 0], [.5, .5], [1, 1]], [800, 20, 1200, 420], [2000, 2000])
        np.testing.assert_allclose(mapped, [[.4, .01], [.5, .11], [.6, .21]])
        with self.assertRaises(ValueError):
            portrait_to_hero([[0, 0]], [1, 1, 1, 2], [2000, 2000])

    def test_face_alignment_preserves_bilateral_order_and_identity(self):
        anchors = np.array([[-.03, -.08, .9], [.03, -.08, .9], [0., -.09, .87], [0., -.08, .84], [0., -.07, .8]])
        points = np.vstack([anchors, [0., 0., .4], [0., .1, .88]])
        same = deform(points, anchors, anchors, 1., .75, -.1)
        np.testing.assert_allclose(same, points)
        targets = anchors.copy()
        targets[0, 0] -= .003
        targets[1, 0] += .003
        moved = deform(points, anchors, targets, 1., .75, -.1)
        self.assertAlmostEqual(moved[0, 0], -moved[1, 0])
        self.assertLess(moved[0, 0], moved[1, 0])
        np.testing.assert_allclose(moved[-2], points[-2])
        targets[[0, 1]] = targets[[1, 0]]
        with self.assertRaises(ValueError):
            deform(points, anchors, targets, 1., .75, -.1)

    def test_fold_guard_reduces_only_the_requested_deformation(self):
        before = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        after = before.copy()
        after[2, 1] = -1.
        result, amount = prevent_inversion(before, after, [[0, 1, 2]], 1.)
        self.assertLess(amount, 1.)
        self.assertGreater(result[2, 1], 0.)
        np.testing.assert_allclose(result[:2], before[:2])

    def test_displacement_smoothing_tapers_at_protected_boundary(self):
        raw = np.zeros((7, 3))
        raw[:3, 0] = 1
        edges = np.array([[i, i + 1] for i in range(6)])
        mobility = np.array([1., 1., 1., .8, .5, .2, 0.])
        field = smooth_displacements(raw, edges, mobility)
        self.assertEqual(field[-1, 0], 0)
        self.assertTrue(np.all(np.diff(field[:, 0]) <= 1e-8))
        self.assertLess(np.max(np.abs(np.diff(field[:, 0]))), 1.)


if __name__ == '__main__':
    unittest.main()
