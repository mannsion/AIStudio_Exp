"""Registered skin-only face calibration and feature exclusion."""
import unittest
import numpy as np

from skin.face_balance import feature_exclusion, local_skin_offsets, skin_support
from skin.scalp import surface_low_frequency


class FaceBalanceTests(unittest.TestCase):
    def test_skin_anchors_exclude_features_and_preserve_local_color_offset(self):
        landmarks = np.zeros((478, 2), dtype=np.float64)
        groups = (((33, 133, 160, 158, 153, 144, 70, 63, 105, 66, 107), (20, 20)),
                  ((362, 263, 385, 387, 373, 380, 336, 296, 334, 293, 300), (80, 20)),
                  ((61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91), (50, 60)),
                  ((1, 2, 98, 327), (50, 40)))
        for indices, point in groups:
            landmarks[list(indices)] = point
        anchors = {151: (50, 5), 50: (25, 45), 205: (30, 50), 280: (75, 45), 425: (70, 50)}
        for index, point in anchors.items():
            landmarks[index] = point
        xy = np.repeat(np.asarray(list(anchors.values()), dtype=np.float64), 30, axis=0)
        xy = np.vstack([xy, [[20, 20], [50, 60]]])
        color = np.tile([.65, .5, .4], (len(xy), 1))
        color[-2:] = 0
        existing = color + np.array([.04, .02, -.01])
        position = np.c_[xy / 100, np.zeros(len(xy))]
        offsets, report = local_skin_offsets(position, xy, color, existing, landmarks, 1.)
        self.assertEqual(report['skinSamples'], 150)
        np.testing.assert_allclose(offsets, np.tile([.04, .02, -.01], (len(xy), 1)), atol=1e-6)
        self.assertEqual(feature_exclusion(xy, landmarks)[-2:].tolist(), [True, True])
        self.assertEqual(len(skin_support(xy, color, landmarks, anchors=(151,), minimum=16)), 30)
        path = np.c_[np.linspace(.25, .75, 101), np.full(101, .45), np.zeros(101)]
        positions = np.vstack([position, path, path[50]])
        xy_extended = np.vstack([xy, np.full((102, 2), 1000.)])
        colors = np.vstack([color, np.tile([.65, .5, .4], (102, 1))])
        modified = colors.copy()
        modified[:150] += np.repeat(np.array([[.02, 0, 0], [.04, 0, 0], [.06, 0, 0], [.08, 0, 0], [.10, 0, 0]]), 30, axis=0)
        smooth, _ = local_skin_offsets(positions, xy_extended, colors, modified, landmarks, 1.)
        values = smooth[len(position):-1, 0]
        self.assertLess(float(np.max(np.abs(np.diff(values)))), .01)
        np.testing.assert_allclose(smooth[-1], smooth[len(position) + 50], atol=1e-7)

    def test_feature_vertices_do_not_bias_surface_low_frequency(self):
        points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        uv = np.array([[.2, .2], [.8, .2], [.2, .8]])
        base = np.full((32, 32, 3), .7, dtype=np.float32)
        base[24:28, 5:9] = .05
        low, report = surface_low_frequency(points, uv, np.array([[0, 1, 2]]), base, 1., valid=np.array([False, True, True]))
        self.assertEqual(report['excludedFeatureVertices'], 1)
        np.testing.assert_allclose(low, .7, atol=1e-5)


if __name__ == '__main__':
    unittest.main()
