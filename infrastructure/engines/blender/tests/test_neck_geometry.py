"""Bounded neck art direction keeps the head and distal anatomy coherent."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from anatomy.neck_geometry import deform, settings, translate_face_targets
from anatomy.face_field import deform as deform_face


class NeckGeometryTests(unittest.TestCase):
    def test_head_rigid_neck_bounded_distal_fixed(self):
        points = np.array([[0, 0, .8], [.05, .04, .85], [0, 0, .9], [.05, -.04, .95],
                           [.2, 0, .95], [.5, 0, .85], [0, 0, 0]])
        np.testing.assert_allclose(deform(points, (0, 0, .8), (0, 0, .9), 1.), points)
        result = deform(points, (0, 0, .8), (0, 0, .9), 1., shorten=.15, width=.10, depth=.10)
        np.testing.assert_allclose(result[0], points[0])
        np.testing.assert_allclose(result[2] - points[2], (0, 0, -.015))
        np.testing.assert_allclose(result[3] - points[3], (0, 0, -.015))
        np.testing.assert_allclose(result[4:], points[4:])
        self.assertAlmostEqual(result[1, 1], .036)
        self.assertAlmostEqual(result[1, 0], .045)
        self.assertGreater(result[2, 2], result[1, 2])
        with self.assertRaises(ValueError):
            deform(points, (0, 0, .8), (0, 0, .9), 1., shorten=.3)

    def test_art_direction_settings_are_opt_in_and_bounded(self):
        self.assertEqual(settings({}), {'neckShorten': 0, 'neckWidthReduction': 0, 'neckDepthReduction': 0})
        self.assertEqual(settings({'neckShorten': .15, 'neckWidthReduction': .1, 'neckDepthReduction': .1})['neckShorten'], .15)
        with self.assertRaises(ValueError):
            settings({'neckDepthReduction': float('nan')})

    def test_face_fit_keeps_translated_head(self):
        anchors = np.array([[-.03, 0, .96], [.03, 0, .96], [0, -.02, .94], [0, 0, .93], [0, 0, .90]])
        targets = anchors + np.array([.001, 0, .004])
        points = np.array([[0, 0, .98], [.02, 0, .93], [0, -.02, .91]])
        shift = .015
        expected = deform_face(points, anchors, targets, 1., .85, 0)
        moved_targets, moved_neck = translate_face_targets(targets, .85, shift)
        delta = np.array([0, 0, -shift])
        result = deform_face(points + delta, anchors + delta, moved_targets, 1., moved_neck, 0)
        np.testing.assert_allclose(result, expected + delta, atol=1e-12)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
