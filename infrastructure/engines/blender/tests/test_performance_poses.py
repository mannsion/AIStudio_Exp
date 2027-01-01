import unittest

import numpy as np

from anatomy.performance_poses import angle, select_peaks


class PerformancePeaksTest(unittest.TestCase):
    def test_peak_selection_uses_torso_relative_shoulder_direction(self):
        turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        upper = np.array([[1., 0., 0.], [0., 1., 0.], [0., 1., 0.]])
        forearm = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 1., 0.]])
        result = select_peaks([1., 0., 0.], upper, forearm, [np.eye(3), np.eye(3), turn])
        self.assertEqual(result['elbow']['sourceFrame'], 1)
        self.assertAlmostEqual(result['elbow']['angleDegrees'], 90.)
        self.assertEqual(result['shoulder']['sourceFrame'], 1)
        self.assertAlmostEqual(result['shoulder']['angleDegrees'], 90.)

    def test_degenerate_and_nonfinite_samples_fail(self):
        with self.assertRaises(ValueError):
            angle([0., 0., 0.], [1., 0., 0.])
        with self.assertRaises(ValueError):
            select_peaks([1., 0., 0.], [[float('nan'), 0., 0.]], [[1., 0., 0.]], [np.eye(3)])


if __name__ == '__main__':
    unittest.main()
