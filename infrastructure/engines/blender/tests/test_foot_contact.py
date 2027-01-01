"""Retained contact selection and surface-marker summaries."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'anatomy'))
from foot_contact import contact_summary, sample_indices


class FootContactTests(unittest.TestCase):
    def test_heel_to_toe_transitions_and_sliding(self):
        flags = np.zeros((8, 6))
        flags[1:4, 0] = 1
        flags[3:6, 1] = 1
        flags[5:8, 3] = 1
        self.assertEqual(sample_indices(8, flags), [0, 1, 3, 4, 5, 6, 7])
        positions = np.zeros((8, 4, 3))
        positions[:, 0, 0] = np.arange(8) * .01
        positions[:, 0, 2] = .02
        report = contact_summary(positions, flags, -.01)
        self.assertEqual(report['leftHeel']['contactFrames'], 3)
        self.assertEqual(report['leftHeel']['consecutivePairs'], 2)
        self.assertAlmostEqual(report['leftHeel']['horizontalStepP95'], .01)
        self.assertAlmostEqual(report['leftHeel']['heightP95AboveInferredFloor'], .03)
        self.assertIsNone(report['rightToe']['horizontalStepP95'])
        with self.assertRaises(ValueError):
            sample_indices(8, np.zeros((7, 6)))


if __name__ == '__main__':
    unittest.main()
