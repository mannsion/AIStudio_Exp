"""Native crown correctives preserve rigidity through blended jaw poses."""
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.face.dental import crown_partition, rigid_crown_targets, upper_arch_seating


class NativeDentalTests(unittest.TestCase):
    def test_seating_scales_with_arch_and_keeps_lower_teeth_fixed(self):
        basis = np.array([[0, 0, 0], [1, 0, 0], [.5, .5, 0],
                          [.5, .02, 0], [.5, 2, 0], [.5, -.1, -1]], float)
        upper = np.array([0, 1, 2])
        shell = np.array([3, 4])
        labels = ['upper'] * 5 + ['lower']
        delta = upper_arch_seating(basis, upper, shell, labels, [upper])
        np.testing.assert_allclose(delta[upper], np.tile(delta[0], (len(upper), 1)))
        np.testing.assert_allclose(delta[5], 0)
        self.assertGreater(np.linalg.norm(delta[3]), np.linalg.norm(delta[4]))
        np.testing.assert_allclose(upper_arch_seating(basis * 2, upper, shell, labels, [upper]), delta * 2)

    def test_crowns_stay_rigid_and_shell_follows_at_attachment(self):
        basis = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                          [.1, .1, 0], [.2, .1, 0], [.1, .2, 0],
                          [.8, .8, 0], [.9, .8, 0], [.8, .9, 0]], float)
        edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0],
                          [4, 5], [5, 6], [6, 4], [7, 8], [8, 9], [9, 7]])
        labels = ['upper', 'upper', 'lower', 'lower'] + ['upper'] * 3 + ['lower'] * 3
        shell, upper, lower, uc, lc = crown_partition(edges, labels)
        angle = math.radians(23)
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                             [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        posed = basis.copy()
        posed[lower] = basis[lower] @ rotation + [.1, -.2, .03]
        posed[upper] += [.03, .02, 0]
        targets, corrections = rigid_crown_targets(basis, {'jawOpen': posed, 'mouthSmileLeft': posed},
                                                     upper, lower, shell, labels, (uc, lc))
        np.testing.assert_allclose(targets['jawOpen'][upper], basis[upper])
        np.testing.assert_allclose(targets['mouthSmileLeft'][lower], basis[lower])
        pair = (lower[0], lower[1])
        distance = np.linalg.norm(basis[pair[0]] - basis[pair[1]])
        for w in np.linspace(0, 1, 41):
            current = basis + w * (targets['jawOpen'] - basis)
            for name, center in zip(('__dentalJaw_25', '__dentalJaw_50', '__dentalJaw_75'), (.25, .5, .75)):
                current += max(0, 1 - abs(w - center) / .25) * corrections[name]
            self.assertLess(abs(np.linalg.norm(current[pair[0]] - current[pair[1]]) / distance - 1), .002)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
