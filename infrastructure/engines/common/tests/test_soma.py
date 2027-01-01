import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soma import plant_feet, swing


class SwingTests(unittest.TestCase):
    def test_antiparallel_vectors_rotate_to_target(self):
        for start in (np.array([1., 0., 0.]), np.array([1., 2., 3.])):
            rotation = swing(start, -start)
            np.testing.assert_allclose(rotation @ start, -start, atol=1e-8)
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)

    def test_zero_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            swing(np.zeros(3), np.ones(3))


class PlantFeetTests(unittest.TestCase):
    def test_heel_contact_is_measured_and_normalized(self):
        names = ['Hips'] + [f'{side}{part}' for side in ('Left', 'Right')
                            for part in ('UpLeg', 'Leg', 'Foot', 'ToeBase')]
        bones = {name: i for i, name in enumerate(names)}
        parent = {}
        matrices = [np.eye(4) for _ in names]
        matrices[0][:3, 3] = [0, 2, 0]
        for side in ('Left', 'Right'):
            chain = [bones['Hips']] + [bones[f'{side}{part}'] for part in ('UpLeg', 'Leg', 'Foot', 'ToeBase')]
            for previous, current in zip(chain, chain[1:]):
                parent[current] = previous
            for index, position in zip(chain[1:], ([0, 2, 0], [0, 1, 0], [0, 0, 0], [0, 0, .2])):
                matrices[index][:3, 3] = position
        count = 8
        target = {i: np.repeat(np.eye(3)[None], count, axis=0) for i in range(len(names))}
        hips = np.column_stack((np.arange(count) * .01, np.full(count, 2.), np.zeros(count)))
        contacts = np.zeros((count, 6))
        contacts[:, 0] = 1
        result = plant_feet(bones, target, hips, lambda i: matrices[i], parent, contacts)
        self.assertEqual(result['contactSteps'], count - 1)
        self.assertAlmostEqual(result['speedBefore'], .15)
        self.assertGreater(result['before'], 0)
        self.assertLess(result['after'], result['before'])


if __name__ == '__main__':
    unittest.main()
