"""Auxiliary twist tracks preserve swing and follow both axial controls."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soma import FOREARM_TWIST_HELPERS, _quat_product, forearm_twist_tracks, validate_deform_skeleton, MIXAMO


class ForearmTwistTests(unittest.TestCase):
    def setUp(self):
        names = list(MIXAMO) + list(FOREARM_TWIST_HELPERS)
        self.bones = {name: index for index, name in enumerate(names)}
        self.rest = lambda _index: np.array([0., 0., 0., 1.])
        self.tracks = {index: np.tile(self.rest(index), (3, 1)) for index in self.bones.values()}

    def rotation(self, axis, degrees):
        radians = math.radians(degrees) / 2
        return np.r_[np.array(axis) * math.sin(radians), math.cos(radians)]

    def test_forearm_and_hand_axial_turns_have_the_same_end_distribution(self):
        for source in ('LeftForeArm', 'LeftHand'):
            tracks = {index: value.copy() for index, value in self.tracks.items()}
            tracks[self.bones[source]][:] = self.rotation((0, 1, 0), 90)
            forearm_twist_tracks(self.bones, tracks, self.rest, 3)
            forearm = tracks[self.bones['LeftForeArm']]
            for number in range(4):
                helper = tracks[self.bones[f'aistudio:LeftForeArmTwist{number}']]
                world = _quat_product(forearm, helper)
                expected = self.rotation((0, 1, 0), 90 * number / 3)
                np.testing.assert_allclose(world, np.tile(expected, (3, 1)), atol=1e-8)

    def test_wrist_swing_does_not_twist_helpers(self):
        tracks = {index: value.copy() for index, value in self.tracks.items()}
        tracks[self.bones['LeftHand']][:] = self.rotation((1, 0, 0), 90)
        forearm_twist_tracks(self.bones, tracks, self.rest, 3)
        for number in range(4):
            np.testing.assert_allclose(tracks[self.bones[f'aistudio:LeftForeArmTwist{number}']],
                                       np.tile(self.rest(0), (3, 1)), atol=1e-8)

    def test_combined_negative_twist_and_wrist_swing(self):
        tracks = {index: value.copy() for index, value in self.tracks.items()}
        tracks[self.bones['LeftForeArm']][:] = self.rotation((0, 1, 0), -30)
        hand = _quat_product(self.rotation((1, 0, 0), 50), self.rotation((0, 1, 0), -60))
        tracks[self.bones['LeftHand']][:] = hand
        forearm_twist_tracks(self.bones, tracks, self.rest, 3)
        for number in range(4):
            helper = tracks[self.bones[f'aistudio:LeftForeArmTwist{number}']]
            world = _quat_product(tracks[self.bones['LeftForeArm']], helper)
            np.testing.assert_allclose(world, np.tile(self.rotation((0, 1, 0), -90 * number / 3), (3, 1)), atol=1e-8)

    def test_equivalent_quaternion_signs_do_not_change_helper_pose(self):
        tracks = {index: value.copy() for index, value in self.tracks.items()}
        tracks[self.bones['LeftForeArm']][:] = -self.rotation((0, 1, 0), 90)
        tracks[self.bones['LeftForeArm']][1] *= -1
        forearm_twist_tracks(self.bones, tracks, self.rest, 3)
        actual = tracks[self.bones['aistudio:LeftForeArmTwist0']]
        expected = np.tile(self.rotation((0, 1, 0), -90), (3, 1))
        np.testing.assert_allclose(actual, expected, atol=1e-8)

    def test_exact_complete_helper_contract(self):
        names = ['mixamorig:' + name for name in MIXAMO] + list(FOREARM_TWIST_HELPERS)
        parents = {name: 'mixamorig:' + parent for name, parent in FOREARM_TWIST_HELPERS.items()}
        self.assertEqual(validate_deform_skeleton(names, parents), {'core': 52, 'helpers': 8, 'breasts': 0})
        with self.assertRaises(ValueError):
            validate_deform_skeleton(names[:-1], parents)
        with self.assertRaises(ValueError):
            validate_deform_skeleton(names + ['aistudio:UnknownTwist'], parents)
        parents[names[-1]] = 'mixamorig:Hips'
        with self.assertRaises(ValueError):
            validate_deform_skeleton(names, parents)


if __name__ == '__main__':
    unittest.main()
