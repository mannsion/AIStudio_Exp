"""Hand cues preserve other tracks and require explicit animation replacement."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soma import hand_poses, hand_surface_frame


class HandPoseTests(unittest.TestCase):
    def setUp(self):
        self.bones, self.world = {}, []
        for side, direction in (('Left', 1), ('Right', -1)):
            for finger, across in (('', 0), ('Thumb', -.03), ('Index', -.02), ('Middle', 0), ('Ring', .02), ('Pinky', .04)):
                for number in ((0,) if not finger else (1, 2, 3)):
                    key = side + 'Hand' + (finger + str(number) if finger else '')
                    self.bones[key] = len(self.world)
                    matrix = np.eye(4)
                    matrix[:3, 3] = (direction * .03 * number, across, 0)
                    self.world.append(matrix)
        self.rest = lambda _index: np.array((0., 0., 0., 1.))
        self.rest_world = lambda index: self.world[index]
        self.frames, self.fps = 30, 10

    def apply(self, tracks, cues):
        return hand_poses(self.bones, self.rest_world, tracks, self.rest, self.frames, self.fps, cues)

    def test_two_hands_can_use_distinct_bounded_cues(self):
        sentinel = np.tile([.1, 0, 0, math.sqrt(.99)], (self.frames, 1))
        tracks = {999: sentinel.copy()}
        self.apply(tracks, [{'side': 'left', 'pose': 'relaxed', 'start': .5, 'end': 2.5, 'blend': .5},
                            {'side': 'right', 'pose': 'fist', 'start': 0, 'end': 3}])
        np.testing.assert_array_equal(tracks[999], sentinel)
        left = tracks[self.bones['LeftHandIndex1']]
        right = tracks[self.bones['RightHandIndex1']]
        np.testing.assert_allclose(left[0], self.rest(0))
        np.testing.assert_allclose(left[5], self.rest(0))
        self.assertGreater(np.linalg.norm(left[10, :3]), 0)
        np.testing.assert_allclose(left[25], self.rest(0))
        self.assertGreater(np.linalg.norm(right[10, :3]), np.linalg.norm(left[10, :3]))
        self.assertAlmostEqual(np.linalg.norm(right[10]), 1)
        self.assertLess(left[10, 1] * right[10, 1], 0)

    def test_animated_fingers_reject_unless_explicitly_overwritten(self):
        animated = np.tile(self.rest(0), (self.frames, 1))
        animated[-1] = [0, math.sin(.1), 0, math.cos(.1)]
        tracks = {self.bones['LeftHandIndex1']: animated.copy()}
        cue = {'side': 'left', 'pose': 'open', 'start': 0, 'end': 3}
        with self.assertRaisesRegex(ValueError, 'contain animation'):
            self.apply(tracks, [cue])
        np.testing.assert_array_equal(tracks[self.bones['LeftHandIndex1']], animated)
        self.apply(tracks, [{**cue, 'overwriteAnimated': True}])
        np.testing.assert_allclose(tracks[self.bones['LeftHandIndex1']][-1], self.rest(0))

    def test_rejects_overlapping_or_out_of_range_cues(self):
        cue = {'side': 'left', 'pose': 'relaxed', 'start': 0, 'end': 2}
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.apply({}, [cue, {**cue, 'start': 1, 'end': 3}])
        with self.assertRaisesRegex(ValueError, 'fit the clip'):
            self.apply({}, [{**cue, 'end': 4}])

    def test_relaxed_curls_toward_anatomical_palm_for_rotated_rigs(self):
        rotations = [np.eye(3), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
                     np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])]
        for rotation in rotations:
            world = []
            for original in self.world:
                matrix = np.eye(4)
                matrix[:3, :3] = rotation @ original[:3, :3]
                matrix[:3, 3] = rotation @ original[:3, 3]
                world.append(matrix)
            tracks = {}
            hand_poses(self.bones, lambda index: world[index], tracks, self.rest, self.frames, self.fps,
                       [{'side': side.lower(), 'pose': 'relaxed', 'start': 0, 'end': 3} for side in ('Left', 'Right')])
            for side in ('Left', 'Right'):
                point = lambda suffix: world[self.bones[side + 'Hand' + suffix]][:3, 3]
                palm, dorsal = hand_surface_frame(side, point(''), point('Index1'), point('Pinky1'))
                np.testing.assert_allclose(palm, -dorsal, atol=1e-12)
                for finger in ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky'):
                    name = side + 'Hand' + finger + '1'
                    direction = point(finger + '2') - point(finger + '1')
                    local = rotation.T @ direction
                    q = tracks[self.bones[name]][0]
                    curled = local + 2 * np.cross(q[:3], np.cross(q[:3], local) + q[3] * local)
                    displacement = rotation @ curled - direction
                    self.assertGreater(float(displacement @ palm), 0, (side, finger, rotation.tolist()))


if __name__ == '__main__':
    unittest.main()
