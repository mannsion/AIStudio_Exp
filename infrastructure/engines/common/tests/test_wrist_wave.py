"""Bounded wrist-wave timing, frame invariance and explicit replacement."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wrist_wave import apply_wrist_wave


class WristWaveTests(unittest.TestCase):
    def fixture(self, transform):
        bones, world = {}, []
        for side, sign in (('Left', 1), ('Right', -1)):
            for key, point in (('Hand', (0, 0, 0)), ('HandIndex1', (sign * .08, -.03, 0)),
                               ('HandPinky1', (sign * .08, .03, 0))):
                bones[side + key] = len(world)
                matrix = np.eye(4)
                matrix[:3, :3] = transform
                matrix[:3, 3] = transform @ np.asarray(point)
                world.append(matrix)
        return bones, lambda index: world[index]

    def test_two_cycles_preserve_source_and_other_tracks(self):
        bones, world = self.fixture(np.eye(3))
        frames, fps = 241, 60
        times = np.arange(frames) / fps
        source = np.column_stack((np.sin(times * .04), np.zeros(frames), np.zeros(frames), np.cos(times * .04)))
        other = np.tile([0., 0., 0., 1.], (frames, 1))
        tracks = {bones['RightHand']: source.copy(), bones['LeftHand']: other.copy(), 999: other.copy()}
        cue = {'side': 'right', 'start': .5, 'end': 3.5, 'cycles': 2, 'amplitudeDegrees': 18, 'mode': 'additive'}
        report = apply_wrist_wave(bones, world, tracks, lambda _: np.array([0., 0., 0., 1.]), frames, fps, cue)
        output = tracks[bones['RightHand']]
        outside = (times <= cue['start']) | (times >= cue['end'])
        np.testing.assert_allclose(output[outside], source[outside], atol=1e-12)
        np.testing.assert_array_equal(tracks[bones['LeftHand']], other)
        np.testing.assert_array_equal(tracks[999], other)
        inverse = source * np.array([-1., -1., -1., 1.])
        xyz = inverse[:, 3:4] * output[:, :3] + output[:, 3:4] * inverse[:, :3] + np.cross(inverse[:, :3], output[:, :3])
        scalar = inverse[:, 3] * output[:, 3] - np.sum(inverse[:, :3] * output[:, :3], axis=1)
        signed = 2 * np.arctan2(xyz @ np.asarray(report['axisHandLocal']), scalar)
        interval = (times > .5) & (times < 3.5)
        self.assertLessEqual(np.max(np.abs(signed)), math.radians(18) + 1e-12)
        maxima = np.flatnonzero((signed[1:-1] > signed[:-2]) & (signed[1:-1] > signed[2:])) + 1
        minima = np.flatnonzero((signed[1:-1] < signed[:-2]) & (signed[1:-1] < signed[2:])) + 1
        self.assertEqual(len([i for i in maxima if interval[i]]), 2)
        self.assertEqual(len([i for i in minima if interval[i]]), 2)
        self.assertLess(abs(signed[31]), .0003)
        self.assertLess(abs(signed[209]), .0003)

    def test_mirrored_and_rotated_palm_frames(self):
        transforms = (np.eye(3), np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
                      np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
        axes = {}
        for transform in transforms:
            bones, world = self.fixture(transform)
            for side in ('left', 'right'):
                cue = {'side': side, 'start': .5, 'end': 2.5, 'cycles': 2, 'amplitudeDegrees': 15, 'mode': 'additive'}
                report = apply_wrist_wave(bones, world, {}, lambda _: np.array([0., 0., 0., 1.]), 121, 30, cue)
                axes.setdefault(side, []).append(report['axisHandLocal'])
        for variants in axes.values():
            np.testing.assert_allclose(variants, np.broadcast_to(variants[0], (3, 3)), atol=1e-12)

    def test_invalid_or_implicit_modes_rejected(self):
        bones, world = self.fixture(np.eye(3))
        cue = {'side': 'left', 'start': .5, 'end': 2.5, 'cycles': 2, 'amplitudeDegrees': 15}
        with self.assertRaisesRegex(ValueError, 'explicit mode'):
            apply_wrist_wave(bones, world, {}, lambda _: np.array([0., 0., 0., 1.]), 121, 30, cue)
        with self.assertRaisesRegex(ValueError, 'supported bounds'):
            apply_wrist_wave(bones, world, {}, lambda _: np.array([0., 0., 0., 1.]), 121, 30, {**cue, 'mode': 'additive', 'amplitudeDegrees': 26})

    def test_override_is_explicit_and_returns_to_source(self):
        bones, world = self.fixture(np.eye(3))
        source = np.tile([math.sin(.2), 0, 0, math.cos(.2)], (121, 1))
        tracks = {bones['LeftHand']: source.copy()}
        cue = {'side': 'left', 'start': .5, 'end': 2.5, 'cycles': 2, 'amplitudeDegrees': 15, 'mode': 'override'}
        apply_wrist_wave(bones, world, tracks, lambda _: np.array([0., 0., 0., 1.]), 121, 30, cue)
        output = tracks[bones['LeftHand']]
        np.testing.assert_allclose(output[15], source[15], atol=1e-12)
        np.testing.assert_allclose(output[75], source[75], atol=1e-12)
        np.testing.assert_allclose(output[45], [0, 0, 0, 1], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
