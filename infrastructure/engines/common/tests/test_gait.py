import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gait import gait_class, gait_numbers, gait_score
from soma import SOMA


def take(seconds, speed, period, stance, lift=0.12, fps=30):
    """A synthetic take: the hips go forward at `speed`, each foot is down for `stance` of every `period` seconds, the other foot half a period later; a swing foot rises by `lift`."""
    t = np.arange(int(seconds * fps)) / fps
    joints = np.zeros((len(t), 77, 3))
    joints[:, SOMA.index('Hips')] = np.c_[np.zeros(len(t)), np.full(len(t), 0.95), speed * t]
    contacts = np.zeros((len(t), 6), dtype=bool)
    for side, offset in (('Left', 0.0), ('Right', 0.5)):
        phase = ((t / period) + offset) % 1.0
        down = phase < stance
        height = np.where(down, 0.07, 0.07 + lift * np.sin(np.pi * (phase - stance) / max(1 - stance, 1e-9)).clip(0))
        joints[:, SOMA.index(side + 'Foot'), 1] = height
        joints[:, SOMA.index(side + 'Foot'), 2] = joints[:, SOMA.index('Hips'), 2]
        joints[:, SOMA.index(side + 'Shin')] = joints[:, SOMA.index('Hips')] + np.array([0, -0.45, 0.02])
        joints[:, SOMA.index(side + 'Leg')] = joints[:, SOMA.index('Hips')] + np.array([0, -0.05, 0])
        base = 0 if side == 'Left' else 3
        contacts[:, base:base + 3] = down[:, None]
    return joints, contacts


class GaitTests(unittest.TestCase):
    def test_words_say_the_class(self):
        self.assertEqual(gait_class('A person walks forward at a relaxed, natural pace.', True), 'walk')
        self.assertEqual(gait_class('A person runs forward fast.', True), 'run')
        self.assertEqual(gait_class('A person jogs forward at an easy pace.', True), 'run')
        self.assertEqual(gait_class('A person stands relaxed, breathing calmly and shifting their weight slightly.', True), 'idle')
        self.assertIsNone(gait_class('A person stands up from the floor and stands upright.', True))
        self.assertIsNone(gait_class('A person walks forward.', False))
        self.assertIsNone(gait_class('A person waves hello with their right hand raised.', True))

    def test_a_walk_has_no_flight_and_a_run_has(self):
        walk = gait_numbers(*take(7, 1.3, 1.1, 0.6))
        run = gait_numbers(*take(7, 3.4, 0.7, 0.35))
        self.assertEqual(walk['flight'], 0)
        self.assertGreater(run['flight'], 0.2)
        self.assertAlmostEqual(walk['speed'], 1.3, delta=0.05)
        self.assertAlmostEqual(walk['cadence'], 2 / 1.1, delta=0.2)

    def test_the_better_walk_scores_lower_and_a_jog_is_not_a_walk(self):
        walk = gait_numbers(*take(7, 1.25, 1.1, 0.6, lift=0.1))
        jog = gait_numbers(*take(7, 2.4, 0.6, 0.35, lift=0.3))
        self.assertLess(gait_score('walk', walk), 2)
        self.assertGreater(gait_score('walk', jog), 10)
        self.assertLess(gait_score('run', gait_numbers(*take(7, 3.4, 0.7, 0.35, lift=0.25))), gait_score('run', jog))

    def test_an_idle_that_steps_scores_worse_than_one_that_stands(self):
        still = gait_numbers(*take(7, 0.0, 1.1, 1.0, lift=0.0))
        stepping = gait_numbers(*take(7, 0.0, 1.1, 0.6, lift=0.12))
        self.assertEqual(gait_score('idle', still), 0)
        self.assertGreater(gait_score('idle', stepping), 5)


if __name__ == '__main__':
    unittest.main()
