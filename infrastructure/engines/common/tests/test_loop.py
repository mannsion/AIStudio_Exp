import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loop import close_loop, find_cycle
from motion_quality import loop_seam


def take(frames=240, fps=30, speed=lambda t: 1.3):
    """A hips path walking forward at `speed(t)` and two bones swinging at a period of 1.1 s, a little off from one cycle to the next."""
    t = np.arange(frames) / fps
    swing = 0.5 * np.sin(2 * np.pi * t / 1.1) + 0.02 * t
    quats = {0: np.stack([np.zeros(frames), np.sin(swing / 2), np.zeros(frames), np.cos(swing / 2)], axis=1),
             1: np.stack([np.sin(swing / 4), np.zeros(frames), np.zeros(frames), np.cos(swing / 4)], axis=1)}
    z = np.cumsum(np.array([speed(x) for x in t])) / fps
    positions = np.stack([np.zeros(frames), 1 + 0.02 * np.sin(2 * np.pi * t / 0.55), z], axis=1)
    return {'Hips': 0, 'LeftUpLeg': 1}, quats, positions, t


class LoopTests(unittest.TestCase):
    def test_a_cycle_closes_in_pose_and_in_speed(self):
        names, quats, positions, _ = take()
        closed, path, info = close_loop(names, quats, positions, 30, 2.2, in_place=False)
        for track in closed.values():
            np.testing.assert_allclose(track[0], track[-1], atol=1e-9)
        pose, speed = loop_seam(names, closed, len(path))
        self.assertLess(pose, 1e-6)
        self.assertLess(speed, 0.5)

    def test_the_cycle_is_cut_where_the_speed_is_steady(self):
        # the body sets off over the first two seconds and walks steadily after
        names, quats, positions, t = take(speed=lambda x: min(1.3, 0.65 * x))
        speeds = np.r_[0.0, np.diff(positions[:, 2])] * 30
        start, end, _ = find_cycle(names, quats, positions[:, 1], 30, 2.2, speeds)
        self.assertGreater(start, 45)


if __name__ == '__main__':
    unittest.main()
