import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loop import take_off_travel
from motion_quality import knee_flexion, settled
from sole import Sole, support_line
from soma import plant_feet, runs_of, swing, two_bone, tuck_arms

NAMES = ['Hips'] + [f'{side}{part}' for side in ('Left', 'Right') for part in ('UpLeg', 'Leg', 'Foot', 'ToeBase')]
BONES = {name: i for i, name in enumerate(NAMES)}
FLOOR = 0.0


def rig(pitch_degrees):
    """Two one-unit legs standing on feet that rest pointed down by `pitch_degrees`: a heel in the air. Returns bones, parents, rest matrices, soles."""
    matrices = [np.eye(4) for _ in NAMES]
    parent = {}
    matrices[0][:3, 3] = [0, 2.1, 0]
    soles = {}
    for side, x in (('Left', 0.1), ('Right', -0.1)):
        chain = [BONES['Hips']] + [BONES[f'{side}{part}'] for part in ('UpLeg', 'Leg', 'Foot', 'ToeBase')]
        for previous, current in zip(chain, chain[1:]):
            parent[current] = previous
        for index, position in zip(chain[1:], ([x, 2.1, 0], [x, 1.1, 0], [x, 0.1, 0], [x, 0.0 + 0.02, 0.15])):
            matrices[index][:3, 3] = position
    slope = np.tan(np.radians(pitch_degrees))
    for side, x in (('Left', 0.1), ('Right', -0.1)):
        z = np.linspace(-0.08, 0.25, 60)
        # the sole is a ramp from the heel to the ball (z = 0.15), the toes lie flat beyond it; an upper surface above
        low = np.where(z < 0.15, (0.15 - z) * slope, 0.0)
        points = np.concatenate([np.stack([np.full_like(z, x), low, z], axis=1), np.stack([np.full_like(z, x), low + 0.06, z], axis=1)])
        z2 = np.concatenate([z, z])
        links = np.zeros((len(points), 4), dtype=np.int64)
        links[z2 >= 0.15, 0] = 1
        weights = np.zeros((len(points), 4))
        weights[:, 0] = 1.0
        joints = [BONES[f'{side}Foot'], BONES[f'{side}ToeBase']]
        soles[side] = Sole(None, BONES, lambda i: matrices[i], side, (points, links, weights, joints))
    return parent, matrices, soles


class SoleTests(unittest.TestCase):
    def test_a_pointed_rest_is_read_and_laid_flat(self):
        _, _, soles = rig(24)
        for sole in soles.values():
            self.assertAlmostEqual(sole.pitch, 24, delta=1.5)
            # the turn that lays it flat lifts the toes: the sole's direction comes level
            direction = np.array([0, -np.tan(np.radians(24)), 1.0])
            level = sole.flat @ (direction / np.linalg.norm(direction))
            self.assertAlmostEqual(level[1], 0, delta=0.03)

    def test_a_flat_rest_is_left_alone(self):
        _, _, soles = rig(0)
        for sole in soles.values():
            self.assertAlmostEqual(sole.pitch, 0, delta=1.0)
            np.testing.assert_allclose(sole.flat, np.eye(3))

    def test_support_line_is_the_longest_straight_edge_of_the_profile(self):
        s = np.linspace(0, 1, 50)
        y = np.where(s < 0.7, (0.7 - s) * 0.4, 0.0) + 0.05 * np.sin(s * 9) ** 2 * (s > 0.7)
        s_heel, y_heel, s_ball, y_ball = support_line(s, y, 0.7)
        self.assertLess(s_heel, 0.1)
        self.assertAlmostEqual((y_ball - y_heel) / (s_ball - s_heel), -0.4, delta=0.05)


class PlantedFeetOnTheFloor(unittest.TestCase):
    def solve(self, hips_height, contacts):
        parent, matrices, soles = rig(24)
        count = len(contacts)
        target = {i: np.repeat(np.eye(3)[None], count, axis=0) for i in range(len(NAMES))}
        for side in ('Left', 'Right'):
            target[BONES[f'{side}Foot']] = np.repeat(soles[side].flat[None], count, axis=0)
        hips = np.column_stack((np.arange(count) * 0.0, np.full(count, hips_height), np.zeros(count)))
        result = plant_feet(BONES, target, hips, lambda i: matrices[i], parent, contacts, 30, soles, FLOOR, 0.995)
        return target, hips, soles, matrices, parent, result

    def sole_heights(self, side, target, hips, soles, matrices, parent):
        offset = lambda child: matrices[child][:3, 3] - matrices[parent[child]][:3, 3]
        up, leg, foot, toe = (BONES[f'{side}{name}'] for name in ('UpLeg', 'Leg', 'Foot', 'ToeBase'))
        hip = hips + np.einsum('tij,j->ti', target[BONES['Hips']], offset(up))
        knee = hip + np.einsum('tij,j->ti', target[up], offset(leg))
        ankle = knee + np.einsum('tij,j->ti', target[leg], offset(foot))
        toes = ankle + np.einsum('tij,j->ti', target[foot], offset(toe))
        points = soles[side].points(target[foot], ankle, target[toe], toes)
        return points[:, soles[side].heel, 1].min(axis=1), points[:, soles[side].front, 1].min(axis=1)

    def test_a_flat_step_puts_heel_and_ball_on_the_floor(self):
        contacts = np.zeros((12, 6))
        contacts[:, :2] = 1
        contacts[:, 3:5] = 1
        target, hips, soles, matrices, parent, result = self.solve(2.1, contacts)
        for side in ('Left', 'Right'):
            heel, ball = self.sole_heights(side, target, hips, soles, matrices, parent)
            self.assertLess(abs(heel[3:-3] - FLOOR).max(), 0.004)
            self.assertLess(abs(ball[3:-3] - FLOOR).max(), 0.004)

    def test_legs_too_long_for_the_pelvis_height_lower_it_and_bend(self):
        contacts = np.zeros((12, 6))
        contacts[:, :2] = 1
        contacts[:, 3:5] = 1
        _, hips, _, _, _, result = self.solve(2.2, contacts)
        self.assertGreater(result['pelvisLowered'], 0.1)
        self.assertLess(hips[:, 1].max(), 2.2)

    def test_a_foot_in_the_air_is_never_left_through_the_floor(self):
        contacts = np.zeros((12, 6))
        target, hips, soles, matrices, parent, _ = self.solve(2.1, contacts)
        heel, ball = self.sole_heights('Left', target, hips, soles, matrices, parent)
        self.assertGreater(min(heel.min(), ball.min()), FLOOR - 0.004)


class SmallPieces(unittest.TestCase):
    def test_runs_wrap_round_a_cycle(self):
        flag = np.array([1, 1, 0, 0, 1, 1, 1, 0, 1, 1], dtype=bool)
        found = runs_of(flag, cyclic=True)
        self.assertEqual(sorted(map(list, found)), [[4, 5, 6], [8, 9, 0, 1]])
        self.assertEqual([list(run) for run in runs_of(flag)], [[0, 1], [4, 5, 6], [8, 9]])

    def test_settled_takes_the_edges_off(self):
        flag = np.zeros(12, dtype=bool)
        flag[2:10] = True
        self.assertEqual(list(np.nonzero(settled(flag))[0]), [4, 5, 6, 7])

    def test_a_straight_leg_has_no_flexion_and_a_back_bend_is_positive(self):
        pelvis = np.repeat(np.eye(3)[None], 2, axis=0)
        hip = np.zeros((2, 3))
        knee = np.array([[0, -1, 0], [0, -1, 0.3]], dtype=float)
        ankle = np.array([[0, -2, 0], [0, -1.9, -0.2]], dtype=float)
        flexion = knee_flexion(hip, knee, ankle, pelvis)
        self.assertAlmostEqual(flexion[0], 0, places=5)
        self.assertGreater(flexion[1], 20)

    def test_two_bone_never_bends_the_wrong_way_from_a_straight_leg(self):
        root, joint = np.zeros(3), np.array([0, -1, -1e-9])  # just past straight, backwards
        for goal in (np.array([0, -2.1, 0]), np.array([0, -1.99, 0])):
            knee, _ = two_bone(root, joint, goal, 1.0, 1.0, np.array([0, 0, 1.0]), 0.995)
            self.assertGreater(knee[2], 0.05)

    def test_the_travel_of_a_cycle_comes_off_and_it_closes(self):
        path = np.column_stack((np.zeros(11), 1 + 0.01 * np.sin(np.linspace(0, 2 * np.pi, 11)), np.linspace(0, 5, 11)))
        flat, drift = take_off_travel(path)
        np.testing.assert_allclose(drift, [0, path[-1, 1] - path[0, 1], 5], atol=1e-9)
        np.testing.assert_allclose(flat[-1], flat[0])
        self.assertLess(np.ptp(flat[:, 2]), 1e-9)


class HangingArms(unittest.TestCase):
    def build(self, elevation_degrees):
        names = ['Hips', 'Spine2', 'Head', 'LeftFoot', 'LeftArm', 'LeftForeArm', 'RightArm', 'RightForeArm']
        bones = {name: i for i, name in enumerate(names)}
        parent = {bones['Spine2']: bones['Hips'], bones['Head']: bones['Spine2'], bones['LeftFoot']: bones['Hips'], bones['LeftArm']: bones['Spine2'],
                  bones['LeftForeArm']: bones['LeftArm'], bones['RightArm']: bones['Spine2'], bones['RightForeArm']: bones['RightArm']}
        places = {'Hips': [0, 1, 0], 'Spine2': [0, 1.4, 0], 'Head': [0, 1.7, 0], 'LeftFoot': [0.1, 0, 0], 'LeftArm': [0.2, 1.5, 0], 'LeftForeArm': [0.5, 1.5, 0],
                  'RightArm': [-0.2, 1.5, 0], 'RightForeArm': [-0.5, 1.5, 0]}
        world = {bones[n]: np.eye(4) for n in names}
        for n, p in places.items():
            world[bones[n]][:3, 3] = p
        # the arms hang `elevation_degrees` out from straight down: the whole arm turned about the front axis from the horizontal rest
        angle = np.radians(90 - elevation_degrees)
        turn = lambda sign: np.array([[np.cos(angle), -sign * np.sin(angle), 0], [sign * np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        target = {i: np.repeat(np.eye(3)[None], 4, axis=0) for i in bones.values()}
        target[bones['LeftArm']][:] = turn(-1)
        target[bones['RightArm']][:] = turn(1)
        return bones, parent, world, target

    def test_an_arm_that_hangs_is_brought_in_and_one_held_out_is_not(self):
        for degrees, moved in ((22, True), (80, False)):
            bones, parent, world, target = self.build(degrees)
            before = target[bones['LeftArm']].copy()
            least = tuck_arms(bones, target, np.tile([0, 1, 0.0], (4, 1)), lambda i: world[i], parent)
            if moved:
                self.assertGreater(least, 4)
                self.assertFalse(np.allclose(before, target[bones['LeftArm']]))
            else:
                self.assertLess(least, 0.5)


if __name__ == '__main__':
    unittest.main()
