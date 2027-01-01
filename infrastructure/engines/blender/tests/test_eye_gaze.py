import math
import sys
import unittest

import numpy as np

sys.path.insert(0, '/engine/tools')
from anatomy.face.eye_gaze import KNOTS, gaze_weights, neutral_similarity, rigid_gaze


def rotation(axis, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) if axis == 'z' else np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class EyeGazeTests(unittest.TestCase):
    def test_neutral_similarity_rejects_wrong_correspondence(self):
        rng = np.random.default_rng(3)
        source = np.vstack((rng.normal(size=(20, 3)) * .1 + [-1., 0., 0.],
                            rng.normal(size=(20, 3)) * .1 + [1., 0., 0.]))
        fitted = source * .7 + [0., 1., 2.]
        restored, report = neutral_similarity(source, fitted)
        self.assertTrue(np.allclose(restored, fitted))
        self.assertLess(max(item['relativeRms'] for item in report), 1e-10)
        with self.assertRaises(ValueError):
            neutral_similarity(source, fitted[::-1])

    def test_partial_combined_gaze_is_nearly_rigid_and_other_eye_stays_fixed(self):
        rng = np.random.default_rng(7)
        cloud = rng.normal(size=(60, 3))
        cloud /= np.linalg.norm(cloud, axis=1)[:, None]
        basis = np.vstack((cloud * .2 + [-1., 0., 0.], cloud * .2 + [1., 0., 0.]))
        targets = {}
        for side, start, center in (('Left', 0, np.array([-1., 0., 0.])), ('Right', 60, np.array([1., 0., 0.]))):
            for direction, axis, angle in (('In', 'z', -.24 if side == 'Left' else .24), ('Out', 'z', .24 if side == 'Left' else -.24), ('Up', 'x', -.18), ('Down', 'x', .18)):
                target = basis.copy()
                target[start:start + 60] = (basis[start:start + 60] - center) @ rotation(axis, angle).T + center
                targets[f'eyeLook{direction}{side}'] = target
        endpoints, arcs, crosses, _, angles = rigid_gaze(basis, targets)
        self.assertAlmostEqual(angles['eyeLookInLeft']['degrees'], -math.degrees(.24))
        self.assertAlmostEqual(angles['eyeLookOutRight']['degrees'], -math.degrees(.24))
        self.assertAlmostEqual(angles['eyeLookUpLeft']['degrees'], -math.degrees(.18))
        self.assertEqual(angles['eyeLookDownRight']['axis'], 'pitch')
        for horizontal, vertical in ((.13, .37), (.63, .88), (1., .5)):
            h, v = 'eyeLookInLeft', 'eyeLookUpLeft'
            actual = basis + horizontal * (endpoints[h] - basis) + vertical * (endpoints[v] - basis)
            coefficients = gaze_weights({h: horizontal, v: vertical})
            for knot in KNOTS[:-1]:
                actual += coefficients[f'__eyeArc_{h}_{round(knot * 100):03d}'] * arcs[f'__eyeArc_{h}_{round(knot * 100):03d}']
                actual += coefficients[f'__eyeArc_{v}_{round(knot * 100):03d}'] * arcs[f'__eyeArc_{v}_{round(knot * 100):03d}']
            for kh in KNOTS:
                for kv in KNOTS:
                    name = f'__eyeCross_{h}_{v}_{round(kh * 100):03d}_{round(kv * 100):03d}'
                    actual += coefficients[name] * crosses[name]
            center = np.array([-1., 0., 0.])
            expected = ((basis[:60] - center) @ rotation('z', -.24 * horizontal).T) @ rotation('x', -.18 * vertical).T + center
            self.assertLess(np.linalg.norm(actual[:60] - expected, axis=1).max(), .0002)
            self.assertTrue(np.allclose(actual[60:], basis[60:]))


if __name__ == '__main__':
    unittest.main()
