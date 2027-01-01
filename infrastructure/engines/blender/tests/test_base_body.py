"""Measuring a body and reading a design's words, without Blender: sections, outlines, landmarks, the heel lift, the bounded solve."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from base import measure as M
from base import body as B


def tube(radius_x, radius_y, z0, z1, cx=0.0, rings=24, sides=48):
    """A closed tube whose elliptical radii follow functions of height: (vertices, triangles)."""
    zs = np.linspace(z0, z1, rings)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    v = np.array([[cx + radius_x(z) * np.cos(t), radius_y(z) * np.sin(t), z] for z in zs for t in a])
    tri = []
    for r in range(rings - 1):
        for s in range(sides):
            p, q = r * sides + s, r * sides + (s + 1) % sides
            tri += [(p, q, q + sides), (p, q + sides, p + sides)]
    return v, np.array(tri)


def merge(parts):
    v, t, off = [], [], 0
    for pv, pt in parts:
        v.append(pv)
        t.append(pt + off)
        off += len(pv)
    return np.vstack(v), np.vstack(t)


def figure():
    """Two legs and a trunk with a waist and a head, 1.0 tall, standing at z=0."""
    leg = lambda s: tube(lambda z: 0.035 + 0.02 * z, lambda z: 0.04, 0.0, 0.5, cx=s * 0.06)
    trunk = tube(lambda z: 0.10 - 0.04 * np.exp(-((z - 0.66) / 0.05) ** 2), lambda z: 0.07 + 0.04 * np.exp(-((z - 0.75) / 0.03) ** 2), 0.5, 0.82)
    neck = tube(lambda z: 0.025, lambda z: 0.025, 0.82, 0.88)
    head = tube(lambda z: 0.045, lambda z: 0.05, 0.88, 1.0)
    return merge([leg(-1), leg(1), trunk, neck, head])


class SectionTests(unittest.TestCase):
    def test_cut_outline_of_an_ellipse(self):
        v, t = tube(lambda z: 0.10, lambda z: 0.05, 0.0, 1.0)
        seg = M.Sections(v, t).cut(0.5)
        girth = M.perimeter(seg[:, :, :2].reshape(-1, 2))
        a, b = 0.10, 0.05
        ramanujan = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
        self.assertAlmostEqual(girth / ramanujan, 1.0, delta=0.02)

    def test_outline_ignores_a_second_wall_inside(self):
        v1, t1 = tube(lambda z: 0.10, lambda z: 0.10, 0.0, 1.0)
        v2, t2 = tube(lambda z: 0.09, lambda z: 0.09, 0.0, 1.0)
        v, t = merge([(v1, t1), (v2, t2)])
        seg = M.Sections(v, t).cut(0.5)
        self.assertAlmostEqual(M.perimeter(seg[:, :, :2].reshape(-1, 2)), 2 * np.pi * 0.10, delta=0.01)

    def test_legs_are_separate_pieces_and_the_trunk_one(self):
        v, t = figure()
        sec = M.Sections(v, t)
        self.assertEqual(len(M.pieces_of(sec.cut(0.2), 0.004)), 2)
        self.assertEqual(len(M.pieces_of(sec.cut(0.7), 0.004)), 1)


class LandmarkTests(unittest.TestCase):
    def test_waist_crotch_and_neck_of_a_synthetic_figure(self):
        v, t = figure()
        prof = M.Profile.of_mesh(M.Sections(v, t), 0.0, 1.0, 1.0)
        m = M.analyze(prof, has_depth=True)
        self.assertAlmostEqual(m['crotch_z'], 0.5, delta=0.02)
        self.assertAlmostEqual(m['waist_z'], 0.66, delta=0.02)
        self.assertAlmostEqual(m['neck_z'], 0.85, delta=0.03)
        self.assertAlmostEqual(m['waist_w'], 0.12, delta=0.01)
        self.assertGreater(m['hip_w'], m['waist_w'])

    def test_silhouette_gives_the_same_widths_as_the_mesh(self):
        v, t = figure()
        sec = M.Sections(v, t)
        mask = np.zeros((1000, 600), bool)
        for r in range(1000):
            z = 1 - (r + 0.5) / 1000
            for p in M.pieces_of(sec.cut(z), 0.001):
                mask[r, int(300 + p[0] * 1000):int(300 + p[1] * 1000) + 1] = True
        pic = M.Profile.of_mask(mask)
        mp = M.analyze(pic, has_depth=False)
        self.assertAlmostEqual(mp['waist_w'], 0.12, delta=0.01)
        self.assertAlmostEqual(mp['crotch_z'], 0.5, delta=0.02)

    def test_heel_lift_is_taken_off_only_when_ankles_are_high(self):
        self.assertEqual(M.heel_lift({'ankle_z': 0.058}, 1.0), 0.0)
        self.assertEqual(M.heel_lift({}, 1.0), 0.0)
        self.assertAlmostEqual(M.heel_lift({'ankle_z': 0.11}, 1.0), 0.05 / 0.94, places=4)
        self.assertLessEqual(M.heel_lift({'ankle_z': 0.30}, 1.0), 0.07)

    def test_picture_mask_takes_skin_and_dark_cloth_but_not_the_ground(self):
        px = np.ones((8, 8, 3), np.float32) * 0.985
        px[2, 2] = (0.93, 0.78, 0.70)
        px[3, 3] = (0.30, 0.30, 0.32)
        px[4, 4] = (0.97, 0.97, 0.99)
        mask = M.picture_mask(px)
        self.assertFalse(mask[4, 4])
        self.assertFalse(mask[0, 0])


class WordsTests(unittest.TestCase):
    def test_full_busted_slim_woman(self):
        w = B.read_words({'body': 'A beautiful hourglass figure on a slender frame, like a swimsuit model: large, full, heavy, round breasts (a big E cup) that fill the top, '
                                  'a narrow waist, long slim straight legs. Tall and long-legged: her legs are half of her height.'}, {})
        self.assertEqual(w['gender'], 0.0)
        self.assertGreater(w['prior']['cupsize'], 0.75)
        self.assertLess(w['prior']['weight'], 0.40)          # "heavy breasts" must not make her heavy
        self.assertGreater(w['stature'], 1.72)

    def test_man_petite_and_muscular(self):
        man = B.read_words({'body': 'A healthy, lightly athletic man: broad shoulders, a solid chest, a lean waist. Tall and long-legged: his legs are half of his height.'}, {})
        self.assertEqual(man['gender'], 1.0)
        self.assertEqual(man['bounds']['cupsize'], [0.5, 0.5])
        petite = B.read_words({'body': 'petite, a small bust, slim and light'}, {})
        self.assertLess(petite['stature'], 1.62)
        self.assertLess(petite['prior']['cupsize'], 0.3)
        strong = B.read_words({'body': 'muscular, athletic, strong broad shoulders and thick toned thighs. With a full, round bust.'}, {})
        self.assertGreater(strong['prior']['muscle'], 0.55)

    def test_default_woman_is_full_busted_never_flat_and_adult_tall_text_is_ignored(self):
        w = B.read_words({'body': 'An adult, at least 25 years old, about seven heads tall, long adult limbs.'}, {})
        self.assertGreaterEqual(w['bounds']['cupsize'][0], 0.45)
        self.assertAlmostEqual(w['stature'], 1.70, places=2)
        self.assertEqual(B.read_words(None, {})['gender'], 0.0)

    def test_args_override(self):
        w = B.read_words({'body': 'slim'}, {'heightMeters': 1.83})
        self.assertAlmostEqual(w['stature'], 1.83)


class SolverTests(unittest.TestCase):
    def test_bounded_least_squares_stays_inside_the_box_and_reduces_the_residual(self):
        rng = np.random.default_rng(1)
        J = rng.normal(size=(12, 4))
        x_true = np.array([0.9, -0.2, 0.5, 0.1])
        r = J @ (np.zeros(4) - x_true)
        lo, hi = np.full(4, -0.5), np.full(4, 0.5)
        dx = B.solve_bounded(J, r, lo, hi, np.zeros(4), 1e-3, np.ones(4))
        self.assertTrue(np.all(dx <= 0.5 + 1e-9) and np.all(dx >= -0.5 - 1e-9))
        self.assertLess(np.linalg.norm(r + J @ dx), np.linalg.norm(r))

    def test_detail_weights_use_decr_for_negative_and_both_sides_for_paired(self):
        w = B.detail_weights({'waist-circ': -0.4, 'thigh-circ': 0.3, 'lowerarm-fat': 0.2})
        self.assertEqual(w[('torso', 'measure-waist-circ-decr')], 0.4)
        self.assertEqual(w[('legs', 'measure-thigh-circ-incr')], 0.3)
        self.assertEqual(w[('arms', 'l-lowerarm-fat-incr')], 0.2)
        self.assertEqual(w[('arms', 'r-lowerarm-fat-incr')], 0.2)
        self.assertEqual(w[('breast', 'breast-point-decr')], 1.0)    # the doll's flat nipples are always on

    def test_every_control_range_is_inside_one(self):
        for name, spec in B.DETAILS.items():
            lo, hi = spec[2]
            self.assertTrue(-1.0 <= lo <= hi <= 1.0, name)


if __name__ == '__main__':
    unittest.main()
