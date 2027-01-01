"""The face fit of the parametric base: the portrait registration, the bounded solve, the proportion fields, the lid geometry and the style priors (numpy only; the Blender side is face_shapes_check.py)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'base'))
import face_fit as F
import face_marks as M
import face_prior as PR
import face_shapes as SH


class RegistrationTests(unittest.TestCase):
    def test_similarity_recovers_scale_and_shift(self):
        rng = np.random.default_rng(1)
        base = rng.uniform(-0.05, 0.05, (30, 2))
        a, tx, ty = 5000.0, 1000.0, 900.0
        img = np.stack([a * base[:, 0] + tx, -a * base[:, 1] + ty], 1)
        np.testing.assert_allclose(F.similarity(base, img, np.ones(30)), (a, tx, ty), rtol=1e-9)

    def test_lid_curve_runs_medial_to_lateral(self):
        points = {i: (100.0 + 10 * k, 50.0 + (k - 2) ** 2) for k, i in enumerate([133, 173, 157, 158, 159])}
        x, y = M.lid_curve(points, [133, 173, 157, 158, 159], 0.5)
        self.assertAlmostEqual(x, 120.0)
        self.assertAlmostEqual(y, 50.0)

    def test_polyline_x_interpolates_a_jaw_line(self):
        poly = [(10.0, 0.0), (8.0, 10.0), (4.0, 20.0)]
        self.assertAlmostEqual(M.polyline_x(poly, 5.0), 9.0)
        self.assertAlmostEqual(M.polyline_x(poly, 99.0), 4.0)


class SolveTests(unittest.TestCase):
    def test_bounded_solution_stays_in_bounds_and_follows_the_data(self):
        rng = np.random.default_rng(2)
        A = rng.normal(size=(40, 6))
        truth = np.array([0.2, 0.9, 0.0, 0.5, 0.7, 0.1])
        b = A @ truth
        lo, hi = np.zeros(6), np.full(6, 1.0)
        x = F.solve_bounded(A, b, np.full(6, 1e-6), np.zeros(6), lo, hi)
        np.testing.assert_allclose(x, truth, atol=1e-3)
        # a demand past a bound is met as far as the bound goes
        b2 = A @ np.array([0.2, 0.9, 0.0, 0.5, 1.4, 0.1])
        y = F.solve_bounded(A, b2, np.full(6, 1e-6), np.zeros(6), lo, hi)
        self.assertTrue((y >= lo - 1e-9).all() and (y <= hi + 1e-9).all())
        self.assertAlmostEqual(y[4], 1.0, places=2)

    def test_a_strong_ridge_keeps_the_prior(self):
        A = np.eye(3)
        x = F.solve_bounded(A, np.array([1.0, 1.0, 1.0]), np.full(3, 1e6), np.array([0.2, 0.3, 0.4]), np.zeros(3), np.ones(3))
        np.testing.assert_allclose(x, [0.2, 0.3, 0.4], atol=1e-4)

    def test_trust_of_depth_and_volume_is_small(self):
        self.assertLess(F.trust_of('nose/nose-scale-depth-incr'), 0.2)
        self.assertLess(F.trust_of('mouth/mouth-upperlip-volume-incr'), 0.2)
        self.assertGreater(F.trust_of('eyes/eye-scale-incr'), 0.5)


class FieldTests(unittest.TestCase):
    def head(self):
        z = np.linspace(1.2, 1.8, 400)
        P = np.stack([np.sin(z * 40) * 0.05, np.zeros_like(z), z], 1)
        info = {'ez': 1.62, 'chin_z': 1.51, 'top_z': 1.72}
        return P, info

    def test_fields_vanish_in_the_neck_and_the_crown(self):
        P, info = self.head()
        d = F.fields(P, info)
        self.assertEqual(set(d), set(F.FIELDS))
        low = P[:, 2] < info['chin_z'] - 0.1
        for name in ('face_eyeline', 'face_jaw_taper', 'face_skull_up', 'face_dome'):
            self.assertEqual(float(np.abs(d[name][low]).max()), 0.0, name)
        self.assertEqual(float(np.abs(d['face_chin_up'][P[:, 2] < info['chin_z'] - 0.07]).max()), 0.0)
        above = P[:, 2] > info['top_z'] + 0.01
        self.assertEqual(float(np.abs(d['face_eyeline'][above]).max()), 0.0)

    def test_eyeline_field_is_continuous(self):
        P, info = self.head()
        step = np.abs(np.diff(F.fields(P, info)['face_eyeline'][:, 2])).max()
        self.assertLess(step, 0.0007)  # a smoothstep: no step in the displacement between neighbouring heights


class LidGeometryTests(unittest.TestCase):
    def test_spherical_round_trip_keeps_the_radius(self):
        rng = np.random.default_rng(3)
        E = np.array([0.03, -0.12, 1.6])
        P = E + rng.uniform(-0.04, 0.04, (50, 3)) * [1, -1, 1] + [0, -0.02, 0]
        r, psi, th = SH.spherical(P, E)
        np.testing.assert_allclose(SH.from_spherical(E, r, psi, th), P, atol=1e-9)
        q = SH.from_spherical(E, r, psi, th + 7.0)
        np.testing.assert_allclose(np.linalg.norm(q - E, axis=1), r, atol=1e-9)  # a lid slides over the ball: radius kept


class PriorTests(unittest.TestCase):
    def test_style_words(self):
        import face
        self.assertEqual(face.style_of({'style': 'Anime'}), 'anime')
        self.assertEqual(face.style_of({'style': 'stylised 3D'}), 'stylized')
        self.assertEqual(face.style_of({'style': 'photoreal, realistic'}), 'realistic')
        self.assertEqual(face.style_of({}), 'anime')
        self.assertEqual(face.style_of({'style': 'gritty ink drawing'}), 'stylized')

    def test_anime_prior_is_stronger_than_stylized_and_realistic_is_mild(self):
        anime, _ = PR.prior_for('anime')
        styl, _ = PR.prior_for('stylized')
        real, _ = PR.prior_for('realistic')
        key = 'eyes/{s}-eye-scale-incr'
        self.assertGreater(anime[key], styl[key])
        self.assertGreater(styl[key], real[key])

    def test_words_move_the_matching_targets(self):
        base, _ = PR.prior_for('realistic')
        eyes, _ = PR.prior_for('realistic', 'a woman with large almond-shaped eyes, a soft oval face, full lips and a sharp jaw')
        self.assertGreater(eyes['eyes/{s}-eye-scale-incr'], base.get('eyes/{s}-eye-scale-incr', 0))
        self.assertGreater(eyes['mouth/mouth-lowerlip-volume-incr'], base['mouth/mouth-lowerlip-volume-incr'])
        self.assertLess(eyes['face_jaw_taper'], base['face_jaw_taper'])
        small, _ = PR.prior_for('anime', 'small eyes')
        anime, _ = PR.prior_for('anime')
        self.assertLess(small['eyes/{s}-eye-scale-incr'], anime['eyes/{s}-eye-scale-incr'])

    def test_a_pair_is_one_signed_control(self):
        w = {'eyes/{s}-eye-scale-incr': 0.2}
        PR.signed_add(w, 'eyes/{s}-eye-scale', -0.5)
        self.assertNotIn('eyes/{s}-eye-scale-incr', w)
        self.assertAlmostEqual(w['eyes/{s}-eye-scale-decr'], 0.3)

    def test_safe_ranges_cover_the_eyes_and_the_fields(self):
        self.assertLessEqual(PR.SAFE['eyes/{s}-eye-scale-incr'], 3.0)
        self.assertIn('face_eyeline', PR.SAFE)


if __name__ == '__main__':
    unittest.main()
