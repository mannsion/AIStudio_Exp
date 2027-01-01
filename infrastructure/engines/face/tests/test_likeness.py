"""The portrait leads: its fit to the head, the drawn eye as read, shelves evened, an eye as round as its lids."""
import unittest

import numpy as np

from appearance import likeness


def drawn_eye_picture(size=400):
    """A drawn eye on skin: a white almond, a dark iris, a thick lash line over it."""
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    picture = np.empty((size, size, 3), np.uint8)
    picture[:] = (236, 200, 180)
    almond = ((xx - 200) / 90) ** 2 + ((yy - 200) / 38) ** 2 < 1
    picture[almond] = (232, 226, 224)
    picture[almond & ((xx - 200) ** 2 + (yy - 196) ** 2 < 34 ** 2)] = (70, 45, 30)
    lash = (((xx - 200) / 96) ** 2 + ((yy - 200) / 46) ** 2 < 1) & ~almond & (yy < 200)
    picture[lash] = (25, 20, 18)
    return picture


class LikenessTests(unittest.TestCase):
    def test_similarity_recovers_turn_scale_and_shift(self):
        rng = np.random.default_rng(1)
        points = rng.normal(size=(40, 2))
        angle = 0.3
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        target = 2.5 * points @ turn.T + [3.0, -1.0]
        np.testing.assert_allclose(likeness.moved(likeness.similarity(points, target), points), target, atol=1e-9)

    def test_drawn_eye_finds_the_drawn_iris_and_goes_out_to_the_drawn_corners(self):
        picture = drawn_eye_picture()
        # MediaPipe reads a drawn eye smaller than it is drawn: the same almond, four fifths its size, a smaller iris a little off
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        lid = np.c_[200 + 72 * np.cos(angles), 200 + 30 * np.sin(angles)]
        iris = np.array([[205, 199], [205 + 26, 199], [205, 199 - 26], [205 - 26, 199], [205, 199 + 26]], float)
        eye = likeness.drawn_eye(picture, lid, iris)
        self.assertTrue(eye['read'])
        self.assertAlmostEqual(eye['radius'], 34, delta=2.5)
        np.testing.assert_allclose(eye['centre'], [200, 196], atol=3)
        # the white runs on past MediaPipe's corners on both sides: the lids' corners go out to its tips, or the white between would be painted on the lids
        self.assertAlmostEqual(float(eye['rim'][:, 0].min()), 110, delta=1.5)
        self.assertAlmostEqual(float(eye['rim'][:, 0].max()), 290, delta=1.5)
        self.assertGreater(eye['lash'], 3)
        # the lids' arcs came out to the drawn ones, and stay inside the lash line
        self.assertGreater(float(np.ptp(eye['rim'][:, 1])), float(np.ptp(lid[:, 1])))
        self.assertGreaterEqual(float(eye['rim'][:, 1].min()), 200 - 40)

    def test_a_white_drawn_warm_on_one_side_keeps_the_iris_its_size_and_the_lid_whole(self):
        picture = drawn_eye_picture()
        yy, xx = np.mgrid[0:400, 0:400].astype(float)
        almond = ((xx - 200) / 90) ** 2 + ((yy - 200) / 38) ** 2 < 1
        iris_disc = (xx - 200) ** 2 + (yy - 196) ** 2 < 34 ** 2
        # the white on the picture's left is in the nose's shade: as warm as the skin, a little darker
        picture[almond & ~iris_disc & (xx < 200)] = (226, 194, 176)
        # and on the right the lid's shadow lies on the white beside the iris, as dark as the iris's own rim
        picture[almond & ~iris_disc & (xx > 200) & (yy < 188) & ((xx - 200) ** 2 + (yy - 196) ** 2 < 50 ** 2)] = (112, 104, 102)
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        lid = np.c_[200 + 72 * np.cos(angles), 200 + 30 * np.sin(angles)]
        iris = np.array([[203, 198], [203 + 28, 198], [203, 198 - 28], [203 - 28, 198], [203, 198 + 28]], float)
        eye = likeness.drawn_eye(picture, lid, iris)
        self.assertTrue(eye['read'])
        self.assertAlmostEqual(eye['radius'], 34, delta=3.0)
        np.testing.assert_allclose(eye['centre'], [200, 196], atol=4.0)
        # the lower lid is drawn wider than MediaPipe read it, all the way along: no point of it climbs the iris's own side
        under = np.sin(angles) > 0.3
        self.assertTrue((eye['rim'][under, 1] >= lid[under, 1] - 1.0).all(), eye['rim'][under, 1] - lid[under, 1])
        # and the upper lid stays over the iris's middle, under the lash line
        over = np.sin(angles) < -0.3
        self.assertLess(float(eye['rim'][over, 1].max()), 200 - 8)
        self.assertGreaterEqual(float(eye['rim'][:, 1].min()), 200 - 40)

    def test_what_is_drawn_over_a_lid_is_measured_up_to_its_brow(self):
        picture = drawn_eye_picture()
        yy, xx = np.mgrid[0:400, 0:400].astype(float)
        # a crease drawn 22 over the lash line's top, and a brow well above it
        lid_top = 200 - 46 * np.sqrt(np.clip(1 - ((xx - 200) / 96) ** 2, 0, 1))
        picture[(np.abs(yy - (lid_top - 22)) < 1.5) & (np.abs(xx - 200) < 80)] = (190, 140, 120)
        picture[(np.abs(yy - 95) < 7) & (np.abs(xx - 200) < 100)] = (90, 70, 60)
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        rim = np.c_[200 + 90 * np.cos(angles), 200 + 38 * np.sin(angles)]
        brow = np.c_[np.linspace(110, 290, 5), np.full(5, 104.0)]
        over = likeness.drawn_over(picture, rim, brow)
        # the brow's lower edge stands 58 over the lid's edge at the middle; the crease's top, 31: the lash line's 8 and the 22 over it and its own width
        self.assertAlmostEqual(over['brow'], 58, delta=3)
        self.assertAlmostEqual(over['over'], 31, delta=4)
        # with nothing drawn but the lash line, that is all that rides
        plain = likeness.drawn_over(drawn_eye_picture(), rim, brow)
        self.assertLess(plain['over'], 12)

    def test_skin_without_an_eye_falls_back_to_the_given_rim(self):
        picture = np.full((200, 200, 3), (236, 200, 180), np.uint8)
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        lid = np.c_[100 + 40 * np.cos(angles), 100 + 16 * np.sin(angles)]
        iris = np.array([[100, 100], [114, 100], [100, 86], [86, 100], [100, 114]], float)
        eye = likeness.drawn_eye(picture, lid, iris)
        self.assertFalse(eye['read'])
        np.testing.assert_allclose(eye['rim'], lid)

    def test_melt_evens_a_shelf_and_leaves_a_smooth_face(self):
        side = 41
        xs, ys = np.meshgrid(np.linspace(-1, 1, side), np.linspace(-1, 1, side))
        flat = np.c_[xs.ravel(), ys.ravel(), np.zeros(side * side)]
        index = np.arange(side * side).reshape(side, side)
        faces = np.vstack([np.c_[index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel()],
                           np.c_[index[:-1, :-1].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()]])
        eyes = [(np.array([0.0, -0.2, 0.0]), 0.6)]
        same, moved = likeness.melt(flat, faces, eyes, 2.0, 1e-7)
        self.assertEqual(moved, 0.0)
        np.testing.assert_array_equal(same, flat)
        shelf = flat.copy()
        shelf[(np.abs(shelf[:, 1] - 0.1) < 0.06) & (np.abs(shelf[:, 0]) < 0.4), 2] = 0.2
        evened, moved = likeness.melt(shelf, faces, eyes, 2.0, 1e-7)
        self.assertGreater(moved, 0.1)
        self.assertLess(float(evened[:, 2].max()), 0.08)
        # outside the eye's region nothing moves
        far = np.linalg.norm(flat[:, :2] - [0.0, 0.05], axis=1) > 0.9
        np.testing.assert_array_equal(evened[far], shelf[far])

    def test_around_eyes_reaches_wider_when_asked(self):
        eyes = [(np.array([0.0, 0.0]), 1.0)]
        point = np.array([[1.3, 0.42]])
        self.assertEqual(float(likeness.around_eyes(point, eyes)[0]), 0.0)
        self.assertGreater(float(likeness.around_eyes(point, eyes, wide=1.5)[0]), 0.5)

    def test_own_chart_keeps_the_face_inside_its_map_with_room_for_the_stitch(self):
        rng = np.random.default_rng(3)
        angles, heights = rng.uniform(-1.1, 1.1, 400), rng.uniform(-9, 9, 400)
        face = np.c_[8 * np.sin(angles), heights, 8 * np.cos(angles)]
        used = np.arange(400)
        chart = likeness.own_chart(face, used)
        self.assertGreater(float(chart.min()), 0.05)
        self.assertLess(float(chart.max()), 0.95)
        # right of the face is right on the map, up is up (the map's rows run down)
        self.assertGreater(np.corrcoef(face[:, 0], chart[:, 0])[0, 1], 0.99)
        self.assertLess(np.corrcoef(face[:, 1], chart[:, 1])[0, 1], -0.99)

    def test_chart_beyond_carries_the_map_on_past_its_edge(self):
        xs, ys = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12))
        known = np.c_[xs.ravel(), ys.ravel(), 0.1 * xs.ravel()]
        places = np.c_[0.2 + 0.5 * xs.ravel(), 0.8 - 0.5 * ys.ravel()]
        past = np.array([[1.05, 0.5, 0.105], [0.5, -0.04, 0.05]])
        got = likeness.chart_beyond(past, known, places)
        np.testing.assert_allclose(got, [[0.2 + 0.5 * 1.05, 0.8 - 0.25], [0.45, 0.8 + 0.02]], atol=0.01)

    def test_spread_fills_what_a_chart_does_not_own(self):
        picture = np.zeros((6, 6, 3), np.uint8)
        owned = np.zeros((6, 6), bool)
        owned[2:4, 2:4] = True
        picture[owned] = (200, 100, 50)
        filled = likeness.spread(picture, owned)
        self.assertTrue((filled == (200, 100, 50)).all())


if __name__ == '__main__':
    unittest.main()
