"""The head ring's framing and matte without ComfyUI or a card: the fit of a figure's outline to a guide above the neck (scale and
shift, found again on a synthetic head whatever its shoulders do), the portrait framed onto the bust's front guide with the bust's
own render filling where the portrait runs out, the overlap and stray a head view is measured by, and the neck's row in each guide."""
import unittest

import numpy as np
from PIL import Image

import run as R

SIZE = 512


def figure(size, scale, shift, shoulders=1.0, bottom=None):
    """A head (an ellipse with a bun), a neck and shoulders on a frame `size` square, placed by `scale` and `shift` from a unit drawing."""
    rows, cols = np.mgrid[0:size, 0:size].astype(np.float32)
    x, y = (cols - shift[0]) / scale, (rows - shift[1]) / scale
    head = ((x - 256) / 90) ** 2 + ((y - 200) / 115) ** 2 <= 1
    bun = ((x - 256) / 40) ** 2 + ((y - 80) / 35) ** 2 <= 1
    ear = ((x - 160) / 18) ** 2 + ((y - 210) / 30) ** 2 <= 1
    neck = (np.abs(x - 256) <= 38) & (y >= 280) & (y <= 360)
    body = (np.abs(x - 256) <= 150 * shoulders) & (y >= 345)
    solid = head | bun | ear | neck | body
    if bottom is not None:
        solid &= y <= bottom
    return solid


class FitTest(unittest.TestCase):
    def test_the_fit_finds_scale_and_shift_by_the_head_whatever_the_shoulders_do(self):
        guide = figure(SIZE, 1.0, (0, 0), shoulders=0.8)
        neck = 330.0
        # the portrait: the same head larger and elsewhere, its shoulders wider and run out of its frame
        picture = figure(SIZE, 1.3, (-60, 40), shoulders=1.6, bottom=420)
        fit = R._fit_head(picture, guide, neck)
        self.assertAlmostEqual(fit['scale'], 1 / 1.3, delta=0.01)
        # a point of the drawing lands where the guide has it: picture = 1.3 p + (-60, 40); guide = p
        for p in ((256, 200), (256, 80)):
            q = (p[0] * 1.3 - 60, p[1] * 1.3 + 40)
            self.assertLess(abs(q[0] * fit['scale'] + fit['shift'][0] - p[0]), 2.5)
            self.assertLess(abs(q[1] * fit['scale'] + fit['shift'][1] - p[1]), 2.5)
        self.assertGreater(fit['overlap'], 0.97)
        self.assertGreater(fit['covered'], 0.97)

    def test_a_scale_range_holds_a_view_near_its_guide(self):
        guide = figure(SIZE, 1.0, (0, 0))
        fit = R._fit_head(figure(SIZE, 1.5, (-100, -50)), guide, 330.0, 0.85, 1.18)
        self.assertGreaterEqual(fit['scale'], 0.85)
        self.assertLess(fit['overlap'], 0.9)

    def test_overlap_and_stray_are_measured_above_the_neck(self):
        guide = figure(SIZE, 1.0, (0, 0))
        same = R._head_overlap(guide, guide, 330.0, 4)
        self.assertEqual((same['overlap'], same['covered'], same['stray']), (1.0, 1.0, 0.0))
        # what differs below the neck is not counted; a lock of hair beside the head is
        below = guide.copy()
        below[400:, :] = True
        self.assertEqual(R._head_overlap(below, guide, 330.0, 4)['overlap'], 1.0)
        lock = guide.copy()
        lock[150:250, 380:420] = True
        measured = R._head_overlap(lock, guide, 330.0, 4)
        self.assertLess(measured['overlap'], 1.0)
        self.assertGreater(measured['stray'], 0.05)
        self.assertLess(R._head_overlap(lock, guide, 330.0, 60)['stray'], measured['stray'], 'a wider margin lets more through')

    def test_the_framed_portrait_is_one_whole_figure(self):
        guide = figure(SIZE, 1.0, (0, 0), shoulders=0.8)
        solid = figure(SIZE, 1.3, (-60, 40), shoulders=1.6, bottom=420)
        alpha = solid.astype(np.float32)
        picture = Image.fromarray(np.where(solid[..., None], np.array([200, 60, 40], np.uint8), np.uint8(255)))
        # the bust's render: painted half as bright as the portrait is drawn, with a mark low on its chest
        colours = np.full((SIZE, SIZE, 3), (100, 30, 20), np.uint8)
        colours[490:510, 240:272] = (10, 10, 10)
        render = Image.fromarray(colours)
        canvas, matte, fit = R._frame_portrait(picture, alpha, guide, 330.0, render, margin=6, feather=8)
        pixels = np.asarray(canvas).astype(int)
        self.assertEqual(matte.shape, guide.shape)
        # above the neck the portrait's own colours; low in the bust, where the portrait ran out, the bust's render toned to the portrait
        self.assertTrue(np.allclose(pixels[200, 256], (200, 60, 40), atol=6))
        self.assertTrue(np.allclose(pixels[480, 200], (200, 60, 40), atol=8), pixels[480, 200])
        self.assertLess(pixels[500, 256].max(), 40, 'the render itself, not a flat fill')
        self.assertGreater(matte[500, 256], 0.95)
        # the portrait's wide shoulders are cut to the guide grown by the margin
        self.assertLess(matte[380, 256 + 150], 0.05)
        self.assertLess(matte[100, 20], 0.05)
        # without a render the portrait stands alone
        _, alone, _ = R._frame_portrait(picture, alpha, guide, 330.0, None, margin=6)
        self.assertLess(alone[500, 256], 0.05)

    def test_the_neck_row_is_where_the_cameras_see_the_neck(self):
        facts = {'frame': {'alignedScale': 1.1}, 'similarity': {'scale': 0.25, 'translation': [0.0, 0.35, 0.0]},
                 'measured': {'neck': {'x': 0.0, 'y': 0.35, 'z': 0.0}}}
        rows = R._neck_rows(facts, 2048, 20)
        # a neck at the middle of the bust's frame is at the middle of every camera's picture
        for label in ('front', 'back', 'left', 'frontLeftHigh'):
            self.assertAlmostEqual(rows[label], 1024.0, places=3)
        # one above it is higher in the picture; the cameras raised 20 degrees see it less high than the level ones
        up = dict(facts, measured={'neck': {'x': 0.0, 'y': 0.4, 'z': 0.0}})
        high = R._neck_rows(up, 2048, 20)
        self.assertLess(high['front'], 1024.0)
        self.assertLess(high['front'], high['left'])
        self.assertLess(high['left'], 1024.0)

if __name__ == '__main__':
    unittest.main()
