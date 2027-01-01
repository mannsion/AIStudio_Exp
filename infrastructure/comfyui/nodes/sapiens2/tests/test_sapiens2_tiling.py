"""Resize and window arithmetic on real tensors."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapiens2_helpers import load  # noqa: E402

tiling = load("tiling")


class WorkingSizeTests(unittest.TestCase):
    def test_long_edge_is_size_and_aspect_kept(self):
        self.assertEqual(tiling.working_size(1536, 1024, 2048), (2048, 1365))
        self.assertEqual(tiling.working_size(1024, 1536, 2048), (1365, 2048))
        self.assertEqual(tiling.working_size(512, 512, 1024), (1024, 1024))
        self.assertEqual(tiling.working_size(1024, 768, 1024), (1024, 768))

    def test_size_outside_range_is_refused(self):
        for size in (1023, 8193, 2048.0, True, "2048"):
            with self.subTest(size=size), self.assertRaises(ValueError):
                tiling.working_size(100, 100, size)
        with self.assertRaises(ValueError):
            tiling.working_size(0, 10, 2048)


class AxisTests(unittest.TestCase):
    def test_short_axis_is_one_centred_window(self):
        self.assertEqual(tiling.axis_starts(768, 768, 192), (0,))
        self.assertEqual(tiling.axis_starts(700, 768, 192), (-34,))
        self.assertEqual(tiling.axis_starts(767, 768, 192), (0,))
        self.assertEqual(tiling.axis_starts(1, 1024, 256), (-511,))

    def test_long_axis_windows_span_edge_to_edge_with_overlap(self):
        for length in (769, 1000, 1365, 1536, 2048, 4096, 8192):
            for window, overlap in ((1024, 256), (768, 192)):
                if length <= window:
                    continue
                starts = tiling.axis_starts(length, window, overlap)
                with self.subTest(length=length, window=window):
                    self.assertEqual(starts[0], 0)
                    self.assertEqual(starts[-1] + window, length)
                    self.assertEqual(list(starts), sorted(set(starts)))
                    for first, second in zip(starts, starts[1:]):
                        self.assertGreaterEqual(first + window - second, overlap)
                    fewer = len(starts) - 1
                    if fewer >= 2:
                        # one window less could not keep the overlap
                        self.assertGreater((length - window) / (fewer - 1), window - overlap)

    def test_default_portrait_plan(self):
        plan = tiling.plan_tiles(1536, 1024, 2048)
        self.assertEqual((plan.height, plan.width), (2048, 1365))
        self.assertEqual(plan.overlap, (256, 192))
        self.assertEqual(sorted({window.top for window in plan.windows}), [0, 512, 1024])
        self.assertEqual(sorted({window.left for window in plan.windows}), [0, 298, 597])
        self.assertEqual(len(plan.windows), 9)

    def test_native_portrait_is_one_window(self):
        plan = tiling.plan_tiles(1024, 768, 1024)
        self.assertEqual(plan.windows, (tiling.Window(0, 0),))
        self.assertTrue(torch.equal(tiling.window_weights(plan), torch.ones(tiling.WINDOW)))


class BlendTests(unittest.TestCase):
    def reconstruct(self, height, width, size):
        plan = tiling.plan_tiles(height, width, size)
        picture = torch.rand(3, plan.height, plan.width)
        weights = tiling.window_weights(plan)
        total = torch.zeros_like(picture)
        weight_total = torch.zeros(1, plan.height, plan.width)
        for window in plan.windows:
            tile = tiling.cut_window(picture, window)
            self.assertEqual(tuple(tile.shape), (3, *tiling.WINDOW))
            tiling.add_window(total, weight_total, tile, weights, window)
        self.assertTrue(bool((weight_total > 0).all()))
        return picture, total / weight_total

    def test_identity_windows_reconstruct_the_picture(self):
        for height, width, size in ((1536, 1024, 2048), (1024, 1536, 2048), (600, 2000, 1024), (1000, 1000, 4096)):
            with self.subTest(height=height, width=width, size=size):
                picture, result = self.reconstruct(height, width, size)
                torch.testing.assert_close(result, picture)

    def test_padding_is_black_and_dropped(self):
        plan = tiling.plan_tiles(1024, 512, 1024)
        self.assertEqual(plan.windows, (tiling.Window(0, -128),))
        picture = torch.ones(3, plan.height, plan.width)
        tile = tiling.cut_window(picture, plan.windows[0])
        self.assertEqual(float(tile[:, :, :128].abs().sum()), 0.0)
        self.assertEqual(float(tile[:, :, 640:].abs().sum()), 0.0)
        self.assertTrue(bool((tile[:, :, 128:640] == 1).all()))

    def test_ramp_is_positive_and_flat_inside(self):
        ramp = tiling.axis_ramp(1024, 256, False)
        self.assertTrue(bool((ramp > 0).all()))
        self.assertEqual(float(ramp[256:768].min()), 1.0)
        self.assertLess(float(ramp[0]), 0.01)
        torch.testing.assert_close(ramp, ramp.flip(0))


if __name__ == "__main__":
    unittest.main()
