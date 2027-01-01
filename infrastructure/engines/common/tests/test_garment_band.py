import unittest
import numpy as np
from garment_band import bandeau_labels, clip_to_native_roi


class GarmentBandTest(unittest.TestCase):
    def test_native_clip_excludes_neighbor_and_overlap(self):
        triangles = np.array([[[.1, .1], [.8, .1], [.1, .8]], [[.45, .1], [.9, .1], [.45, .6]]])
        result = clip_to_native_roi(np.ones((100, 100), dtype=bool), triangles, [True, False])
        self.assertTrue(result[20, 20])
        self.assertFalse(result[20, 50])
        self.assertFalse(result[80, 80])

    def test_periodic_band_and_ambiguous_pixels(self):
        angle, y = np.meshgrid(np.linspace(0, 2 * np.pi, 360, endpoint=False), np.linspace(0, 1, 100))
        points = np.stack([.1 * np.cos(angle), y, .1 * np.sin(angle)], axis=-1)
        color = np.broadcast_to(np.array([.72, .56, .45]), points.shape).copy()
        band = (y > .60) & (y < .72)
        color[band] = .1
        color[(y > .54) & (y < .57)] = .1
        color[65, 1] = [.72, .56, .45]
        color[66, 2] = [.72, .56, .45]
        ambiguous = np.zeros(y.shape, dtype=bool)
        ambiguous[66, 2] = True
        out = bandeau_labels(points, color, np.ones(y.shape, dtype=bool), ambiguous, bins=90)
        self.assertTrue(out['toCloth'][65, 1])
        self.assertFalse(out['toCloth'][66, 2])
        self.assertFalse(out['toCloth'][20, 1])
        self.assertGreater(out['low'].min(), .59)
        self.assertFalse(out['toSkin'].any())


if __name__ == '__main__':
    unittest.main()
