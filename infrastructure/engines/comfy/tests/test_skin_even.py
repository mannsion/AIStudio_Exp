"""The skin pass: one tone, no patches or steps, the face left alone, the cloth flat with a clean edge, small features kept."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skin.even import even_skin, from_lab, to_lab

SKIN = np.array([0.93, 0.78, 0.68], dtype=np.float32)


def atlas(size=512):
    albedo = np.broadcast_to(SKIN, (size, size, 3)).copy()
    # a salmon wedge and a darker patch with a hard step, as a bake leaves where views disagree
    albedo[40:200, 40:300] = np.array([0.95, 0.68, 0.60], dtype=np.float32)
    albedo[260:420, 40:240] = SKIN * 0.9
    return albedo


class SkinEvenTests(unittest.TestCase):
    def test_round_trip_of_the_colour_space(self):
        rgb = np.random.default_rng(1).random((8, 8, 3)).astype(np.float32)
        np.testing.assert_allclose(from_lab(to_lab(rgb)), rgb, atol=2e-3)

    def test_patches_and_steps_go_and_the_face_stays(self):
        albedo = atlas()
        occupied = np.ones(albedo.shape[:2], bool)
        face = np.zeros(albedo.shape[:2], np.float32)
        face[300:480, 300:480] = 1
        albedo[330:350, 330:420] = np.array([0.45, 0.2, 0.2], dtype=np.float32)  # a lip
        out, report = even_skin(albedo, occupied, face)
        self.assertTrue(report['applied'])
        skin_lab = to_lab(out[:256, 300:])
        self.assertLess(float(skin_lab[..., 1:].std(axis=(0, 1)).max()), 1.0)
        patch, wedge = to_lab(out[260:420, 40:240]), to_lab(out[40:200, 40:300])
        reference = to_lab(SKIN)
        self.assertLess(abs(float(patch[..., 0].mean() - reference[0])), 2.5)
        self.assertLess(float(np.abs(wedge[..., 1].mean() - reference[1])), 2.0)
        np.testing.assert_allclose(out[330:350, 340:410], albedo[330:350, 340:410], atol=1e-3)

    def test_cloth_is_one_colour_with_a_smooth_edge(self):
        albedo = atlas()
        cloth = np.array([0.35, 0.33, 0.34], dtype=np.float32)
        yy, xx = np.mgrid[:512, :512]
        edge = 300 + 6 * np.sin(yy / 5.0)  # a ragged hem
        mask = (xx > edge) & (yy > 100) & (yy < 400)
        albedo[mask] = cloth
        albedo[200, 320:480] = cloth * 0.5  # a stitch
        out, _ = even_skin(albedo, np.ones((512, 512), bool))
        inside = out[150:350, 340:480]
        self.assertLess(float(to_lab(inside)[..., 0].std()), 1.0)
        hem = np.array([np.argmax(to_lab(out[row])[250:, 0] < 60) + 250 for row in range(120, 380)])
        self.assertLess(float(np.abs(np.diff(hem)).max()), 3.5)
        self.assertLess(float(hem.std()), 6.0 * 0.8)

    def test_strength_zero_keeps_more_than_one(self):
        albedo = atlas()
        occupied = np.ones(albedo.shape[:2], bool)
        flat, _ = even_skin(albedo, occupied, strength=1.0)
        kept, _ = even_skin(albedo, occupied, strength=0.2)
        self.assertLess(float(np.abs(kept - albedo).mean()), float(np.abs(flat - albedo).mean()))

    def test_a_small_feature_is_kept_at_a_restrained_strength(self):
        albedo = atlas()
        albedo[300:306, 100:106] = np.array([0.80, 0.52, 0.45], dtype=np.float32)  # a navel-sized mark
        out, _ = even_skin(albedo, np.ones((512, 512), bool))
        base = to_lab(out[290:296, 100:106])[..., 1].mean()
        mark = to_lab(out[300:306, 100:106])[..., 1].mean()
        self.assertGreater(float(mark - base), 1.0)

    def test_dark_skin_is_not_mistaken_for_cloth(self):
        dark = from_lab(np.array([[[38.0, 14.0, 22.0]]], dtype=np.float32))[0, 0]
        albedo = np.broadcast_to(dark, (512, 512, 3)).copy()
        albedo[40:200, 40:300] = from_lab(np.array([[[44.0, 17.0, 20.0]]], dtype=np.float32))[0, 0]
        face = np.zeros((512, 512), np.float32)
        face[300:480, 300:480] = 1
        cloth = from_lab(np.array([[[18.0, 2.0, 1.0]]], dtype=np.float32))[0, 0]
        albedo[100:300, 340:480] = cloth
        out, report = even_skin(albedo, np.ones((512, 512), bool), face)
        self.assertLess(report['clothShare'], 0.2)
        self.assertGreater(float(to_lab(out[150:250, 400:440])[..., 0].mean()), 0)
        self.assertLess(float(to_lab(out[150:250, 400:440])[..., 0].mean()), 25)
        self.assertGreater(float(to_lab(out[60:180, 60:280])[..., 0].mean()), 34)


if __name__ == '__main__':
    unittest.main()
