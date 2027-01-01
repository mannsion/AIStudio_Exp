"""Camera-space conversion and encoding on synthetic normals, and the body-part gray table."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sapiens2_helpers import load  # noqa: E402

normals = load("normals")
parts = load("parts")


def sphere(size=65):
    """Normals of a sphere seen head-on in the OpenGL camera frame: +x image right, +y image up, +z toward the camera."""
    coordinates = (torch.arange(size, dtype=torch.float32) - (size - 1) / 2) / ((size - 1) / 2)
    y, x = torch.meshgrid(-coordinates, coordinates, indexing="ij")  # row 0 is the top of the picture
    inside = x * x + y * y < 1
    z = torch.sqrt((1 - x * x - y * y).clamp(min=0))
    field = torch.stack([x, y, z])
    return torch.where(inside[None], field, torch.zeros_like(field)), inside


class ConversionTests(unittest.TestCase):
    def test_sphere_reads_right_up_and_toward_the_camera(self):
        field, inside = sphere()
        camera = normals.to_opengl(field * 3.0)  # unnormalised, as Sapiens2 predicts
        picture = normals.encode(camera, inside)
        middle = 32
        torch.testing.assert_close(picture[middle, middle], torch.tensor([0.5, 0.5, 1.0]))
        self.assertGreater(float(picture[middle, 63, 0]), 0.95)  # image right faces +x: red high
        self.assertLess(float(picture[middle, 1, 0]), 0.05)  # image left: red low
        self.assertGreater(float(picture[1, middle, 1]), 0.95)  # top of the picture faces +y: green high
        self.assertLess(float(picture[63, middle, 1]), 0.05)  # bottom: green low
        visible = picture[inside]
        self.assertTrue(bool((visible[:, 2] >= 0.5 - 1e-6).all()))  # every visible surface faces the camera
        torch.testing.assert_close(picture[0, 0], torch.tensor([0.5, 0.5, 1.0]))  # outside: background
        lengths = (picture[inside] * 2 - 1).norm(dim=-1)
        torch.testing.assert_close(lengths, torch.ones_like(lengths), atol=1e-5, rtol=0)

    def test_axis_signs_are_applied_per_axis(self):
        field, _ = sphere(9)
        with patch.object(normals, "SAPIENS_TO_OPENGL", (1.0, -1.0, -1.0)):
            flipped = normals.to_opengl(field)
        expected = normals.unit(field * torch.tensor([1.0, -1.0, -1.0])[:, None, None])
        torch.testing.assert_close(flipped, expected)

    def test_blend_is_the_weighted_mean_as_unit_vectors(self):
        total = torch.tensor([[[2.0]], [[0.0]], [[2.0]]])
        weight = torch.tensor([[[2.0]]])
        torch.testing.assert_close(normals.blend(total, weight)[:, 0, 0], torch.tensor([1.0, 0.0, 1.0]) / 2 ** 0.5)
        with self.assertRaises(ValueError):
            normals.blend(total, torch.zeros_like(weight))

    def test_resize_keeps_unit_length(self):
        field, _ = sphere(17)
        field = normals.unit(field + torch.tensor([0.0, 0.0, 0.5])[:, None, None])
        resized = normals.resize_normals(field, 40, 30)
        self.assertEqual(tuple(resized.shape), (3, 40, 30))
        torch.testing.assert_close(resized.norm(dim=0), torch.ones(40, 30), atol=1e-5, rtol=0)
        self.assertIs(normals.resize_normals(field, 17, 17), field)

    def test_mask_is_resized_to_the_picture(self):
        mask = torch.zeros(1, 4, 4)
        mask[0, :, 2:] = 1
        keep = normals.person_mask(mask, 8, 8)
        self.assertEqual(keep.dtype, torch.bool)
        self.assertFalse(bool(keep[:, :3].any()))
        self.assertTrue(bool(keep[:, 5:].all()))

    def test_pixels_use_imagenet_mean_and_std(self):
        picture = torch.tensor([0.485, 0.456, 0.406])[:, None, None].expand(3, 2, 2)
        torch.testing.assert_close(normals.normalise_pixels(picture), torch.zeros(3, 2, 2))
        black = normals.normalise_pixels(torch.zeros(3, 1, 1))[:, 0, 0]
        torch.testing.assert_close(black, -torch.tensor([0.485 / 0.229, 0.456 / 0.224, 0.406 / 0.225]))


class PartsTests(unittest.TestCase):
    def test_class_table_matches_sapiens2(self):
        self.assertEqual(len(parts.CLASSES), 29)
        self.assertEqual(parts.CLASSES[0], "Background")
        self.assertEqual(parts.CLASSES[3], "Face_Neck")
        self.assertEqual(parts.CLASSES[22], "Torso")
        self.assertEqual(parts.CLASSES[28], "Tongue")
        lines = parts.class_table().splitlines()
        self.assertEqual(len(lines), 29)
        self.assertEqual(lines[22], "22 Torso: gray 198")

    def test_labels_round_trip_through_gray(self):
        labels = torch.arange(29).reshape(1, 29).repeat(3, 1)
        picture = parts.encode_labels(labels)
        self.assertEqual(tuple(picture.shape), (3, 29, 3))
        self.assertLessEqual(float(picture.max()), 1.0)
        self.assertTrue(torch.equal(picture[..., 0], picture[..., 2]))
        quantised = torch.round(picture * 255) / 255  # as saved to an 8-bit PNG
        self.assertTrue(torch.equal(parts.decode_labels(quantised), labels))
        self.assertEqual(parts.person(labels)[0].tolist(), [0.0] + [1.0] * 28)

    def test_bad_labels_are_refused(self):
        for labels in (torch.tensor([[29]]), torch.tensor([[-1]]), torch.tensor([[1.0]])):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                parts.encode_labels(labels)


if __name__ == "__main__":
    unittest.main()
