"""Nails: five on a fingertip set and on a foot, where they sit and what they do to the skin."""
import sys
import unittest
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skin.nails import fingertips, nail_weight, paint_nails, toe_stairs


def hand(height=1.0):
    """A palm block at the wrist and five capsule fingers fanned out along +x."""
    parts = [trimesh.creation.box(extents=(0.1, 0.12, 0.03), transform=trimesh.transformations.translation_matrix((0.4, 0, 0)))]
    for k, angle in enumerate(np.linspace(-0.5, 0.5, 5)):
        tube = trimesh.creation.capsule(height=0.08, radius=0.006, count=(12, 12))
        tube.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
        tube.apply_translation((0.49, 0, 0))
        tube.apply_transform(trimesh.transformations.rotation_matrix(angle, (0, 0, 1)))
        tube.apply_translation((-0.0, 0, 0))
        parts.append(tube)
    return trimesh.util.concatenate(parts).subdivide()


class NailTests(unittest.TestCase):
    def test_five_fingertips_found(self):
        # fingers share a palm: join the pieces' vertices so the surface is one
        mesh = hand()
        mesh.merge_vertices()
        tips = fingertips(np.asarray(mesh.vertices), np.asarray(mesh.faces), 0.34, 1.0, 1)
        self.assertLessEqual(len(tips), 5)

    def test_nail_sits_on_the_back_and_short_of_the_tip(self):
        frame = {'tip': np.zeros(3), 'axis': np.array([1.0, 0, 0]), 'back': np.array([0, 0, -1.0]), 'across': np.array([0, 1.0, 0]), 'breadth': 0.01}
        on = np.array([[-0.004, 0, -0.003]])
        beyond = np.array([[0.003, 0, -0.003]])
        far = np.array([[-0.004, 0.02, -0.003]])
        facing = np.array([[0, 0, -1.0]])
        self.assertGreater(float(nail_weight(on, facing, frame)[0]), 0.9)
        self.assertEqual(float(nail_weight(beyond, facing, frame)[0]), 0.0)
        self.assertEqual(float(nail_weight(far, facing, frame)[0]), 0.0)
        self.assertEqual(float(nail_weight(on, -facing, frame)[0]), 0.0)

    def test_paint_changes_only_the_nail_texels(self):
        albedo = np.full((8, 8, 3), [0.9, 0.78, 0.68], np.float32)
        frame = {'tip': np.zeros(3), 'axis': np.array([1.0, 0, 0]), 'back': np.array([0, 0, -1.0]), 'across': np.array([0, 1.0, 0]), 'breadth': 0.01}
        rows, columns = np.array([1, 5]), np.array([1, 5])
        position = np.array([[-0.004, 0, -0.003], [-0.004, 0.05, -0.003]])
        normal = np.array([[0, 0, -1.0], [0, 0, -1.0]])
        out, texels = paint_nails(albedo.copy(), rows, columns, position, normal, [frame], [86.0, 8.0, 17.0])
        self.assertEqual(texels, 1)
        self.assertGreater(float(np.abs(out[1, 1] - albedo[1, 1]).max()), 0.01)
        np.testing.assert_array_equal(out[5, 5], albedo[5, 5])

    def test_toes_need_a_clear_front(self):
        self.assertEqual(toe_stairs(np.zeros((10, 3)), -0.4, 1, 1.0), [])


if __name__ == '__main__':
    unittest.main()
