"""The relief on a body's skin goes and its forms stay; runs in the engine's Python (numpy, scipy), without Blender."""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
sys.path.insert(0, '/engine/tools')
import relief

HEIGHT = 1.0
MARKS = {'height': HEIGHT, 'chin': 0.68, 'center_x': 0.0, 'wrist_reach': 10.0, 'ankle': 0.32}
SPACING, RADIUS = 0.0008, 0.03
HEIGHTS = np.arange(0.3, 0.7, SPACING)
RINGS, AROUND = len(HEIGHTS), int(round(2 * np.pi * RADIUS / SPACING))


def limb(radius):
    """An upright tube, a limb's width and as finely and evenly meshed as a sculpt is (a third of a cell from point to point): `radius` gives its radius at each height.
    It stands between the ankle and the chin, with a little of it past each."""
    angles = np.linspace(0.0, 2 * np.pi, AROUND, endpoint=False)
    reach = radius(HEIGHTS)[:, None] * np.ones(AROUND)[None, :]
    points = np.stack([reach * np.cos(angles)[None, :], reach * np.sin(angles)[None, :], HEIGHTS[:, None] * np.ones(AROUND)[None, :]], axis=2).reshape(-1, 3)
    ring, turn = np.meshgrid(np.arange(RINGS - 1), np.arange(AROUND), indexing='ij')
    here, beside = ring * AROUND + turn, ring * AROUND + (turn + 1) % AROUND
    above, across = here + AROUND, beside + AROUND
    triangles = np.concatenate([np.stack([here, beside, across], axis=2).reshape(-1, 3), np.stack([here, across, above], axis=2).reshape(-1, 3)])
    return points, triangles


def radii(points):
    return np.linalg.norm(points[:, :2], axis=1).reshape(RINGS, AROUND).mean(axis=1)


MIDDLE = (HEIGHTS > 0.36) & (HEIGHTS < 0.64)


class Relief(unittest.TestCase):
    def test_short_waves_go_and_a_long_form_stays(self):
        form = lambda z: RADIUS + 0.004 * np.sin(2 * np.pi * (z - 0.3) / 0.4)
        points, triangles = limb(lambda z: form(z) + 0.001 * np.sin(2 * np.pi * z / 0.02))
        made, done = relief.soften(points, triangles, MARKS)
        left = np.abs(radii(made) - form(HEIGHTS))[MIDDLE]
        self.assertLess(float(left.mean()), 0.25 * 0.001, 'abs a fiftieth of the height long are all but gone, and the limb under them is where it was')
        self.assertLess(float(left.max()), 0.45 * 0.001)
        self.assertGreater(done['softened'], 0.7)

    def test_a_streak_finer_than_a_cell_is_not_put_back_as_a_ripple(self):
        points, triangles = limb(lambda z: RADIUS + 0.0001 * np.sin(2 * np.pi * z / 0.004))
        made, _ = relief.soften(points, triangles, MARKS)
        self.assertLess(float(np.abs(radii(made) - RADIUS)[MIDDLE].max()), 0.7 * 0.0001)

    def test_a_smooth_limb_is_not_drawn_thinner(self):
        points, triangles = limb(lambda z: RADIUS + 0 * z)
        made, _ = relief.soften(points, triangles, MARKS)
        self.assertLess(float(np.abs(radii(made) - RADIUS)[MIDDLE].max()), 0.001 * RADIUS, 'a limb with no relief on it keeps its width')

    def test_the_head_and_the_feet_do_not_move(self):
        points, triangles = limb(lambda z: RADIUS + 0.001 * np.sin(2 * np.pi * z / 0.02))
        made, _ = relief.soften(points, triangles, MARKS)
        fixed = (points[:, 2] > MARKS['chin']) | (points[:, 2] < MARKS['ankle'])
        self.assertTrue(fixed.any())
        self.assertTrue(np.array_equal(made[fixed], points[fixed]))
        self.assertGreater(float(np.abs(made[~fixed] - points[~fixed]).max()), 0.0003)

    def test_a_hem_stays_as_sharp_as_it_was(self):
        step = 0.003
        points, triangles = limb(lambda z: RADIUS + step * (z > 0.5001))
        made, _ = relief.soften(points, triangles, MARKS)
        self.assertGreater(float(np.abs(np.diff(radii(made))).max()), 0.8 * step, 'from one ring to the next, the cloth still stands off the skin')

    def test_nothing_moves_further_than_its_reach(self):
        points, triangles = limb(lambda z: RADIUS + 0.01 * np.sin(2 * np.pi * z / 0.03))
        made, done = relief.soften(points, triangles, MARKS, grain=0, even=0)
        self.assertLessEqual(float(np.linalg.norm(made - points, axis=1).max()), relief.REACH * HEIGHT * 1.0001)
        self.assertGreater(done['movedMost'], 0.5 * relief.REACH)

    def test_no_strength_leaves_it_as_it_is(self):
        points, triangles = limb(lambda z: RADIUS + 0.001 * np.sin(2 * np.pi * z / 0.02))
        made, _ = relief.soften(points, triangles, MARKS, strength=0.0)
        self.assertTrue(np.allclose(made, points, atol=1e-12))

    def test_a_few_points_drawn_onto_their_neighbours_do_not_stop_the_rest(self):
        form = lambda z: RADIUS + 0.004 * np.sin(2 * np.pi * (z - 0.3) / 0.4)
        points, triangles = limb(lambda z: form(z) + 0.001 * np.sin(2 * np.pi * z / 0.02))
        # the corner of a cap, as closing a pocket leaves it: a patch of points all in one place, so the ones inside it have no edge with any length
        ring = RINGS // 2
        for near in range(ring - 2, ring + 3):
            points[near * AROUND + 10:near * AROUND + 15] = points[ring * AROUND + 12]
        made, _ = relief.soften(points, triangles, MARKS)
        left = np.abs(radii(made) - form(HEIGHTS))[MIDDLE]
        self.assertLess(float(left.mean()), 0.3 * 0.001, 'the waves are gone all the same')

    def test_a_point_no_triangle_uses_stays_where_it_is(self):
        points, triangles = limb(lambda z: RADIUS + 0.001 * np.sin(2 * np.pi * z / 0.02))
        points = np.vstack([points, [[0.2, 0.2, 0.5]]])
        made, _ = relief.soften(points, triangles, MARKS)
        self.assertTrue(np.allclose(made[-1], [0.2, 0.2, 0.5]))


def plain_glb(path, points, triangles, parts=1):
    """A GLB as the shape step writes it: positions and triangles, nothing else."""
    where, index = points.astype('<f4').tobytes(), triangles.astype('<u4').tobytes()
    document = {
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1}] * parts}],
        'buffers': [{'byteLength': len(where) + len(index)}],
        'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(where)}, {'buffer': 0, 'byteOffset': len(where), 'byteLength': len(index)}],
        'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': len(points), 'type': 'VEC3', 'min': points.min(axis=0).tolist(), 'max': points.max(axis=0).tolist()},
                      {'bufferView': 1, 'componentType': 5125, 'count': triangles.size, 'type': 'SCALAR'}],
    }
    text = json.dumps(document).encode()
    text += b' ' * (-len(text) % 4)
    data = where + index
    with open(path, 'wb') as file:
        file.write(b'glTF' + struct.pack('<II', 2, 28 + len(text) + len(data)) + struct.pack('<II', len(text), 0x4e4f534a) + text + struct.pack('<II', len(data), 0x004e4942) + data)


class Files(unittest.TestCase):
    def test_a_plain_surface_comes_back_with_its_points_moved_and_nothing_else_changed(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        triangles = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        with tempfile.TemporaryDirectory() as folder:
            plain_glb(f'{folder}/in.glb', points, triangles)
            held, read, faces = relief.read_glb(f'{folder}/in.glb')
            self.assertTrue(np.array_equal(read, points))
            self.assertTrue(np.array_equal(faces, triangles))
            relief.write_glb(f'{folder}/out.glb', held, points * 2 + 0.25)
            again, moved, same = relief.read_glb(f'{folder}/out.glb')
            self.assertTrue(np.allclose(moved, points * 2 + 0.25))
            self.assertTrue(np.array_equal(same, triangles))
            self.assertEqual(again['document']['accessors'][0]['max'], [2.25, 2.25, 2.25])
            self.assertEqual(os.path.getsize(f'{folder}/out.glb') % 4, 0)

    def test_a_mesh_of_several_parts_is_refused(self):
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        with tempfile.TemporaryDirectory() as folder:
            plain_glb(f'{folder}/in.glb', points, np.array([[0, 1, 2]]), parts=2)
            with self.assertRaises(ValueError):
                relief.read_glb(f'{folder}/in.glb')


if __name__ == '__main__':
    unittest.main()
