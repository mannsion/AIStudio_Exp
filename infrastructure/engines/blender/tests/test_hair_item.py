"""The hair item's skin, charts and file, on small synthetic shapes: no Blender, no engine service."""
import json
import os
import sys
import unittest

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
for path in ('/engine/tools', os.path.join(here, '..', 'tools')):
    sys.path.insert(0, path)
import hair_item


def body_document():
    """A body of three joints: Hips (root), Neck and Head, as the body's file has them (translations only), with their bind matrices."""
    nodes = [{'name': 'geometry_0', 'mesh': 0, 'skin': 0}, {'name': 'mixamorig:Hips', 'translation': [0, 0.1, 0], 'children': [2]}, {'name': 'mixamorig:Neck', 'translation': [0, 0.25, 0], 'children': [3]}, {'name': 'mixamorig:Head', 'translation': [0, 0.03, 0]}]
    ibm = np.zeros((3, 16), np.float32)
    for k, y in enumerate((0.1, 0.35, 0.38)):
        m = np.eye(4)
        m[1, 3] = -y
        ibm[k] = m.T.reshape(-1)
    binary = ibm.tobytes()
    return {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 1]}], 'nodes': nodes, 'skins': [{'joints': [1, 2, 3], 'skeleton': 1, 'inverseBindMatrices': 0}],
            'meshes': [{'primitives': [{'attributes': {'POSITION': 1}}]}],
            'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'MAT4'}, {'bufferView': 1, 'componentType': 5126, 'count': 1, 'type': 'VEC3'}],
            'bufferViews': [{'buffer': 0, 'byteLength': len(binary)}, {'buffer': 0, 'byteOffset': 0, 'byteLength': 12}], 'buffers': [{'byteLength': len(binary)}]}, binary


class SkinTests(unittest.TestCase):
    def long_hair(self):
        """A curtain of points around a neck at x=z=0: from the crown (0.5) down to 0.1."""
        rng = np.random.default_rng(3)
        angle = rng.uniform(-np.pi, np.pi, 4000)
        radius = rng.uniform(0.06, 0.08, 4000)
        y = rng.uniform(0.1, 0.5, 4000)
        return np.stack([np.sin(angle) * radius, y, np.cos(angle) * radius], axis=1)

    def test_everything_above_the_jaw_follows_the_head_rigidly(self):
        points = self.long_hair()
        chains, weights, info = hair_item.chains_and_weights(points, np.array([0, 0.38, 0]), np.array([0, 0.35, 0]), 0.37, 0.5, 0.99)
        self.assertGreater(len(chains), 4)
        high = [w for p, w in zip(points, weights) if p[1] > 0.37 + 0.03 * 0.99]
        self.assertTrue(all(w == [('Head', 1.0)] for w in high))

    def test_weights_sum_to_one_with_smooth_steps_along_a_chain(self):
        points = self.long_hair()
        chains, weights, _ = hair_item.chains_and_weights(points, np.array([0, 0.38, 0]), np.array([0, 0.35, 0]), 0.37, 0.5, 0.99)
        order = np.argsort(-points[:, 1])
        last = None
        for i in order[::40]:
            total = sum(v for _, v in weights[i])
            self.assertAlmostEqual(total, 1.0, places=3)
        # the deeper a point hangs, the more of it is on the deeper joints of its chain
        depth = lambda i: sum(v * (k[1] if k != 'Head' else -1) for k, v in weights[i])
        shallow = [depth(i) for i in range(len(points)) if 0.34 < points[i, 1] < 0.37]
        deep = [depth(i) for i in range(len(points)) if points[i, 1] < 0.15]
        self.assertGreater(np.mean(deep), np.mean(shallow))

    def test_short_hair_that_ends_at_the_jaw_swings_from_the_ear_and_spiky_hair_not_at_all(self):
        rng = np.random.default_rng(4)
        bob = rng.uniform([-0.07, 0.36, -0.07], [0.07, 0.5, 0.07], (3000, 3))
        chains, _, info = hair_item.chains_and_weights(bob, np.array([0, 0.38, 0]), np.array([0, 0.35, 0]), 0.37, 0.5, 0.99)
        self.assertTrue(info['short'])
        spiky = rng.uniform([-0.07, 0.42, -0.07], [0.07, 0.52, 0.07], (3000, 3))
        chains, weights, _ = hair_item.chains_and_weights(spiky, np.array([0, 0.38, 0]), np.array([0, 0.35, 0]), 0.37, 0.5, 0.99)
        self.assertEqual(chains, [])
        self.assertTrue(all(w == [('Head', 1.0)] for w in weights))

    def test_longer_hair_is_heavier_and_slower(self):
        short, long = hair_item.spring_values(0.1), hair_item.spring_values(0.6)
        self.assertLess(long['stiffness'], short['stiffness'])
        self.assertGreater(long['damping'], short['damping'])


class FileTests(unittest.TestCase):
    def test_the_item_keeps_the_body_skeleton_and_adds_spring_joints_under_the_head(self):
        import tempfile
        doc, binary = body_document()
        positions = np.array([[0, 0.45, 0.06], [0.05, 0.45, 0], [0, 0.2, 0.07], [0.02, 0.15, 0.07]], dtype=np.float64)
        triangles = np.array([[0, 1, 2], [1, 3, 2]])
        uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float64)
        normals = np.tile([0, 0, 1.0], (4, 1))
        chains = [{'sector': 0, 'anchor': 0.37, 'tip': 0.15, 'hang': 0.22, 'bones': 2, 'joints': np.array([[0, 0.37, 0.07], [0, 0.26, 0.07], [0, 0.15, 0.07]])}]
        weights = [[('Head', 1.0)], [('Head', 1.0)], [((0, 1), 0.7), ((0, 2), 0.3)], [((0, 2), 1.0)]]
        import io
        from PIL import Image
        png = io.BytesIO()
        Image.new('RGB', (4, 4), (200, 100, 120)).save(png, format='PNG')
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/item.glb'
            written = hair_item.write_item(path, doc, binary, (positions, uv, triangles, normals), chains, weights, png.getvalue(), png.getvalue(), {'name': 'Test', 'body': {'step': 'rig', 'attempt': 'a'}, 'height': 0.987})
            self.assertEqual(written['springChains'], 1)
            made, data = hair_item.read_glb(path)
        names = [n['name'] for n in made['nodes']]
        for name in ('mixamorig:Hips', 'mixamorig:Neck', 'mixamorig:Head', 'Spring_00_00', 'Spring_00_01', 'Spring_00_02'):
            self.assertIn(name, names)
        head = names.index('mixamorig:Head')
        self.assertEqual(made['nodes'][head]['children'], [names.index('Spring_00_00')])
        # a body joint keeps its place in the skin and its bind matrix as it was
        self.assertEqual(made['skins'][0]['joints'][:3], [1, 2, 3])
        ibm = hair_item.accessor_array(made, data, made['skins'][0]['inverseBindMatrices'])
        self.assertEqual(len(ibm), 6)
        self.assertTrue(np.allclose(ibm[:3], hair_item.accessor_array(doc, binary, 0)))
        # the spring joints rest where the chain is: the bind matrix undoes that place
        world = hair_item.skeleton_of(made)[1]
        spring = names.index('Spring_00_01')
        self.assertTrue(np.allclose(world[spring][:3, 3], [0, 0.26, 0.07], atol=1e-6))
        self.assertTrue(np.allclose(np.linalg.inv(world[spring]).T.reshape(-1), ibm[4], atol=1e-5))
        extras = made['scenes'][0]['extras']['aistudio']
        self.assertEqual((extras['kind'], extras['name']), ('hair', 'Test'))
        self.assertEqual(extras['springs'][0]['joints'], ['Spring_00_00', 'Spring_00_01', 'Spring_00_02'])
        # at most four weights a vertex, normalised
        primitive = made['meshes'][0]['primitives'][0]
        joints = hair_item.accessor_array(made, data, primitive['attributes']['JOINTS_0'])
        w = hair_item.accessor_array(made, data, primitive['attributes']['WEIGHTS_0'])
        self.assertTrue(np.allclose(w.sum(axis=1), 1.0, atol=1e-5))


class SurfaceTests(unittest.TestCase):
    def cube(self):
        v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
        t = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
        return v, t

    def test_a_closed_cube_is_clean(self):
        v, t = self.cube()
        self.assertEqual(hair_item.surface_report(t), {'openEdges': 0, 'nonManifoldEdges': 0})

    def test_a_third_face_on_an_edge_is_removed_and_a_missing_one_filled(self):
        v, t = self.cube()
        extra = np.array([[0, 2, 7]])
        v2, t2, did = hair_item.make_manifold(np.concatenate([v, [[0.5, 0.5, 2.0]]]), np.concatenate([t, extra]))
        report = hair_item.surface_report(t2)
        self.assertEqual(report, {'openEdges': 0, 'nonManifoldEdges': 0})
        gone = hair_item.make_manifold(v, t[:-1])
        self.assertEqual(hair_item.surface_report(gone[1]), {'openEdges': 0, 'nonManifoldEdges': 0})
        self.assertGreaterEqual(gone[2]['holesFilled'], 1)

    def test_faces_are_wound_like_the_reference(self):
        v, t = self.cube()
        flipped = t.copy()
        flipped[3] = flipped[3][::-1]
        fixed, count = hair_item.orient_by(v, flipped, (v, t))
        self.assertEqual(count, 1)
        self.assertTrue((fixed == t).all() or all(set(map(tuple, np.roll(f, k).reshape(1, 3))) for f in fixed for k in range(3)))


class PaintTests(unittest.TestCase):
    def test_lab_round_trips(self):
        rgb = np.array([[240.0, 120.0, 90.0], [20.0, 20.0, 30.0], [250.0, 250.0, 250.0]])
        self.assertTrue(np.allclose(hair_item.from_lab(hair_item.to_lab(rgb)), rgb, atol=1.5))

    def test_one_colour_in_tones_is_one_family_and_a_streak_of_another_hue_is_a_second(self):
        rng = np.random.default_rng(2)
        size = 64
        def view(left, right):
            image = np.zeros((size, size, 3), np.uint8)
            image[:, :32] = left
            image[:, 32:] = right
            image = np.clip(image + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)
            return image
        masks = {'v': np.ones((size, size), np.float32)}
        one = hair_item.palette_of({'v': np.concatenate([view((230, 150, 170), (190, 110, 130))])}, masks, erode=0)
        self.assertEqual(len(one), 1)
        two = hair_item.palette_of({'v': view((230, 150, 170), (60, 110, 230))}, masks, erode=0)
        self.assertEqual(len(two), 2)


class ChartTests(unittest.TestCase):
    def test_a_shelf_pack_fits_every_box_inside_the_square(self):
        boxes = [(100, 200), (150, 120), (80, 80), (30, 300)]
        scale, place = hair_item.shelf_pack(boxes, 1024, 14)
        for i, (w, h) in enumerate(boxes):
            x, y = place[i]
            self.assertGreaterEqual(x, 0)
            self.assertLessEqual(x + w * scale, 1024)
            self.assertLessEqual(y + h * scale, 1024)

    def test_texels_of_a_triangle_get_its_points(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        uv = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])
        rows, cols, points, tri, bary = hair_item.texel_points(positions, uv, np.array([[0, 1, 2]]), 64)
        self.assertGreater(len(points), 500)
        self.assertTrue(np.all(points[:, 0] >= -0.06) and np.all(points[:, 0] + points[:, 1] <= 1.06))
        # the texel at the uv of vertex 1 is vertex 1
        near = np.argmin(np.abs(cols + 0.5 - 0.9 * 64) + np.abs(rows + 0.5 - 0.1 * 64))
        self.assertLess(np.linalg.norm(points[near] - [1, 0, 0]), 0.1)


if __name__ == '__main__':
    unittest.main()
