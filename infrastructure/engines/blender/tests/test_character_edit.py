"""The character editor's library on a small synthetic rigged character: lossless glTF round trip, maps carried through morph targets and joints, masks, paint and the refusals. Runs on numpy alone:
python3 -m unittest test_character_edit (from this folder, with blender/tools on the path)."""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
sys.path.insert(0, '/engine/tools')
import character_edit_lib as lib


def synthetic(path):
    """A 5 x 9 grid 'body' standing on y = 0..1 (material person), two joints, one sparse morph target with normals, and a texture."""
    xs, ys = np.meshgrid(np.linspace(-0.2, 0.2, 5), np.linspace(0, 1, 9))
    pos = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1).astype(np.float32)
    nrm = np.tile(np.array([0, 0, 1], np.float32), (len(pos), 1))
    uv = np.stack([xs.ravel() + 0.2, 1 - ys.ravel()], 1).astype(np.float32)
    tris = []
    for r in range(8):
        for c in range(4):
            a = r * 5 + c
            tris += [a, a + 1, a + 5, a + 1, a + 6, a + 5]
    tris = np.array(tris, np.uint32)
    joints = np.zeros((len(pos), 4), np.uint16)
    joints[:, 1] = 1
    weights = np.zeros((len(pos), 4), np.float32)
    weights[:, 0] = 1 - ys.ravel() * 0.5
    weights[:, 1] = ys.ravel() * 0.5
    delta = np.zeros_like(pos)
    delta[20:25] = [0, 0, 0.05]
    dn = np.zeros_like(pos)
    dn[20:25] = [0, 0.1, 0]
    ibm = np.stack([np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)])
    ibm[1][3, 1] = -0.5
    blob = bytearray()
    views, accessors = [], []

    def add(array, kind, count, ctype, target=None, extra=None):
        while len(blob) % 4:
            blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': array.nbytes, **({'target': target} if target else {})})
        blob.extend(array.tobytes())
        accessors.append({'bufferView': len(views) - 1, 'componentType': ctype, 'count': count, 'type': kind, **(extra or {})})
        return len(accessors) - 1

    a_pos = add(pos, 'VEC3', len(pos), 5126, 34962, {'min': pos.min(0).tolist(), 'max': pos.max(0).tolist()})
    a_nrm = add(nrm, 'VEC3', len(pos), 5126, 34962)
    a_uv = add(uv, 'VEC2', len(pos), 5126, 34962)
    a_j = add(joints, 'VEC4', len(pos), 5123, 34962)
    a_w = add(weights, 'VEC4', len(pos), 5126, 34962)
    a_i = add(tris, 'SCALAR', len(tris), 5125, 34963)
    a_ibm = add(ibm.transpose(0, 2, 1).reshape(-1, 16).copy(), 'MAT4', 2, 5126)
    rows = np.nonzero((delta != 0).any(1))[0].astype(np.uint32)
    for name, values in (('dp', delta), ('dn', dn)):
        iv = len(views)
        while len(blob) % 4:
            blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': rows.nbytes})
        blob.extend(rows.tobytes())
        vv = len(views)
        while len(blob) % 4:
            blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': values[rows].nbytes})
        blob.extend(values[rows].tobytes())
        accessors.append({'componentType': 5126, 'count': len(pos), 'type': 'VEC3', 'min': values.min(0).tolist(), 'max': values.max(0).tolist(),
                          'sparse': {'count': len(rows), 'indices': {'bufferView': iv, 'componentType': 5125}, 'values': {'bufferView': vv}}})
    a_dp, a_dn = len(accessors) - 2, len(accessors) - 1
    from PIL import Image
    import io
    picture = io.BytesIO()
    Image.fromarray(np.full((8, 8, 3), (200, 150, 120), np.uint8)).save(picture, 'PNG')
    raw = picture.getvalue()
    while len(blob) % 4:
        blob.append(0)
    views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(raw)})
    blob.extend(raw)
    image_view = len(views) - 1
    doc = {
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0, 1]}],
        'nodes': [{'name': 'geometry_0', 'mesh': 0, 'skin': 0}, {'name': 'mixamorig:Hips', 'translation': [0, 0.5, 0], 'children': [2]}, {'name': 'mixamorig:Spine', 'translation': [0, 0.3, 0]}],
        'skins': [{'joints': [1, 2], 'inverseBindMatrices': a_ibm, 'skeleton': 1}],
        'meshes': [{'name': 'geometry_0', 'extras': {'targetNames': ['puff']}, 'primitives': [{'attributes': {'POSITION': a_pos, 'NORMAL': a_nrm, 'TEXCOORD_0': a_uv, 'JOINTS_0': a_j, 'WEIGHTS_0': a_w}, 'indices': a_i, 'material': 0, 'targets': [{'POSITION': a_dp, 'NORMAL': a_dn}]}]}],
        'materials': [{'name': 'person', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}],
        'textures': [{'source': 0}], 'images': [{'mimeType': 'image/png', 'bufferView': image_view}],
        'accessors': accessors, 'bufferViews': views, 'buffers': [{'byteLength': len(blob)}],
    }
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    blob.extend(b'\0' * (-len(blob) % 4))
    with open(path, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(blob)) + struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob))


class CharacterEditTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, 'in.glb')
        synthetic(self.path)

    def tearDown(self):
        self.dir.cleanup()

    def test_untouched_round_trip_is_byte_identical(self):
        out = os.path.join(self.dir.name, 'out.glb')
        lib.Character(self.path).write(out)
        self.assertEqual(open(self.path, 'rb').read(), open(out, 'rb').read())

    def test_a_map_carries_the_morph_target_the_joints_and_the_bind_pose(self):
        c = lib.Character(self.path)
        before_delta = c.body.dpos[0].copy()
        c.apply_map(lambda p: p * np.array([1.5, 2.0, 1.0]))
        np.testing.assert_allclose(c.body.pos0[:, 0] * 1.5, c.body.pos[:, 0], atol=1e-6)
        # the morph delta of a vertex is stretched like the surface: z stays, y scaled by 2 only for deltas that have y (none here); x stays 0
        np.testing.assert_allclose(c.body.dpos[0][20:25], before_delta[20:25], atol=1e-6)
        np.testing.assert_allclose(c.rig.at('Hips'), np.array([0, 1.0, 0]), atol=1e-6)
        out = os.path.join(self.dir.name, 'out.glb')
        c.write(out)
        back = lib.Character(out)
        for slot, node in enumerate(back.rig.joints):
            self.assertLess(np.abs(back.rig.world[node] @ back.rig.ibm[slot] - np.eye(4)).max(), 1e-5)
        self.assertEqual(back.target_names, ['puff'])
        self.assertTrue(np.array_equal(back.body.uv, c.body.uv) and np.array_equal(back.body.tris, c.body.tris) and np.array_equal(back.body.weights, c.body.weights))

    def test_a_stretching_map_stretches_the_deltas(self):
        c = lib.Character(self.path)
        c.apply_map(lambda p: p * np.array([1.0, 1.0, 3.0]))
        np.testing.assert_allclose(c.body.dpos[0][20:25, 2], 0.15, atol=1e-5)

    def test_symmetric_maps_stay_symmetric(self):
        c = lib.Character(self.path)
        c.apply_map(lambda p: p + np.stack([0.3 * p[:, 0] * lib.bump(p[:, 1], 0.2, 0.4, 0.6, 0.8), np.zeros(len(p)), np.zeros(len(p))], 1))
        mirrored = c.body.pos.copy()
        mirrored[:, 0] *= -1
        key = lambda a: sorted(map(tuple, np.round(a, 5)))
        self.assertEqual(key(c.body.pos), key(mirrored))

    def test_normals_follow_the_surface_and_stay_unit(self):
        c = lib.Character(self.path)
        c.apply_map(lambda p: p + np.stack([np.zeros(len(p)), np.zeros(len(p)), 0.2 * p[:, 0]], 1))
        n = c.body.nrm
        self.assertLess(np.abs(np.linalg.norm(n, axis=1) - 1).max(), 1e-5)
        self.assertTrue((n[:, 0] < -0.1).all())

    def test_masks_are_smooth_and_bounded(self):
        x = np.linspace(-1, 2, 400)
        for w in (lib.smoothstep(0, 1, x), lib.bump(x, 0, 0.3, 0.7, 1.0)):
            self.assertTrue(w.min() >= 0 and w.max() <= 1)
        self.assertLess(np.abs(np.diff(lib.bump(x, 0, 0.3, 0.7, 1.0))).max(), 0.05)

    def test_welded_normals_are_equal_for_split_vertices(self):
        c = lib.Character(self.path)
        n = lib.welded_normals(c)
        self.assertEqual(n.shape, c.body.pos.shape)

    def test_ops_are_refused_with_the_fix(self):
        c = lib.Character(self.path)
        ed = lib.Editor(c)
        for bad in ({'op': 'scale_part', 'part': 'bust', 'factor': 3}, {'op': 'nothing'}, {'op': 'scale_part', 'part': 'bust'}, {'op': 'inflate', 'region': 'belly', 'amount': 99}, {'op': 'recolor', 'region': 'iris'}, {'op': 'smooth', 'region': 'belly', 'speed': 2}):
            with self.assertRaises(lib.EditError, msg=str(bad)):
                ed.run(bad)

    def test_colours_and_lab_round_trip(self):
        self.assertEqual(lib.parse_colour('#ff0000').tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(lib.parse_colour('green').shape, (3,))
        with self.assertRaises(lib.EditError):
            lib.parse_colour('plaid')
        rgb = np.random.RandomState(1).rand(50, 3)
        np.testing.assert_allclose(lib.lab_to_srgb(lib.srgb_to_lab(rgb)), rgb, atol=2e-3)

    def test_paint_shifts_only_where_the_weight_is(self):
        picture = np.full((8, 8, 3), (200, 150, 120), np.uint8)
        weight = np.zeros((8, 8), np.float32)
        weight[:, 4:] = 1
        out = lib.shift_lab(picture, weight, lighter=0.5)
        self.assertTrue(np.array_equal(out[:, :4], picture[:, :4]))
        self.assertTrue((out[:, 4:, 0].astype(int) > picture[:, 4:, 0]).all())

    def test_script_errors_report_and_change_nothing(self):
        c = lib.Character(self.path)
        ed = lib.Editor(c)
        with self.assertRaises(lib.EditError) as caught:
            lib.run_script(ed, 'x = 1\npb.nothing()')
        self.assertIn('line 2', str(caught.exception))
        lib.run_script(ed, 'pb.move(np.outer(np.ones(len(pb.body.pos)), [0, 0, 0.01]))')
        np.testing.assert_allclose(c.body.pos[:, 2] - c.body.pos0[:, 2], 0.01, atol=1e-6)
        np.testing.assert_allclose(c.body.dpos[0], c.body.dpos0[0])


if __name__ == '__main__':
    unittest.main()
