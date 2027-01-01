"""The skin tool of the base character: rasteriser, warp, tone, lash band, iris reading, and a whole run on a small synthetic character with every kind of missing input."""
import io
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, '/engine/tools')
sys.path.insert(0, '/engine/tools/base')
import skin as skin_tool
import skin_geo as geo
import skin_paint as paint
import skin_portrait as por


def sphere(center, radius, rings=24, segments=32, squash=1.0):
    """A UV sphere: positions, uvs, triangles."""
    pos, uv = [], []
    for i in range(rings + 1):
        v = i / rings
        theta = v * np.pi
        for j in range(segments + 1):
            u = j / segments
            phi = u * 2 * np.pi
            pos.append([center[0] + radius * np.sin(theta) * np.sin(phi), center[1] + radius * np.cos(theta), center[2] + radius * squash * np.sin(theta) * np.cos(phi)])
            uv.append([u, v])
    tris = []
    for i in range(rings):
        for j in range(segments):
            a = i * (segments + 1) + j
            b = a + segments + 1
            tris += [[a, b, a + 1], [a + 1, b, b + 1]]
    return np.array(pos, np.float32), np.array(uv, np.float32), np.array(tris, np.uint32)


def write_glb(path, meshes):
    """meshes: [(name, pos, uv, tris)] as one node each; a plain glTF with an embedded buffer."""
    blob, views, accessors, nodes, mesh_list = bytearray(), [], [], [], []

    def add(array, kind, ctype, target=None, minmax=False):
        while len(blob) % 4:
            blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': array.nbytes, **({'target': target} if target else {})})
        blob.extend(array.tobytes())
        accessor = {'bufferView': len(views) - 1, 'componentType': ctype, 'count': len(array) if array.ndim > 1 else len(array), 'type': kind}
        if minmax:
            accessor['min'], accessor['max'] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
        accessors.append(accessor)
        return len(accessors) - 1
    for name, pos, uv, tris in meshes:
        p = add(pos, 'VEC3', 5126, 34962, True)
        t = add(uv, 'VEC2', 5126, 34962)
        i = add(tris.reshape(-1), 'SCALAR', 5125, 34963)
        accessors[i]['count'] = int(tris.size)
        mesh_list.append({'name': name, 'primitives': [{'attributes': {'POSITION': p, 'TEXCOORD_0': t}, 'indices': i}]})
        nodes.append({'name': name, 'mesh': len(mesh_list) - 1})
    g = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': list(range(len(nodes)))}], 'nodes': nodes, 'meshes': mesh_list, 'accessors': accessors, 'bufferViews': views, 'buffers': [{'byteLength': len(blob)}]}
    text = json.dumps(g).encode()
    text += b' ' * (-len(text) % 4)
    blob.extend(b'\0' * (-len(blob) % 4))
    with open(path, 'wb') as file:
        file.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + len(blob)) + struct.pack('<I4s', len(text), b'JSON') + text + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob))


class SkinTests(unittest.TestCase):
    def test_raster_covers_a_square_and_interpolates(self):
        xy = np.array([[0, 0], [8, 0], [0, 8], [8, 8]], float)
        tri, bary = geo.raster(xy, np.array([[0, 1, 2], [1, 3, 2]]), 8)
        self.assertTrue((tri >= 0).all())
        values = np.array([0.0, 8.0, 0.0, 8.0])  # = x
        x = geo.interpolate(values, np.array([[0, 1, 2], [1, 3, 2]]), tri, bary)[..., 0]
        self.assertTrue(np.allclose(x[3], np.arange(8) + 0.5, atol=1e-4))

    def test_depth_keeps_the_nearest(self):
        xy = np.array([[0, 0], [8, 0], [0, 8]], float)
        tris = np.array([[0, 1, 2], [0, 1, 2]])
        # same triangle twice: the second is nearer only through its depth values
        tid, _ = geo.raster(np.vstack([xy, xy]), np.array([[0, 1, 2], [3, 4, 5]]), 8, depth=np.array([0, 0, 0, 1, 1, 1], np.float32))
        self.assertTrue(set(np.unique(tid[tid >= 0])) == {1})

    def test_warp_is_exact_at_its_anchors(self):
        model = np.array([[-0.03, 1.6], [0.03, 1.6], [0.0, 1.55], [0.0, 1.62], [0.02, 1.57]])
        portrait = np.array([[700, 900.0], [1300, 905], [1000, 1240], [1002, 880], [1150, 1200]])
        w = paint.Warp(model, portrait, smoothing=1e-4)
        self.assertLess(w.inverse_error(model, portrait), 0.5)

    def test_tone_ignores_shadow_and_highlight(self):
        base = por.to_linear(np.array([0.9, 0.7, 0.6]))
        pile = np.tile(base, (1000, 1))
        pile[:150] *= 0.3
        pile[150:300] = 1.0
        got = por.robust_colour(pile)
        self.assertTrue(np.allclose(got, base, atol=0.02))

    def test_lash_band_hugs_the_rim_and_stays_above_it(self):
        x = np.linspace(-0.012, 0.012, 60)
        outline = {'upper': np.stack([x, 0.003 * (1 - (x / 0.012) ** 2) + 1.6], axis=1), 'lower': np.stack([x, -0.003 * (1 - (x / 0.012) ** 2) + 1.6], axis=1),
                   'left': np.array([-0.012, 1.6]), 'right': np.array([0.012, 1.6]), 'width': 0.024, 'height': 0.006}
        X, Y = np.meshgrid(np.linspace(-0.02, 0.02, 400), np.linspace(1.59, 1.615, 300))
        band, low = paint.lash_alpha(X.ravel(), Y.ravel(), outline, 1, 0.0001, 'anime', 0.024)
        band = band.reshape(X.shape)
        rim = np.interp(X, outline['upper'][:, 0], outline['upper'][:, 1])
        self.assertGreater(band.max(), 0.9)
        self.assertEqual(float(band[(Y < rim - 0.0002) & (X > -0.011) & (X < 0.011)].max()), 0.0)  # nothing below the upper rim (that is the eye)
        self.assertEqual(float(band[Y > 1.6 + 0.01].max()), 0.0)  # and no bleeding onto the brow

    def test_iris_is_read_round_and_centred(self):
        img = Image.new('RGB', (512, 512), (240, 205, 185))
        d = ImageDraw.Draw(img)
        d.ellipse((60, 205, 450, 345), fill=(245, 245, 247))           # the opening
        d.ellipse((180, 187, 330, 337), fill=(120, 80, 170))           # the iris (radius 75), cut by the lids
        d.ellipse((233, 240, 277, 284), fill=(5, 5, 8))
        d.ellipse((244, 232, 258, 246), fill=(255, 255, 255))
        d.rectangle((0, 0, 512, 222), fill=(240, 205, 185))             # the upper lid over it
        d.rectangle((0, 330, 512, 512), fill=(240, 205, 185))
        cx, cy, r = por.find_iris(np.asarray(img))
        self.assertAlmostEqual(cx, 255, delta=12)
        self.assertAlmostEqual(cy, 262, delta=15)
        self.assertGreater(r, 55)
        self.assertLess(r, 90)

    def test_whole_run_on_a_synthetic_character_with_nothing_but_the_mesh(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(f'{folder}/in')
            os.makedirs(f'{folder}/out')
            body = sphere((0, 1.6, 0), 0.09)
            left, right = sphere((0.03, 1.62, 0.085), 0.012), sphere((-0.03, 1.62, 0.085), 0.012)
            eyes = (np.vstack([left[0], right[0]]), np.vstack([left[1], right[1]]), np.vstack([left[2], right[2] + len(left[0])]))
            write_glb(f'{folder}/in/mesh.glb', [('Body', *body), ('Eyes', *eyes)])
            files, metrics = skin_tool.run({'size': 1024}, f'{folder}/in', f'{folder}/out', lambda line: None, lambda *a, **k: None)
            self.assertTrue(os.path.exists(f'{folder}/out/mesh.glb'))
            out = geo.Scene(f'{folder}/out/mesh.glb')
            names = [m['name'] for m in out.glb.g['materials']]
            self.assertIn('Skin', names)
            self.assertIn('Eye', names)
            self.assertEqual(len(out.glb.g['images']), 3)  # albedo, roughness, the eyes
            albedo = np.asarray(Image.open(f'{folder}/out/albedo.png').convert('RGB'))
            self.assertEqual(albedo.shape, (1024, 1024, 3))
            self.assertFalse(metrics['landmarks'])
            # the even skin has no stray colour: the middle of the texture is within a few levels of the tone
            tone = (por.to_srgb(metrics['toneFace']) * 255).astype(int)
            self.assertLess(np.abs(albedo[512, 100].astype(int) - tone).max(), 12)

    def test_style_words(self):
        self.assertEqual(paint.style_of('anime'), 'anime')
        self.assertEqual(paint.style_of('photorealistic'), 'realistic')
        self.assertEqual(paint.style_of(''), 'stylized')


if __name__ == '__main__':
    unittest.main()
