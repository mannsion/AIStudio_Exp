"""RNM rebasing preserves detail and unrelated GLB buffers."""
import importlib.util
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('COMFY_SKIN', Path(__file__).resolve().parents[1] / 'skin'))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transport = load('normal_transport').transport
replace_normal = load('normal_patch').replace_normal


def blend(base, detail, amount):
    t = base * [2, 2, 2] + [-1, -1, 0]
    u = detail * [-2, -2, 2] + [1, 1, -1]
    u[..., :2] *= amount
    result = t * (t * u).sum(axis=-1, keepdims=True) / t[..., 2:] - u
    result /= np.linalg.norm(result, axis=-1, keepdims=True)
    return result * .5 + .5


class NormalTransportTests(unittest.TestCase):
    def test_exact_rnm_rebase_retains_detail(self):
        old = np.array([[[.62, .46, .98], [.5, .5, 1.]]], dtype=np.float32)
        new = np.array([[[.5, .5, 1.], [.45, .55, .99]]], dtype=np.float32)
        detail = np.array([[[.58, .44, .98], [.42, .52, .99]]], dtype=np.float32)
        composed = blend(old, detail, .25)
        expected = blend(new, detail, .25)
        actual, skipped = transport(old, new, composed)
        self.assertEqual(skipped, 0)
        np.testing.assert_allclose(actual, expected, atol=2e-6)
        same, _ = transport(old, old, composed)
        np.testing.assert_allclose(same, composed, atol=2e-6)

    def test_embedded_normal_replacement_keeps_original_binary_prefix(self):
        binary = b'geometry-and-original-images' + b'\0' * 4
        image = b'\x89PNG\r\n\x1a\nreplacement'
        document = {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': len(binary)}],
                    'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(binary)}],
                    'materials': [{'normalTexture': {'index': 0}, 'pbrMetallicRoughness': {'baseColorFactor': [1, 1, 1, 1]}}],
                    'textures': [{'source': 0}], 'images': [{'bufferView': 0, 'mimeType': 'image/png'}]}
        encoded = json.dumps(document, separators=(',', ':')).encode()
        encoded += b' ' * ((-len(encoded)) % 4)
        blob = struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(encoded) + 8 + len(binary)) + struct.pack('<II', len(encoded), 0x4E4F534A) + encoded + struct.pack('<II', len(binary), 0x004E4942) + binary
        with tempfile.TemporaryDirectory() as folder:
            source, image_file, result = (Path(folder) / name for name in ('source.glb', 'normal.png', 'out.glb'))
            source.write_bytes(blob)
            image_file.write_bytes(image)
            info = replace_normal(str(source), str(image_file), str(result))
            self.assertTrue(info['sourceBinaryPrefixPreserved'])
            raw = result.read_bytes()
            length = struct.unpack_from('<I', raw, 12)[0]
            out_document = json.loads(raw[20:20 + length])
            out_binary = raw[28 + length:]
            self.assertEqual(out_binary[:len(binary)], binary)
            self.assertEqual(out_document['materials'], document['materials'])
            view = out_document['bufferViews'][out_document['images'][0]['bufferView']]
            self.assertEqual(out_binary[view['byteOffset']:view['byteOffset'] + view['byteLength']], image)


if __name__ == '__main__':
    unittest.main()
