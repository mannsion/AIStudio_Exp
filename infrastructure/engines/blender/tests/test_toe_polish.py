"""Regression checks for inverse toe polish and textured GLB preservation."""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TOOLS = Path(os.environ.get('TOE_TOOLS', Path(__file__).resolve().parents[1] / 'tools' / 'toes'))
sys.path.insert(0, str(TOOLS))
from field import deform
from polish_math import shallow_positions, shallow_plans, transform_normals
from textured_glb import read_textured, write_textured


class ToePolishTests(unittest.TestCase):
    def test_inverse_field_and_normal_transport(self):
        report = {'height': 1., 'floor': 0., 'deformationStrength': .8,
                  'feet': [{'side': 'left', 'cuts': [{'x': .1, 'frontStart': .04, 'frontEnd': .076, 'alreadyOpen': False}]}]}
        base = np.array([[.1, -.08, .01], [.2, -.08, .01]], dtype=np.float64)
        old = deform(base, report['feet'], 1., 0., .8)[0]
        result, changed, jacobians, residual = shallow_positions(old, report, .35)
        expected = deform(base, report['feet'], 1., 0., .8 * .35)[0]
        np.testing.assert_allclose(result, expected, atol=1e-11)
        self.assertEqual(changed.tolist(), [0])
        self.assertLess(residual, 1e-11)
        normals = np.array([[.3, .4, np.sqrt(.75)], [0, 0, 1.]])
        after = transform_normals(normals, changed, jacobians)
        oa, ob, oc, na, nb, nc = (part[0] for part in jacobians)
        old_j = np.array([[1, 0, 0], [oa, ob, oc], [0, 0, 1.]])
        new_j = np.array([[1, 0, 0], [na, nb, nc], [0, 0, 1.]])
        self.assertLess(np.linalg.norm(np.cross(old_j.T @ normals[0], new_j.T @ after[0])), 1e-10)
        np.testing.assert_array_equal(after[1], normals[1])
        self.assertAlmostEqual(shallow_plans(report, .35)[0]['cuts'][0]['frontStart'], .0595)

    def test_textured_glb_changes_only_selected_position_and_normal_bytes(self):
        positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<f4')
        normals = np.tile(np.array([[0, 0, 1]], dtype='<f4'), (3, 1))
        uv = np.array([[0, 0], [1, 0], [0, 1]], dtype='<f4')
        indices = np.array([0, 1, 2], dtype='<u4')
        image = b'preserved-image-bytes'
        chunks, views = [], []
        for blob in (indices.tobytes(), positions.tobytes(), normals.tobytes(), uv.tobytes(), image):
            offset = sum(map(len, chunks))
            chunks.append(blob + b'\0' * ((-len(blob)) % 4))
            views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(blob)})
        binary = b''.join(chunks)
        doc = {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': len(binary)}], 'bufferViews': views,
               'accessors': [{'bufferView': 0, 'componentType': 5125, 'count': 3, 'type': 'SCALAR'},
                             {'bufferView': 1, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
                             {'bufferView': 2, 'componentType': 5126, 'count': 3, 'type': 'VEC3'},
                             {'bufferView': 3, 'componentType': 5126, 'count': 3, 'type': 'VEC2'}],
               'meshes': [{'primitives': [{'attributes': {'POSITION': 1, 'NORMAL': 2, 'TEXCOORD_0': 3}, 'indices': 0, 'material': 0}]}],
               'nodes': [{'mesh': 0}], 'materials': [{'name': 'preserved'}], 'images': [{'bufferView': 4, 'mimeType': 'image/png'}]}
        encoded = json.dumps(doc, separators=(',', ':')).encode()
        encoded += b' ' * ((-len(encoded)) % 4)
        data = struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(encoded) + 8 + len(binary)) + struct.pack('<II', len(encoded), 0x4E4F534A) + encoded + struct.pack('<II', len(binary), 0x004E4942) + binary
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / 'source.glb', Path(folder) / 'output.glb'
            source.write_bytes(data)
            state = read_textured(str(source))
            points, adjusted = state['points'].copy(), state['normals'].copy()
            points[0, 1] += .1
            adjusted[0] = [.6, .8, 0]
            info = write_textured(state, str(output), points, adjusted, np.array([0]))
            again = read_textured(str(output))
            self.assertTrue(info['indicesUvsMaterialsImagesPreserved'])
            self.assertEqual(again['document']['materials'], doc['materials'])
            np.testing.assert_array_equal(again['faces'], [[0, 1, 2]])
            result_binary = bytearray(again['binary'])
            for offset, length in ((views[1]['byteOffset'] + 8, 4), (views[2]['byteOffset'], 12)):
                result_binary[offset:offset + length] = binary[offset:offset + length]
            self.assertEqual(result_binary, binary)


if __name__ == '__main__':
    unittest.main()
