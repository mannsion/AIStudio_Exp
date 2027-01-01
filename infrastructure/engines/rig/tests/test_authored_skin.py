"""Weight-only native GLB writeback and exact loader correspondence."""
import copy
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path[:0] = ['/engine', '/opt/skintokens']
from skintokens.glb_io import load_asset
from skintokens.transfer import _node_parents, _world_matrix
from pygltflib import GLTF2
from authored_skin.glb import _accessor, _read, inspect, write


def encode(document, binary, path):
    document = copy.deepcopy(document)
    document['buffers'][0]['byteLength'] = len(binary)
    text = json.dumps(document, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    binary += b'\0' * (-len(binary) % 4)
    path.write_bytes(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(binary)) +
                     struct.pack('<II', len(text), 0x4e4f534a) + text +
                     struct.pack('<II', len(binary), 0x004e4942) + binary)


class AuthoredSkinTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = os.environ['AISTUDIO_TEST_AUTHORED_MESH']
        cls.asset = load_asset(cls.path)
        cls.source = inspect(cls.path, cls.asset)

    def test_body_only_reordered_channels_preserve_original_glb(self):
        source = self.source
        self.assertEqual(len(source.joint_names), 52)
        self.assertEqual(source.total_parts, 3)
        self.assertEqual(len(source.body_parts), 1)
        channels = list(reversed(source.joint_names))
        dense = np.zeros((len(source.vertices), 52), np.float32)
        sentinel = np.arange(len(dense)) % 52
        dense[np.arange(len(dense)), sentinel] = 1
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'weighted.glb')
            metrics = write(source, dense, channels, path)
            from authored_skin.glb import verify
            self.assertEqual(verify(source, path), {
                'sourceMeshSha256': source.digest, 'joints': 52, 'vertices': len(source.vertices),
                'maxInfluences': 1, 'maxWeightSumError': 0.0,
            })
            output, binary, _ = _read(path)
            self.assertEqual(binary[:len(source.binary)], source.binary)
            self.assertEqual(metrics['sourceMeshSha256'], source.digest)
            self.assertEqual(metrics['maxInfluences'], 1)
            self.assertEqual(metrics['maxWeightSumError'], 0)
            self.assertTrue(metrics['garmentWeightsPreserved'])
            for part in source.body_parts:
                attrs = output['meshes'][part.mesh]['primitives'][part.primitive]['attributes']
                indices = _accessor(output, binary, attrs['JOINTS_0'])
                weights = _accessor(output, binary, attrs['WEIGHTS_0'])
                expected = np.array([source.joint_names.index(channels[index]) for index in sentinel[part.body_start:part.body_start + part.count]])
                np.testing.assert_array_equal(indices[:, 0], expected)
                np.testing.assert_array_equal(weights[:, 0], 1)
                np.testing.assert_array_equal(weights[:, 1:], 0)
            restored = copy.deepcopy(output)
            for part in source.body_parts:
                current = restored['meshes'][part.mesh]['primitives'][part.primitive]['attributes']
                original = source.document['meshes'][part.mesh]['primitives'][part.primitive]['attributes']
                current['JOINTS_0'], current['WEIGHTS_0'] = original['JOINTS_0'], original['WEIGHTS_0']
            restored['accessors'] = restored['accessors'][:len(source.document['accessors'])]
            restored['bufferViews'] = restored['bufferViews'][:len(source.document['bufferViews'])]
            restored['buffers'][0]['byteLength'] = source.document['buffers'][0]['byteLength']
            self.assertEqual(restored, source.document)

    def test_rejects_invalid_rows_and_channel_identity(self):
        source = self.source
        dense = np.zeros((len(source.vertices), 52), np.float32)
        dense[:, 0] = 1
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'bad.glb')
            for value in (np.nan, -1, 0):
                bad = dense.copy()
                bad[0] = 0
                bad[0, 0] = value
                with self.assertRaises(ValueError):
                    write(source, bad, source.joint_names, path)
            with self.assertRaises(ValueError):
                write(source, dense, source.joint_names[:-1] + source.joint_names[:1], path)

    def test_top_four_are_normalized_and_discarded_mass_is_reported(self):
        source = self.source
        dense = np.zeros((len(source.vertices), 52), np.float32)
        dense[:, :5] = [8, 4, 2, 1, .5]
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'weighted.glb')
            metrics = write(source, dense, source.joint_names, path)
            output, binary, _ = _read(path)
            attrs = output['meshes'][source.body_parts[0].mesh]['primitives'][source.body_parts[0].primitive]['attributes']
            weights = _accessor(output, binary, attrs['WEIGHTS_0'])
            np.testing.assert_allclose(weights[0], np.array([8, 4, 2, 1]) / 15, atol=1e-7)
            self.assertAlmostEqual(metrics['maxDiscardedMass'], .5 / 15.5, places=6)
            self.assertLess(metrics['maxWeightSumError'], 1e-6)

    def test_rejects_non_bind_pose_and_instanced_mesh(self):
        document, binary, _ = _read(self.path)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'changed.glb'
            posed = copy.deepcopy(document)
            joint = posed['skins'][0]['joints'][1]
            node = posed['nodes'][joint]
            if 'matrix' in node:
                node['matrix'][12] += .02
            else:
                translation = list(node.get('translation', [0, 0, 0]))
                translation[0] += .02
                node['translation'] = translation
            encode(posed, binary, path)
            with self.assertRaisesRegex(ValueError, 'bind pose'):
                inspect(str(path), load_asset(str(path)))
            instanced = copy.deepcopy(document)
            body = self.source.body_parts[0]
            instanced['nodes'].append(copy.deepcopy(instanced['nodes'][body.node]))
            instanced['scenes'][instanced.get('scene', 0)]['nodes'].append(len(instanced['nodes']) - 1)
            encode(instanced, binary, path)
            with self.assertRaisesRegex(ValueError, 'Instanced'):
                inspect(str(path), load_asset(str(path)))

    def test_scaled_ancestor_and_interleaved_positions_match_exactly(self):
        document, binary, _ = _read(self.path)
        root = document['scenes'][document.get('scene', 0)]['nodes'][0]
        document['nodes'][root]['scale'] = [1.1, .9, 1.05]
        part = self.source.body_parts[0]
        attrs = document['meshes'][part.mesh]['primitives'][part.primitive]['attributes']
        position = _accessor(document, binary, attrs['POSITION']).astype('<f4')
        interleaved = np.zeros((len(position), 4), dtype='<f4')
        interleaved[:, :3] = position
        binary += b'\0' * (-len(binary) % 4)
        offset = len(binary)
        binary += interleaved.tobytes()
        document['bufferViews'].append({'buffer': 0, 'byteOffset': offset, 'byteLength': interleaved.nbytes, 'byteStride': 16})
        accessor = document['accessors'][attrs['POSITION']]
        accessor['bufferView'], accessor['byteOffset'] = len(document['bufferViews']) - 1, 0
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'scaled.glb'
            encode(document, binary, path)
            source = inspect(str(path), load_asset(str(path)))
            gltf = GLTF2().load_binary(str(path))
            parents = _node_parents(gltf)
            expected = np.asarray([_world_matrix(gltf, parents, index, {})[:3, 3] for index in gltf.skins[0].joints])
            np.testing.assert_allclose(source.joints, expected, atol=1e-7)

    def test_rejects_wrong_topology_and_ambiguous_parts(self):
        altered = copy.copy(self.asset)
        altered.faces = self.asset.faces.copy()
        part = self.source.body_parts[0].asset_part
        first = int(np.r_[0, self.asset.face_bias][part])
        altered.faces[first, [0, 1]] = altered.faces[first, [1, 0]]
        with self.assertRaisesRegex(ValueError, 'correspondence'):
            inspect(self.path, altered)
        body = self.source.body_parts[0]
        a = self.asset
        vertices = np.concatenate((a.vertices, a.vertices[body.asset_start:body.asset_start + body.count]))
        normals = np.concatenate((a.vertex_normals, a.vertex_normals[body.asset_start:body.asset_start + body.count]))
        bounds = np.r_[0, a.face_bias]
        body_faces = a.faces[bounds[body.asset_part]:bounds[body.asset_part + 1]] - body.asset_start + len(a.vertices)
        duplicated = SimpleNamespace(vertices=vertices, vertex_normals=normals, faces=np.concatenate((a.faces, body_faces)),
                                     vertex_bias=np.r_[a.vertex_bias, len(vertices)], face_bias=np.r_[a.face_bias, len(a.faces) + len(body_faces)],
                                     mesh_names=list(a.mesh_names) + ['duplicate'])
        with self.assertRaisesRegex(ValueError, 'unique'):
            inspect(self.path, duplicated)


if __name__ == '__main__':
    unittest.main()
