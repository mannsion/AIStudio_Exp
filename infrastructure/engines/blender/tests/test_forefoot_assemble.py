import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'toes'))
from forefoot_assemble import assemble, chunks, accessor


def make_glb(path, points, groups):
    binary = bytearray()
    views, accessors = [], []
    def add(values, component, kind, columns):
        while len(binary) % 4: binary.append(0)
        values = np.asarray(values, dtype='<f4' if component == 5126 else '<u4').reshape(-1, columns)
        offset = len(binary); binary.extend(values.tobytes())
        views.append({'buffer': 0, 'byteOffset': offset, 'byteLength': values.nbytes})
        accessors.append({'bufferView': len(views)-1, 'componentType': component, 'count': len(values), 'type': kind})
        return len(accessors)-1
    blender = np.asarray(points, dtype=float)
    positions = np.column_stack((blender[:, 0], blender[:, 2], -blender[:, 1]))
    p = add(positions, 5126, 'VEC3', 3)
    n = add(np.tile([0, 1, 0], (len(points), 1)), 5126, 'VEC3', 3)
    coordinate = np.arange(len(points), dtype=float) / 10
    uv = add(np.column_stack((coordinate, coordinate * coordinate)), 5126, 'VEC2', 2)
    primitives = []
    for material, faces in groups:
        i = add(faces, 5125, 'SCALAR', 1)
        primitives.append({'attributes': {'POSITION': p, 'NORMAL': n, 'TEXCOORD_0': uv}, 'indices': i, 'material': material})
    document = {'asset': {'version': '2.0'}, 'buffers': [{'byteLength': len(binary)}], 'bufferViews': views,
                'accessors': accessors, 'materials': [{'name': 'person'}, {'name': 'forefoot source paint'}],
                'meshes': [{'primitives': primitives}], 'nodes': [{'mesh': 0}], 'scenes': [{'nodes': [0]}], 'scene': 0}
    payload = json.dumps(document, separators=(',', ':')).encode(); payload += b' ' * (-len(payload) % 4)
    while len(binary) % 4: binary.append(0)
    with open(path, 'wb') as out:
        out.write(struct.pack('<4sII', b'glTF', 2, 28 + len(payload) + len(binary)))
        out.write(struct.pack('<II', len(payload), 0x4e4f534a)); out.write(payload)
        out.write(struct.pack('<II', len(binary), 0x004e4942)); out.write(binary)


class AssemblyTest(unittest.TestCase):
    def test_retains_body_buffers_and_only_replaces_foot_cut(self):
        source_points = [(0,0,1),(.1,0,1),(0,.1,1), (.1,0,0),(.2,0,0),(.1,-.1,0),
                         (-.1,0,0),(-.2,0,0),(-.1,-.1,0)]
        candidate_points = source_points + [(.1,-.05,0),(.2,-.05,0),(-.1,-.05,0),(-.2,-.05,0)]
        with tempfile.TemporaryDirectory() as folder:
            source, candidate, output = [os.path.join(folder, n) for n in ('source.glb', 'candidate.glb', 'output.glb')]
            make_glb(source, source_points, [(0, [[0,1,2],[3,4,5],[6,7,8]])])
            make_glb(candidate, candidate_points, [(0, [[0,1,2],[3,4,9],[6,7,11]]), (1, [[9,10,5],[11,12,8]])])
            report = {'feet': {side: {'cutPlaneNormal': [0,-1], 'cutPlaneOffset': .05} for side in ('Left','Right')}}
            original_doc, original_binary = chunks(source)
            metrics = assemble(source, candidate, report, output)
            result, binary = chunks(output)
            self.assertEqual(binary[:len(original_binary)], original_binary)
            self.assertEqual(result['materials'][0], original_doc['materials'][0])
            self.assertEqual(metrics['originalTrianglesRetained'], 1)
            self.assertEqual(metrics['originalLocalTrianglesRemoved'], 2)
            self.assertEqual(metrics['clippedBodyTrianglesAdded'], 2)
            self.assertEqual(len(result['meshes'][0]['primitives']), 3)
            primitive = result['meshes'][0]['primitives'][0]
            np.testing.assert_array_equal(accessor(result, binary, primitive['indices'], 1).ravel(), [0,1,2])

    def test_copies_only_graft_images_from_candidate(self):
        points = [(0,0,1),(.1,0,1),(0,.1,1), (.1,0,0),(.2,0,0),(.1,-.1,0),
                  (-.1,0,0),(-.2,0,0),(-.1,-.1,0)]
        candidate_points = points + [(.1,-.05,0),(.2,-.05,0),(-.1,-.05,0),(-.2,-.05,0)]
        with tempfile.TemporaryDirectory() as folder:
            source, candidate, output = [os.path.join(folder,n) for n in ('s.glb','c.glb','o.glb')]
            make_glb(source,points,[(0,[[0,1,2],[3,4,5],[6,7,8]])])
            make_glb(candidate,candidate_points,[(0,[[0,1,2],[3,4,9],[6,7,11]]),(1,[[9,10,5],[11,12,8]])])
            doc, binary = chunks(candidate)
            for name, payload in [('unused-body', b'X'*4096), ('graft', b'graft-data')]:
                while len(binary)%4: binary.append(0)
                offset=len(binary); binary.extend(payload)
                doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(payload)})
                doc.setdefault('images',[]).append({'name':name,'bufferView':len(doc['bufferViews'])-1,'mimeType':'image/png'})
            doc['textures']=[{'source':0},{'source':1}]
            doc['materials'][1]['pbrMetallicRoughness']={'baseColorTexture':{'index':1}}
            while len(binary)%4: binary.append(0)
            doc['buffers'][0]['byteLength']=len(binary)
            encoded=json.dumps(doc,separators=(',',':')).encode(); encoded+=b' '*(-len(encoded)%4)
            with open(candidate,'wb') as out:
                out.write(struct.pack('<4sII',b'glTF',2,28+len(encoded)+len(binary)))
                out.write(struct.pack('<II',len(encoded),0x4e4f534a));out.write(encoded)
                out.write(struct.pack('<II',len(binary),0x004e4942));out.write(binary)
            report={'feet':{side:{'cutPlaneNormal':[0,-1],'cutPlaneOffset':.05} for side in ('Left','Right')}}
            assemble(source,candidate,report,output)
            result, data=chunks(output)
            self.assertNotIn(b'X'*4096,data)
            self.assertIn(b'graft-data',data)
            graft=result['materials'][-1]
            tex=result['textures'][graft['pbrMetallicRoughness']['baseColorTexture']['index']]
            self.assertEqual(result['images'][tex['source']]['name'],'graft')


if __name__ == '__main__':
    unittest.main()
