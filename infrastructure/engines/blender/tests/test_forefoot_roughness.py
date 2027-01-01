import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'toes'))
from test_forefoot_assemble import make_glb
from forefoot_assemble import assemble, chunks, accessor
from forefoot_roughness import finish


class ForefootRoughnessTest(unittest.TestCase):
    def test_material_partition_preserves_geometry_and_original_buffer(self):
        points = [(0,0,1),(.1,0,1),(0,.1,1), (.1,0,0),(.2,0,0),(.1,-.1,0),
                  (-.1,0,0),(-.2,0,0),(-.1,-.1,0)]
        candidate_points = points + [(.1,-.05,0),(.2,-.05,0),(-.1,-.05,0),(-.2,-.05,0)]
        with tempfile.TemporaryDirectory() as folder:
            source, candidate, assembled, output = [os.path.join(folder,n) for n in ('s.glb','c.glb','a.glb','o.glb')]
            make_glb(source, points, [(0, [[0,1,2],[3,4,5],[6,7,8]])])
            make_glb(candidate, candidate_points, [(0, [[0,1,2],[3,4,9],[6,7,11]]), (1, [[9,10,5],[11,12,8]])])
            report={'feet': {side:{'cutPlaneNormal':[0,-1],'cutPlaneOffset':.05} for side in ('Left','Right')}}
            assemble(source,candidate,report,assembled)
            before, raw = chunks(assembled)
            result = finish(assembled,report,output)
            after, data = chunks(output)
            self.assertEqual(data[:len(raw)],raw)
            self.assertEqual(after['materials'][0],before['materials'][0])
            self.assertEqual(result['roughness'],.8)
            self.assertTrue(all(after['accessors'][p['indices']]['count'] > 0 for p in after['meshes'][0]['primitives']))
            self.assertGreater(sum(result['bodySeamTriangles']),0)
            for primitive in after['meshes'][0]['primitives']:
                self.assertIn('POSITION',primitive['attributes'])
                self.assertIn('NORMAL',primitive['attributes'])
                self.assertIn('TEXCOORD_0',primitive['attributes'])
            original_faces=sum(len(accessor(before,raw,p['indices'],1)) for p in before['meshes'][0]['primitives'])
            output_faces=sum(len(accessor(after,data,p['indices'],1)) for p in after['meshes'][0]['primitives'])
            self.assertEqual(original_faces,output_faces)
            def triangles(doc, blob):
                result = []
                for primitive in doc['meshes'][0]['primitives']:
                    xyz = accessor(doc, blob, primitive['attributes']['POSITION'], 3)
                    uv = accessor(doc, blob, primitive['attributes']['TEXCOORD_0'], 2)
                    normal = accessor(doc, blob, primitive['attributes']['NORMAL'], 3)
                    faces = accessor(doc, blob, primitive['indices'], 1).reshape(-1, 3)
                    for face in faces:
                        result.append(tuple(sorted(tuple(np.r_[xyz[i], uv[i], normal[i]]) for i in face)))
                return sorted(result)
            self.assertEqual(triangles(before, raw), triangles(after, data))

if __name__ == '__main__':
    unittest.main()
