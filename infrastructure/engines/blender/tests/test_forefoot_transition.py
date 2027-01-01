import io
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'toes'))
from test_forefoot_assemble import make_glb
from forefoot_assemble import assemble, chunks, accessor
from forefoot_roughness import finish as roughen
from forefoot_transition import finish, transport_normals


def source_maps(path):
    doc,binary=chunks(path)
    for name,color in [('orm',(128,51,25)),('normal',(153,128,250))]:
        stream=io.BytesIO(); Image.new('RGB',(8,8),color).save(stream,format='PNG');data=stream.getvalue()
        while len(binary)%4:binary.append(0)
        offset=len(binary);binary.extend(data);doc['bufferViews'].append({'buffer':0,'byteOffset':offset,'byteLength':len(data)})
        doc.setdefault('images',[]).append({'name':name,'bufferView':len(doc['bufferViews'])-1,'mimeType':'image/png'})
        doc.setdefault('textures',[]).append({'source':len(doc['images'])-1})
    doc['materials'][0]['pbrMetallicRoughness']={'metallicRoughnessTexture':{'index':0}}
    doc['materials'][0]['normalTexture']={'index':1}
    while len(binary)%4:binary.append(0)
    doc['buffers'][0]['byteLength']=len(binary);encoded=json.dumps(doc,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%4)
    with open(path,'wb') as out:
        out.write(struct.pack('<4sII',b'glTF',2,28+len(encoded)+len(binary)));out.write(struct.pack('<II',len(encoded),0x4e4f534a));out.write(encoded);out.write(struct.pack('<II',len(binary),0x004e4942));out.write(binary)


class ForefootTransitionTest(unittest.TestCase):
    def test_rotated_mirrored_atlas_preserves_world_normal(self):
        positions=np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=float)
        normals=np.tile([0,0,1.],(3,1))
        uv0=np.array([[0,0],[1,0],[0,1]],dtype=float)
        uv1=np.array([[0,0],[0,1],[1,0]],dtype=float)
        weights=np.array([[.2,.3,.5]])
        source=np.array([[.6,.0,.8]])
        result=transport_normals(positions,normals,uv0,uv1,weights,source)
        np.testing.assert_allclose(result,[[0,.6,.8]],atol=1e-7)

    def test_local_atlas_preserves_source_and_corner_attributes(self):
        points=[(0,0,1),(.1,0,1),(0,.1,1),(.1,0,0),(.2,0,0),(.1,-.1,0),(-.1,0,0),(-.2,0,0),(-.1,-.1,0)]
        candidate_points=points+[(.1,-.05,0),(.2,-.05,0),(-.1,-.05,0),(-.2,-.05,0)]
        with tempfile.TemporaryDirectory() as folder:
            source,candidate,assembled,rough,output=[os.path.join(folder,n) for n in ('s.glb','c.glb','a.glb','r.glb','o.glb')]
            make_glb(source,points,[(0,[[0,1,2],[3,4,5],[6,7,8]])]);source_maps(source)
            make_glb(candidate,candidate_points,[(0,[[0,1,2],[3,4,9],[6,7,11]]),(1,[[9,10,5],[11,12,8]])])
            report={'feet':{s:{'cutPlaneNormal':[0,-1],'cutPlaneOffset':.05} for s in ('Left','Right')}}
            assemble(source,candidate,report,assembled);roughen(assembled,report,rough)
            before,raw=chunks(rough);metrics=finish(rough,report,output,256);after,data=chunks(output)
            self.assertEqual(data[:len(raw)],raw);self.assertEqual(after['materials'][0],before['materials'][0]);self.assertGreater(metrics['affectedAtlasPixels'],0)
            def corners(doc,blob):
                records=[]
                for p in doc['meshes'][0]['primitives']:
                    xyz=accessor(doc,blob,p['attributes']['POSITION'],3);uv=accessor(doc,blob,p['attributes']['TEXCOORD_0'],2);norm=accessor(doc,blob,p['attributes']['NORMAL'],3);faces=accessor(doc,blob,p['indices'],1).reshape(-1,3)
                    for face in faces: records.append(tuple(sorted(tuple(np.r_[xyz[i],uv[i],norm[i]]) for i in face)))
                return sorted(records)
            self.assertEqual(corners(before,raw),corners(after,data))
            transition=next(m for m in after['materials'] if m.get('name')=='foot smooth material transition')
            self.assertEqual(transition['normalTexture']['texCoord'],1);self.assertEqual(transition['pbrMetallicRoughness']['metallicRoughnessTexture']['texCoord'],1)

if __name__=='__main__':unittest.main()
