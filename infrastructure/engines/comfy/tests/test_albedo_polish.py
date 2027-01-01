"""Verify upper-body isolation and single-pass graph without generation."""
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import run
from skin.albedo_polish import read_glb, array, prepare, composite, replace_body_albedo, texture_image


def fixture(path, include_empty=False):
    binary=bytearray();views=[];accessors=[];images=[];textures=[]
    def view(data):
        while len(binary)%4:binary.append(0)
        offset=len(binary);binary.extend(data);views.append({'buffer':0,'byteOffset':offset,'byteLength':len(data)});return len(views)-1
    def add(values,dtype,kind,columns):
        a=np.asarray(values,dtype=dtype).reshape(-1,columns);v=view(a.tobytes());accessors.append({'bufferView':v,'componentType':5126 if dtype=='<f4' else 5125,'count':len(a),'type':kind});return len(accessors)-1
    points=np.array([[0,1,0],[.05,.9,0],[-.05,.9,0],[0,.1,0],[.1,0,0],[-.1,0,0],[.2,0,0],[.3,0,0],[.2,.1,0]],float)
    uv=np.array([[.05,.05],[.25,.05],[.05,.25],[.55,.55],[.75,.55],[.55,.75],[.05,.05],[.25,.05],[.05,.25]],float)
    p=add(points,'<f4','VEC3',3);n=add(np.tile([0,0,1],(len(points),1)),'<f4','VEC3',3);u=add(uv,'<f4','VEC2',2)
    fs=[add([0,1,2],'<u4','SCALAR',1),add([3,4,5],'<u4','SCALAR',1),add([6,7,8],'<u4','SCALAR',1)]
    for color in ((80,60,40),(230,40,40),(128,128,255)):
        out=io.BytesIO();Image.new('RGB',(1024,1024),color).save(out,format='PNG');images.append({'bufferView':view(out.getvalue()),'mimeType':'image/png'});textures.append({'source':len(images)-1})
    mats=[{'name':'body','pbrMetallicRoughness':{'baseColorTexture':{'index':0}},'normalTexture':{'index':2}},
          {'name':'body foot roughness','pbrMetallicRoughness':{'baseColorTexture':{'index':0}},'normalTexture':{'index':2}},
          {'name':'forefoot','pbrMetallicRoughness':{'baseColorTexture':{'index':1}}}]
    primitives=[{'attributes':{'POSITION':p,'NORMAL':n,'TEXCOORD_0':u},'indices':index,'material':i} for i,index in enumerate(fs)]
    if include_empty:
        empty=add([], '<u4', 'SCALAR', 1)
        primitives.append({'attributes':{'POSITION':p,'NORMAL':n,'TEXCOORD_0':u},'indices':empty,'material':0})
    while len(binary)%4:binary.append(0)
    doc={'asset':{'version':'2.0'},'buffers':[{'byteLength':len(binary)}],'bufferViews':views,'accessors':accessors,'images':images,'textures':textures,'materials':mats,'meshes':[{'primitives':primitives}],'nodes':[{'mesh':0}],'scenes':[{'nodes':[0]}],'scene':0}
    encoded=json.dumps(doc,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%4)
    with open(path,'wb') as out:
        out.write(struct.pack('<4sII',b'glTF',2,28+len(encoded)+len(binary)));out.write(struct.pack('<II',len(encoded),0x4e4f534a));out.write(encoded);out.write(struct.pack('<II',len(binary),0x004e4942));out.write(binary)


class AlbedoPolishTests(unittest.TestCase):
    def test_body_only_atlas_and_protected_composite(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source.glb';fixture(source,include_empty=True)
            mesh,info=prepare(str(source),str(root/'body.glb'),str(root/'old.png'),str(root/'mask.png'))
            self.assertEqual(info['bodyMaterials'],[0,1]);self.assertEqual(info['bodyPrimitives'],2);self.assertEqual(info['emptyBodyPrimitivesSkipped'],1);self.assertEqual(info['selectedFaces'],1)
            self.assertEqual(len(mesh.faces),2)
            mask=np.asarray(Image.open(root/'mask.png'));self.assertGreater(mask[100,100],0);self.assertEqual(mask[650,650],0)
            Image.new('RGB',(1024,1024),(200,180,160)).save(root/'paint.png')
            stats=composite(str(root/'old.png'),str(root/'paint.png'),str(root/'mask.png'),str(root/'new.png'))
            self.assertGreater(stats['changedPixels'],0);self.assertEqual(stats['unmaskedPixelsChanged'],0)
            integrity=replace_body_albedo(str(source),str(root/'new.png'),str(root/'result.glb'),info['bodyImageIndices'])
            self.assertTrue(integrity['otherReferencedImagesBytePreserved'])
            old,ob=read_glb(str(source));new,nb=read_glb(str(root/'result.glb'))
            for before,after in zip(old['meshes'][0]['primitives'],new['meshes'][0]['primitives']):
                for attr,columns in [('POSITION',3),('NORMAL',3),('TEXCOORD_0',2)]:
                    np.testing.assert_array_equal(array(old,ob,before['attributes'][attr],columns),array(new,nb,after['attributes'][attr],columns))
                np.testing.assert_array_equal(array(old,ob,before['indices'],1),array(new,nb,after['indices'],1))
            _,oldfoot=texture_image(old,ob,old['materials'][2]);_,newfoot=texture_image(new,nb,new['materials'][2]);self.assertEqual(oldfoot,newfoot)
            def embedded(doc,blob,material,key):
                tex=doc['textures'][material[key]['index']]; image=doc['images'][tex['source']]; view=doc['bufferViews'][image['bufferView']]; start=view.get('byteOffset',0); return bytes(blob[start:start+view['byteLength']])
            self.assertEqual(embedded(old,ob,old['materials'][0],'normalTexture'),embedded(new,nb,new['materials'][0],'normalTexture'))
            _,body0=texture_image(new,nb,new['materials'][0]);_,body1=texture_image(new,nb,new['materials'][1]);self.assertEqual(body0,body1)
            self.assertNotEqual(body0,texture_image(old,ob,old['materials'][0])[1])

    def test_low_frequency_correction_does_not_bleed_across_classes(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            original=np.full((1024,1024,3),20,dtype=np.uint8)
            checker=(np.indices((200,200)).sum(axis=0)%2)*40+160
            original[100:300,100:300]=checker[...,None]
            painted=original.copy();painted[100:300,100:300]=np.clip(checker[...,None]+10,0,255)
            mask=np.zeros((1024,1024),dtype=np.uint8);mask[100:300,100:500]=255
            Image.fromarray(original).save(root/'original.png');Image.fromarray(painted).save(root/'painted.png');Image.fromarray(mask).save(root/'mask.png')
            result=composite(str(root/'original.png'),str(root/'painted.png'),str(root/'mask.png'),str(root/'out.png'))
            out=np.asarray(Image.open(root/'out.png'))
            np.testing.assert_array_equal(out[100:300,300:500],original[100:300,300:500])
            self.assertEqual(int(out[150,150,0])-int(out[150,151,0]),int(original[150,150,0])-int(original[150,151,0]))
            self.assertEqual(result['unmaskedPixelsChanged'],0);self.assertGreater(result['changedPixels'],0)

    def test_initializer_renders_current_atlas(self):
        import importlib.util
        import types
        from unittest.mock import patch
        plugin_path=os.environ.get('AISTUDIO_NODES','/opt/comfyui/custom_nodes/AIStudioNodes/__init__.py')
        spec=importlib.util.spec_from_file_location('tested_atlas_node',plugin_path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        observed={}
        class Baker:
            def __init__(self,prep,size):observed['prep']=prep;observed['size']=size
            def render_views(self,paint,confidence,resolution,rig):
                observed['paint']=paint.copy();observed['resolution']=resolution
                return np.broadcast_to(paint.mean(axis=(0,1)),(6,2,2,3)).copy(),None,None
            def release(self):observed['released']=True
        fake=types.SimpleNamespace(bake_core=types.SimpleNamespace(Baker=Baker))
        node=type('UltraNode',(),{});node.__module__='fake_ultratex'
        with tempfile.TemporaryDirectory() as folder:
            texture=os.path.join(folder,'current.png');Image.new('RGB',(4,4),(80,120,160)).save(texture)
            with patch.dict(sys.modules,{'nodes':types.SimpleNamespace(NODE_CLASS_MAPPINGS={'UltraTexRenderViews':node}),'fake_ultratex':fake}):
                views,=module.AIStudioAtlasInit().render('prep',texture,1024)
            np.testing.assert_allclose(views[0,0,0].numpy(),np.array([80,120,160])/255,atol=1e-6)
            self.assertEqual((observed['prep'],observed['size'],observed['resolution']),('prep',2048,1024));self.assertTrue(observed['released'])

    def test_fixed_single_sampler_graph(self):
        graph=run._albedo_polish_graph(42)
        samplers=[node for node in graph.values() if node['class_type']=='UltraTexSampler']
        self.assertEqual(len(samplers),1);inputs=samplers[0]['inputs']
        self.assertEqual((inputs['resolution'],inputs['steps'],inputs['denoise'],inputs['seed']),(1024,8,.2,42))
        self.assertEqual(inputs['init_views'],['polish_init',0])
        self.assertNotIn('metallic_roughness_views',graph['bake']['inputs'])
        self.assertEqual(graph['prep']['inputs']['trimesh'],['smooth_mesh',0])

if __name__=='__main__':unittest.main()
