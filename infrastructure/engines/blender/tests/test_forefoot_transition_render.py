"""Render a rotated/mirrored UV1 normal map after GLB export and reimport."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image
import numpy as np


class TransitionRenderTest(unittest.TestCase):
    def test_uv_transport_and_neutral_render_after_glb_reimport(self):
        with tempfile.TemporaryDirectory() as folder:
            program = Path(folder) / 'scene.py'
            program.write_text(r'''
import bpy, math, numpy as np, os, sys
sys.path.insert(0, '/engine/tools/toes')
from forefoot_transition import transport_normals
out = sys.argv[sys.argv.index('--') + 1]
size=16
axis=(np.arange(size)+.5)/size
xx,yy=np.meshgrid(axis,axis)
x=(xx-.5)*.55;y=(yy-.5)*.45;z=np.sqrt(1-x*x-y*y)
source=np.stack((x,y,z),axis=-1)
pos=np.array([[0,0,0],[1,0,0],[0,1,0]],float);normals=np.tile([0,0,1.],(3,1));uv0=np.array([[0,0],[1,0],[0,1]],float);uv1=np.array([[0,0],[0,1],[1,0]],float)
swapped=np.transpose(source,(1,0,2)); weights=np.broadcast_to(np.array([.3,.3,.4]),(size,size,3));target=transport_normals(pos,normals,uv0,uv1,weights,swapped)
neutral=np.broadcast_to(np.array([0.,0.,1.]),(size,size,3))
for label,data,use_uv1 in [('source',source,False),('transported',target,True),('neutral0',neutral,False),('neutral1',neutral,True)]:
 bpy.ops.wm.read_factory_settings(use_empty=True)
 mesh=bpy.data.meshes.new('triangle');mesh.from_pydata(pos.tolist(),[],[(0,1,2)]);mesh.update();mesh.shade_smooth()
 a=mesh.uv_layers.new(name='UV0');b=mesh.uv_layers.new(name='UV1')
 for i in range(3):a.data[i].uv=uv0[i];b.data[i].uv=uv1[i]
 obj=bpy.data.objects.new('triangle',mesh);bpy.context.scene.collection.objects.link(obj)
 material=bpy.data.materials.new('test');material.use_nodes=True;tree=material.node_tree;shader=tree.nodes.get('Principled BSDF');shader.inputs['Roughness'].default_value=.8
 tex=tree.nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.new('normals',width=size,height=size,alpha=True);tex.image.colorspace_settings.name='Non-Color';rgba=np.concatenate(((data+1)/2,np.ones((size,size,1))),axis=-1).astype('f4');tex.image.pixels.foreach_set(rgba.ravel());tex.image.pack();uvnode=tree.nodes.new('ShaderNodeUVMap');uvnode.uv_map='UV1' if use_uv1 else 'UV0';tree.links.new(uvnode.outputs['UV'],tex.inputs['Vector']);nm=tree.nodes.new('ShaderNodeNormalMap');nm.uv_map='UV1' if use_uv1 else 'UV0';tree.links.new(tex.outputs['Color'],nm.inputs['Color']);tree.links.new(nm.outputs['Normal'],shader.inputs['Normal']);mesh.materials.append(material)
 obj.select_set(True);bpy.context.view_layer.objects.active=obj;bpy.ops.export_scene.gltf(filepath=os.path.join(out,label+'.glb'),use_selection=True)
 bpy.ops.wm.read_factory_settings(use_empty=True);bpy.ops.import_scene.gltf(filepath=os.path.join(out,label+'.glb'))
 scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.samples=32;scene.cycles.seed=17;scene.render.resolution_x=scene.render.resolution_y=128;scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG';scene.view_settings.view_transform='Standard';world=bpy.data.worlds.new('world');world.use_nodes=True;world.node_tree.nodes['Background'].inputs[1].default_value=.05;scene.world=world
 lamp=bpy.data.objects.new('sun',bpy.data.lights.new('sun','SUN'));lamp.data.energy=3;lamp.rotation_euler=(math.radians(30),math.radians(25),0);scene.collection.objects.link(lamp)
 cam=bpy.data.objects.new('camera',bpy.data.cameras.new('camera'));cam.data.type='ORTHO';cam.data.ortho_scale=1.3;cam.location=(.5,.5,3);scene.collection.objects.link(cam);scene.camera=cam
 scene.render.filepath=os.path.join(out,label+'.png');bpy.ops.render.render(write_still=True)
''')
            subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','-P',str(program),'--',folder],check=True,stdout=subprocess.DEVNULL)
            images={name:np.asarray(Image.open(Path(folder)/(name+'.png')).convert('RGB'),dtype=np.int16) for name in ('source','transported','neutral0','neutral1')}
            # Interior triangle avoids rasterization/edge coverage differences.
            yy,xx=np.mgrid[30:95,30:95]; mask=(xx+yy)<115
            self.assertGreater(float(np.mean(np.abs(images['source'][30:95,30:95]-images['neutral0'][30:95,30:95])[mask])),1.0)
            for a,b in (('source','transported'),('neutral0','neutral1')):
                difference=np.abs(images[a][30:95,30:95]-images[b][30:95,30:95])[mask]
                self.assertLess(float(np.mean(difference)),3.0,(a,b,float(np.mean(difference))))
                self.assertLess(float(np.percentile(difference,99)),15.0,(a,b,float(np.percentile(difference,99))))

if __name__=='__main__':unittest.main()
