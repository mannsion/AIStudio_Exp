"""Verify local welded-foot fairing against disconnected nested shells."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools', 'toes'))
from forefoot_assemble import chunks, accessor


class ForefootFairTest(unittest.TestCase):
    def test_welded_outer_only_and_buffer_preservation(self):
        script=Path(os.environ.get('FOREFOOT_FAIR_SCRIPT',Path(__file__).resolve().parents[1]/'tools'/'toes'/'forefoot_fair.py'))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder); mesh=path/'source.glb'
            program='''
import bpy,math
bpy.ops.wm.read_factory_settings(use_empty=True)
verts=[]; faces=[]; material=[]
# Disconnected upper body supplies the height but is never a smoothing target.
verts.extend([(-.1,0,.2),(.1,0,.2),(0,0,1)])
faces.append((0,1,2));material.append(0)
for side in (-1,1):
 for inner in (False,True):
  start=len(verts);rad=.022 if inner else .030
  for row,y in enumerate((-.09,-.06,-.04,-.02,0)):
   for j in range(12):
    theta=2*math.pi*j/12; bulge=1.07 if (row==2 and not inner) else 1
    verts.append((side*.12+rad*bulge*math.cos(theta),y,.04+rad*bulge*math.sin(theta)))
  for row in range(4):
   for j in range(12):
    a=start+row*12+j;b=start+row*12+(j+1)%12;c=start+(row+1)*12+(j+1)%12;d=start+(row+1)*12+j
    faces.extend([(a,b,c),(a,c,d)]);material.extend([int(not inner and row<2)]*2)
mesh=bpy.data.meshes.new('synthetic');mesh.from_pydata(verts,[],faces);mesh.update();mesh.shade_smooth();mesh.uv_layers.new()
for polygon,index in zip(mesh.polygons,material):polygon.material_index=index
mesh.materials.append(bpy.data.materials.new('person'));mesh.materials.append(bpy.data.materials.new('forefoot source paint foot roughness'))
obj=bpy.data.objects.new('synthetic',mesh);bpy.context.scene.collection.objects.link(obj);obj.select_set(True);bpy.context.view_layer.objects.active=obj
bpy.ops.export_scene.gltf(filepath=PATH,export_format='GLB',use_selection=True)
'''.replace('PATH',repr(str(mesh)))
            subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','--python-expr',program],check=True,stdout=subprocess.DEVNULL)
            fit={'feet':{side:{'cutPlaneNormal':[0,-1],'cutPlaneOffset':.04} for side in ('Left','Right')}}
            (path/'fit.json').write_text(json.dumps(fit));(path/'args.json').write_text(json.dumps({'mesh':str(mesh),'report':str(path/'fit.json'),'out':folder}))
            subprocess.run(['blender','-b','--factory-startup','--python-exit-code','1','-P',str(script),'--',str(path/'args.json')],check=True,stdout=subprocess.DEVNULL)
            info=json.loads((path/'forefoot-fair.json').read_text());self.assertGreater(info['movedWeldedVertices'],0);self.assertEqual(info['newStrictCrossings'],0);self.assertEqual(info['collapsedFaces'],0)
            original,ob=chunks(str(mesh));result,rb=chunks(str(path/'mesh.glb'))
            self.assertEqual(original['materials'],result['materials']);self.assertEqual(len(original['meshes'][0]['primitives']),len(result['meshes'][0]['primitives']))
            for a,b in zip(original['meshes'][0]['primitives'],result['meshes'][0]['primitives']):
                np.testing.assert_array_equal(accessor(original,ob,a['indices'],1),accessor(result,rb,b['indices'],1))
                np.testing.assert_array_equal(accessor(original,ob,a['attributes']['TEXCOORD_0'],2),accessor(result,rb,b['attributes']['TEXCOORD_0'],2))
                old=accessor(original,ob,a['attributes']['POSITION'],3);new=accessor(result,rb,b['attributes']['POSITION'],3)
                # glTF Y is Blender Z; detached body and the inner tube remain fixed.
                high=old[:,1]>.15
                np.testing.assert_array_equal(old[high],new[high])
                outside=(np.abs(old[:,2]-.04)>.013) | high
                np.testing.assert_array_equal(old[outside],new[outside])
                original_normal=accessor(original,ob,a['attributes']['NORMAL'],3)
                result_normal=accessor(result,rb,b['attributes']['NORMAL'],3)
                np.testing.assert_array_equal(original_normal[outside],result_normal[outside])
                for sign in (-1,1):
                    radial=((old[:,0]-sign*.12)/.022)**2+((old[:,1]-.04)/.022)**2
                    inner=np.abs(radial-1)<1e-3
                    np.testing.assert_array_equal(old[inner],new[inner])
                    np.testing.assert_array_equal(original_normal[inner],result_normal[inner])
                self.assertLessEqual(float(np.linalg.norm(new-old,axis=1).max()),.00051)

if __name__=='__main__':unittest.main()
