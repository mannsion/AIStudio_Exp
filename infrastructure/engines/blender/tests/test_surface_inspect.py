"""Exercise matched-camera PBR, normal-free and albedo inspection modes."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageChops


class SurfaceInspectionTests(unittest.TestCase):
    def test_same_camera_modes_and_normal_toggle(self):
        script = Path(os.environ.get('SURFACE_INSPECT_SCRIPT', Path(__file__).resolve().parents[1] / 'tools' / 'surface_inspect.py'))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            mesh = path / 'fixture.glb'
            make = '''
import bpy
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete(use_global=False)
mat=bpy.data.materials.new('paint')
mat.use_nodes=True
nodes=mat.node_tree.nodes
links=mat.node_tree.links
shader=nodes.get('Principled BSDF')
color=nodes.new('ShaderNodeTexImage')
color.image=bpy.data.images.new('color',width=8,height=8)
color.image.generated_color=(.7,.4,.2,1)
color.image.pack()
links.new(color.outputs['Color'],shader.inputs['Base Color'])
tex=nodes.new('ShaderNodeTexImage')
tex.image=bpy.data.images.new('normal',width=8,height=8)
tex.image.generated_color=(.9,.5,.8,1)
tex.image.pack()
normal=nodes.new('ShaderNodeNormalMap')
links.new(tex.outputs['Color'],normal.inputs['Color'])
links.new(normal.outputs['Normal'],shader.inputs['Normal'])
for loc, scale in (((0,0,.65),(.3,.15,.7)), ((.12,-.04,.04),(.08,.18,.08)), ((-.12,-.04,.04),(.08,.18,.08))):
 bpy.ops.mesh.primitive_uv_sphere_add(segments=16,ring_count=8,location=loc)
 o=bpy.context.object
 o.scale=scale
 bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 o.data.materials.append(mat)
bpy.ops.object.select_all(action='SELECT')
bpy.context.view_layer.objects.active=bpy.context.selected_objects[0]
bpy.ops.object.join()
bpy.ops.export_scene.gltf(filepath=PATH,export_format='GLB')
'''.replace('PATH', repr(str(mesh)))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '--python-expr', make], check=True, stdout=subprocess.DEVNULL)
            job = path / 'job.json'
            job.write_text(json.dumps({'mesh': str(mesh), 'out': folder, 'size': 128, 'samples': 1}))
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(script), '--', str(job)], check=True, stdout=subprocess.DEVNULL)
            info = json.loads((path / 'surface-inspection.json').read_text())
            self.assertGreater(info['normalInputLinks'], 0)
            self.assertEqual(len(info['files']), 7)
            self.assertEqual(len(info['modes']), 7)
            self.assertEqual(info['fileModes']['surfaceFootLeft'], ['pbr', 'normalOff', 'albedoOnly', 'metallicZero', 'roughnessHigh', 'smoothNormalOff', 'smoothClay'])
            self.assertEqual(len(info['files']['surfaceFootLeft']), 7)
            images = info['files']['surfaceChest']
            self.assertEqual(len(images), 5)
            with Image.open(images[0]) as pbr, Image.open(images[1]) as no_normal:
                self.assertIsNotNone(ImageChops.difference(pbr.convert('RGB'), no_normal.convert('RGB')).getbbox())
            self.assertTrue(mesh.exists())


if __name__ == '__main__':
    unittest.main()
