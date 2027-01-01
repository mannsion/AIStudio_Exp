"""Exercise saved-map normal rebasing without a GPU or diffusion model."""
import os
import subprocess
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

import run


class NormalRebakeTests(unittest.TestCase):
    def test_rebake_retains_source_and_emits_both_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'in'
            output = root / 'out'
            source.mkdir()
            output.mkdir()
            vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., .3]])
            faces = np.array([[0, 1, 2], [1, 3, 2]])
            mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB', (8, 8), (100, 80, 60)),
                normalTexture=Image.new('RGB', (8, 8), (128, 128, 255)), name='paint')
            mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]), material=material)
            mesh.export(source / 'mesh.glb', include_normals=True)
            (source / 'old-low.glb').write_bytes((source / 'mesh.glb').read_bytes())
            (source / 'old-high.glb').write_bytes((source / 'mesh.glb').read_bytes())
            Image.new('RGB', (8, 8), (128, 128, 255)).save(source / 'normal.png')
            Image.new('RGB', (8, 8), (140, 128, 254)).save(root / 'old.png')
            Image.new('RGB', (8, 8), (128, 128, 255)).save(root / 'new.png')
            captured, calls = [], []
            previous = (run.IN, run.OUT, run._bake_normal, run.result, run.say)
            run.IN, run.OUT = str(source), str(output)
            def overwrite_same_path(high, low, resolution, cage, high_normals='smooth'):
                calls.append((high, low, resolution, cage, high_normals))
                path = root / 'latest.png'
                shutil.copyfile(root / ('old.png' if len(calls) == 1 else 'new.png'), path)
                return str(path)
            run._bake_normal = overwrite_same_path
            run.result = lambda value: captured.append(value)
            run.say = lambda *args: None
            try:
                run.normal_rebake({'resolution': 256})
            finally:
                run.IN, run.OUT, run._bake_normal, run.result, run.say = previous
            self.assertEqual(len(calls), 2)
            self.assertEqual([call[4] for call in calls], ['authored', 'authored'])
            self.assertTrue(calls[0][0].endswith('old-high.glb'))
            self.assertTrue(calls[0][1].endswith('old-low.glb'))
            self.assertTrue(calls[1][0].endswith('smooth-high.glb'))
            self.assertEqual(calls[1][1], str(source / 'mesh.glb'))
            self.assertEqual((output / 'original.glb').read_bytes(), (source / 'mesh.glb').read_bytes())
            self.assertTrue(captured[0]['metrics']['normalRebake']['integrity']['sourceBinaryPrefixPreserved'])
            self.assertTrue((output / 'mesh.glb').is_file())
            self.assertTrue((output / 'mesh-neutral.glb').is_file())
            self.assertTrue((output / 'maps' / 'normal.png').is_file())
            self.assertTrue((output / 'maps' / 'normal-neutral.png').is_file())
            self.assertEqual(Image.open(output / 'normal-rebake' / 'old-base.png').getpixel((0, 0)), (140, 128, 254))
            self.assertEqual(Image.open(output / 'normal-rebake' / 'smooth-base.png').getpixel((0, 0)), (128, 128, 255))
            from skin.normal_transport import transport
            old = np.array([[[140, 128, 254]]], dtype=np.float32) / 255
            new = np.array([[[128, 128, 255]]], dtype=np.float32) / 255
            expected, _ = transport(old, new, new)
            pixel = np.asarray(Image.open(output / 'maps' / 'normal.png'))[0, 0]
            np.testing.assert_array_equal(pixel, (np.clip(expected[0, 0], 0, 1) * 255 + .5).astype(np.uint8))
            second_in, second_out = root / 'second-in', root / 'second-out'
            second_in.mkdir()
            second_out.mkdir()
            shutil.copyfile(source / 'mesh.glb', second_in / 'mesh.glb')
            shutil.copyfile(source / 'normal.png', second_in / 'normal.png')
            shutil.copyfile(output / 'normal-rebake' / 'old-base.png', second_in / 'old-base.png')
            shutil.copyfile(output / 'normal-rebake' / 'smooth-base.png', second_in / 'smooth-base.png')
            previous = (run.IN, run.OUT, run._bake_normal, run.result, run.say)
            run.IN, run.OUT = str(second_in), str(second_out)
            def no_bake(*args):
                raise AssertionError('recompose must not rebake')
            run._bake_normal = no_bake
            run.result, run.say = lambda value: None, lambda *args: None
            try:
                run.normal_recompose({'resolution': 256})
            finally:
                run.IN, run.OUT, run._bake_normal, run.result, run.say = previous
            self.assertEqual((output / 'maps' / 'normal.png').read_bytes(), (second_out / 'maps' / 'normal.png').read_bytes())
            high = output / 'normal-rebake' / 'smooth-high.glb'
            inspect = ("import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); "
                       f"bpy.ops.import_scene.gltf(filepath={str(high)!r}); "
                       "o=next(x for x in bpy.context.scene.objects if x.type=='MESH'); "
                       "assert o.data.has_custom_normals and all(p.use_smooth for p in o.data.polygons)")
            subprocess.run(['blender', '-b', '--factory-startup', '--python-exit-code', '1', '--python-expr', inspect], check=True, stdout=subprocess.DEVNULL)


if __name__ == '__main__':
    unittest.main()
