import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from image_to_3dlab import photo_paint as pp
from paint_mesh import one_material, require_same_surface

spec = importlib.util.spec_from_file_location('pixel_engine', '/engine/run.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


class MaterialTransferTests(unittest.TestCase):
    def test_two_primitives_keep_surface_and_original_binary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'in').mkdir()
            (root / 'out').mkdir()
            scene = trimesh.Scene()
            for index in range(2):
                vertices = np.array([[index * 2, 0, 0], [index * 2 + 1, 0, 0], [index * 2, 1, 0]], dtype=float)
                mesh = trimesh.Trimesh(vertices=vertices, faces=[[0, 1, 2]], process=False)
                mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [.4, 0], [0, .4]]) + [index * .5, 0], material=trimesh.visual.material.PBRMaterial())
                scene.add_geometry(mesh)
            scene.export(str(root / 'in/original.glb'))
            material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB', (16, 16), 'gray'))
            one_material(str(root / 'in/original.glb'), material).export(str(root / 'in/painter.glb'))
            for name, color in [('albedo', (120, 100, 90)), ('normal', (128, 128, 255)), ('orm', (255, 180, 0))]:
                Image.new('RGB', (16, 16), color).save(root / f'in/{name}.png')
            old_in, old_out, old_result = engine.IN, engine.OUT, engine.result
            captured = []
            try:
                engine.IN, engine.OUT, engine.result = str(root / 'in'), str(root / 'out'), captured.append
                engine.apply_pbr({})
                before, old_binary = pp._split_glb((root / 'in/original.glb').read_bytes())
                after, new_binary = pp._split_glb((root / 'out/mesh.glb').read_bytes())
                self.assertEqual(new_binary[:len(old_binary)], old_binary)
                self.assertEqual(before.get('skins'), after.get('skins'))
                self.assertEqual(require_same_surface(str(root / 'in/original.glb'), str(root / 'out/mesh.glb')), 2)
                self.assertEqual(captured[0]['metrics']['primitives'], 2)
                material_index = len(after['materials']) - 1
                material = after['materials'][material_index]
                self.assertEqual(material['pbrMetallicRoughness']['baseColorFactor'], [1, 1, 1, 1])
                self.assertTrue(all(primitive['material'] == material_index for mesh in after['meshes'] for primitive in mesh['primitives']))
                def candidate():
                    return one_material(str(root / 'in/original.glb'), trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB', (16, 16), 'gray')))
                small = candidate()
                small.vertices[0, 0] += 1e-7
                small.export(str(root / 'in/painter.glb'))
                self.assertEqual(require_same_surface(str(root / 'in/original.glb'), str(root / 'in/painter.glb')), 2)
                deformed = candidate()
                deformed.vertices[0, 0] += .01
                deformed.export(str(root / 'in/painter.glb'))
                with self.assertRaises(ValueError):
                    engine.apply_pbr({})
                reversed_face = candidate()
                reversed_face.faces[0] = reversed_face.faces[0][[0, 2, 1]]
                reversed_face.export(str(root / 'in/painter.glb'))
                with self.assertRaises(ValueError):
                    engine.apply_pbr({})
                duplicated = candidate()
                duplicated.faces[1] = duplicated.faces[0]
                duplicated.export(str(root / 'in/painter.glb'))
                with self.assertRaises(ValueError):
                    engine.apply_pbr({})
                changed = candidate()
                changed.visual.uv[0, 0] += .01
                changed.export(str(root / 'in/painter.glb'))
                with self.assertRaises(ValueError):
                    engine.apply_pbr({})
                (root / 'in/normal.png').unlink()
                with self.assertRaises(ValueError):
                    engine.apply_pbr({})
            finally:
                engine.IN, engine.OUT, engine.result = old_in, old_out, old_result


class SkinOnlyTransferTests(unittest.TestCase):
    def test_only_named_skin_material_changes_and_geometry_bytes_remain(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'in').mkdir()
            (root / 'out').mkdir()
            scene = trimesh.Scene()
            for index, name in enumerate(('AIStudioSkin', 'AIStudioUnderwear')):
                mesh = trimesh.Trimesh(vertices=[[index * 2, 0, 0], [index * 2 + 1, 0, 0], [index * 2, 1, 0]], faces=[[0, 1, 2]], process=False)
                material = trimesh.visual.material.PBRMaterial(name=name, baseColorTexture=Image.new('RGB', (8, 8), (100 + index * 30, 80, 60)), roughnessFactor=.4, metallicFactor=.7)
                mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [1, 0], [0, 1]]), material=material)
                scene.add_geometry(mesh)
            scene.export(str(root / 'in/original.glb'))
            original, binary = pp._split_glb((root / 'in/original.glb').read_bytes())
            skin = next(item for item in original['materials'] if item.get('name') == 'AIStudioSkin')
            skin['occlusionTexture'] = dict(skin['pbrMetallicRoughness']['baseColorTexture'])
            (root / 'in/original.glb').write_bytes(pp._join_glb(original, binary))
            Image.new('RGB', (8, 8), (120, 100, 90)).save(root / 'in/skin.png')
            Image.new('RGB', (8, 8), (128, 128, 255)).save(root / 'in/normal.png')
            Image.new('RGB', (8, 8), (255, 102, 0)).save(root / 'in/orm.png')
            old_in, old_out, old_result = engine.IN, engine.OUT, engine.result
            try:
                engine.IN, engine.OUT, engine.result = str(root / 'in'), str(root / 'out'), lambda _: None
                engine.apply_skin({})
                before, old_binary = pp._split_glb((root / 'in/original.glb').read_bytes())
                after, new_binary = pp._split_glb((root / 'out/mesh.glb').read_bytes())
                self.assertEqual(new_binary[:len(old_binary)], old_binary)
                self.assertEqual(before['meshes'], after['meshes'])
                self.assertEqual(before.get('skins'), after.get('skins'))
                old_cloth = next(item for item in before['materials'] if item.get('name') == 'AIStudioUnderwear')
                new_cloth = next(item for item in after['materials'] if item.get('name') == 'AIStudioUnderwear')
                self.assertEqual(old_cloth, new_cloth)
                old_skin = next(item for item in before['materials'] if item.get('name') == 'AIStudioSkin')
                new_skin = next(item for item in after['materials'] if item.get('name') == 'AIStudioSkin')
                self.assertEqual(old_skin['occlusionTexture'], new_skin['occlusionTexture'])
                self.assertEqual(new_skin['pbrMetallicRoughness']['roughnessFactor'], 1.)
                self.assertEqual(new_skin['pbrMetallicRoughness']['metallicFactor'], 0.)
                effective_before = old_skin['pbrMetallicRoughness']['roughnessFactor']
                effective_after = new_skin['pbrMetallicRoughness']['roughnessFactor'] * Image.open(root / 'in/orm.png').getpixel((0, 0))[1] / 255
                self.assertAlmostEqual(effective_before, effective_after, places=6)
                (root / 'in/normal.png').unlink()
                (root / 'in/orm.png').unlink()
                engine.apply_skin({})
                color_only, _ = pp._split_glb((root / 'out/mesh.glb').read_bytes())
                color_skin = next(item for item in color_only['materials'] if item.get('name') == 'AIStudioSkin')
                self.assertEqual(color_skin['pbrMetallicRoughness']['roughnessFactor'], old_skin['pbrMetallicRoughness']['roughnessFactor'])
                self.assertEqual(color_skin['pbrMetallicRoughness']['metallicFactor'], old_skin['pbrMetallicRoughness']['metallicFactor'])
                with self.assertRaises(ValueError):
                    engine.apply_skin({'material': 'missing'})
            finally:
                engine.IN, engine.OUT, engine.result = old_in, old_out, old_result


if __name__ == '__main__':
    unittest.main()
