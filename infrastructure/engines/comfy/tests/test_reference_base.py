import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import trimesh
from PIL import Image

spec = importlib.util.spec_from_file_location('comfy_engine', '/engine/run.py')
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)


class ReferenceBaseTests(unittest.TestCase):
    def test_skin_only_painter_preserves_selected_uv_and_validates_coverage(self):
        from paint_mesh import parts, require_same_surface
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, out = root / 'in', root / 'out'
            source.mkdir()
            (out / 'comfy').mkdir(parents=True)
            scene = trimesh.Scene()
            for index, name in enumerate(('AIStudioSkin', 'AIStudioGarment')):
                mesh = trimesh.Trimesh(vertices=[[index * 2, 0, 0], [index * 2 + 1, 0, 0], [index * 2, 1, 0]], faces=[[0, 1, 2]], process=False)
                uv = np.array([[index * .5, 0], [index * .5 + .4, 0], [index * .5, .4]])
                mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(name=name))
                scene.add_geometry(mesh, node_name=name)
            (source / 'mesh.glb').write_bytes(scene.export(file_type='glb'))
            (out / 'comfy/mesh.glb').write_bytes(scene.export(file_type='glb'))
            Image.new('RGB', (16, 16), 'gray').save(out / 'comfy/mesh_albedo.png')
            Image.new('RGB', (16, 16), 'gray').save(out / 'comfy/mesh_orm.png')
            output = []
            with patch.object(engine, 'IN', str(source)), patch.object(engine, 'OUT', str(out)), patch.object(engine, 'Comfy') as comfy, patch.object(engine, 'result', side_effect=output.append), patch.object(engine, 'log'):
                engine.reference_base({'material': 'AIStudioSkin', 'textureSize': 16, 'expectedUvCoverage': .08})
                painter = source / 'reference_painter.glb'
                self.assertEqual(sum(len(part.faces) for part in parts(str(painter))), 1)
                self.assertEqual(require_same_surface(str(source / 'mesh.glb'), str(painter), material_name='AIStudioSkin'), 1)
                altered = parts(str(painter))[0]
                altered.visual.uv[0, 0] += .05
                altered.export(str(source / 'altered.glb'))
                with self.assertRaises(ValueError):
                    require_same_surface(str(source / 'mesh.glb'), str(source / 'altered.glb'), material_name='AIStudioSkin')
                graph = comfy.return_value.__enter__.return_value.run.call_args.args[0]
                self.assertEqual(graph['validate_uv']['inputs']['expected'], .08)
                self.assertTrue(output[-1]['metrics']['uvRasterValidated'])
                self.assertEqual(output[-1]['metrics']['material'], 'AIStudioSkin')
                with self.assertRaisesRegex(ValueError, 'no geometry'):
                    engine.reference_base({'material': 'Missing', 'expectedUvCoverage': .08})

    def test_base_survives_failed_finish_and_never_uses_high_normal_bake(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, out = root / 'in', root / 'out'
            source.mkdir()
            (out / 'comfy').mkdir(parents=True)
            mesh = trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False)
            mesh.visual = trimesh.visual.TextureVisuals(uv=np.array([[0, 0], [1, 0], [0, 1]]), material=trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new('RGB', (16, 16), 'gray')))
            mesh.export(str(out / 'comfy/mesh.glb'))
            mesh.export(str(source / 'mesh.glb'))
            Image.new('RGB', (16, 16), 'gray').save(out / 'comfy/mesh_albedo.png')
            Image.new('RGB', (16, 16), (255, 180, 0)).save(out / 'comfy/mesh_orm.png')
            output = []
            with patch.object(engine, 'IN', str(source)), patch.object(engine, 'OUT', str(out)), patch.object(engine, 'Comfy') as comfy, patch.object(engine, 'result', side_effect=output.append), patch.object(engine, 'log'):
                engine.reference_base({'textureSize': 16, 'expectedUvCoverage': 0.5})
                graph = comfy.return_value.__enter__.return_value.run.call_args.args[0]
                self.assertEqual(graph['albedo']['inputs']['prep'], ['validate_uv', 0])
                self.assertEqual(graph['mr']['inputs']['prep'], ['validate_uv', 0])
                self.assertEqual(graph['bake']['inputs']['prep'], ['validate_uv', 0])
                self.assertTrue((out / 'base/mesh.glb').exists())
                self.assertTrue((out / 'base/albedo.png').exists())
                self.assertTrue((out / 'base/orm.png').exists())
                for name in ('mesh.glb', 'albedo.png', 'orm.png'):
                    (source / name).write_bytes((out / 'base' / name).read_bytes())
                with patch.object(engine, '_bake_normal', side_effect=AssertionError('normal bake must not run')), patch.object(engine, '_bake_occlusion', side_effect=RuntimeError('synthetic finish failure')):
                    with self.assertRaisesRegex(RuntimeError, 'synthetic finish failure'):
                        engine.reference_finish({'finalSize': 16})
                self.assertTrue((out / 'base/albedo.png').exists())
                ao = out / 'ao.png'
                Image.new('RGB', (16, 16), 'white').save(ao)
                with patch.object(engine, '_bake_normal', side_effect=AssertionError('normal bake must not run')), patch.object(engine, '_bake_occlusion', return_value=str(ao)):
                    engine.reference_finish({'finalSize': 16})
                self.assertEqual(comfy.return_value.__enter__.return_value.run.call_count, 1)
                self.assertEqual(output[-1]['metrics']['normalSource'], 'flat tangent normal (no high-to-low bake)')
                self.assertTrue((out / 'mesh.glb').exists())


class UvValidationTests(unittest.TestCase):
    def test_raster_coverage_rejects_collapsed_atlas(self):
        spec = importlib.util.spec_from_file_location('aistudio_nodes', '/opt/comfyui/custom_nodes/AIStudioNodes/__init__.py')
        nodes = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nodes)
        nodes.validate_uv_coverage(.626, .624)
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            nodes.validate_uv_coverage(.002, .624)
        with self.assertRaises(ValueError):
            nodes.validate_uv_coverage(.5, 0)


if __name__ == '__main__':
    unittest.main()
