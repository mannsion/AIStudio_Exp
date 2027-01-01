"""CPU Blender checks for native garment surface and UV utilities."""
import sys
import tempfile
import unittest
from pathlib import Path

import bpy

sys.path.insert(0, '/engine/tools')
from anatomy.garment_surface import barycentric, body_surface_and_weights, garment_uv_metrics, repair_solid_garment_uv
from anatomy.hem_reference import capture, resolve


class GarmentSurfaceTests(unittest.TestCase):
    def test_final_resolution_repairs_small_fold(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = bpy.data.meshes.new('garment')
        mesh.from_pydata([(0, 0, 0), (.01, 0, 0), (0, 1, 0), (1, 1, 0)], [], [(0, 1, 2), (2, 3, 0)])
        garment = bpy.data.objects.new('garment', mesh)
        bpy.context.scene.collection.objects.link(garment)
        layer = mesh.uv_layers.new()
        uv = [(0.5507262349, 0.1732683778), (0.5505964756, 0.1731124520),
              (0.5432020426, 0.1586619020), (0.5410733223, 0.1738448739)]
        for loop in mesh.loops:
            layer.data[loop.index].uv = uv[loop.vertex_index]
        self.assertEqual(garment_uv_metrics(garment, 512)['overlapPixels'], 0)
        self.assertEqual(garment_uv_metrics(garment, 2048)['overlapPixels'], 2)
        before = [tuple(v.co) for v in mesh.vertices]
        result = repair_solid_garment_uv(garment, resolution=2048)
        self.assertTrue(result['repacked'])
        self.assertEqual(result['previousOverlapPixels'], 2)
        self.assertEqual(result['overlapPixels'], 0)
        self.assertEqual(before, [tuple(v.co) for v in mesh.vertices])
        self.assertEqual(capture(garment, [(0, 1)], {0, 1}), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'garment.glb')
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_extras=True)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=path, merge_vertices=True)
            imported = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH')
            self.assertEqual(len(resolve(imported, imported.data)), 1)

    def test_repack_repairs_only_garment_uv(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        body = bpy.context.object
        body_uv = [tuple(loop.uv) for loop in body.data.uv_layers.active.data]
        bpy.ops.mesh.primitive_cube_add(location=(3, 0, 0))
        garment = bpy.context.object
        for loop in garment.data.uv_layers.active.data:
            loop.uv = (0, 0)
        result = repair_solid_garment_uv(garment)
        self.assertTrue(result['repacked'])
        self.assertGreater(result['previousDegenerate'], 0)
        self.assertEqual(result['degenerate'], 0)
        self.assertEqual(result['overlapPixels'], 0)
        self.assertEqual([tuple(loop.uv) for loop in body.data.uv_layers.active.data], body_uv)

    def test_evaluated_surface_keeps_body_weights_and_barycentrics(self):
        import numpy as np
        bpy.ops.wm.read_factory_settings(use_empty=True)
        armature = bpy.data.armatures.new('rig')
        rig = bpy.data.objects.new('rig', armature)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bone = armature.edit_bones.new('mixamorig:Hips')
        bone.head, bone.tail = (0, 0, 0), (0, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        def plane(name, z):
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata([(-1, -1, z), (1, -1, z), (1, 1, z), (-1, 1, z)], [], [(0, 1, 2), (0, 2, 3)])
            obj = bpy.data.objects.new(name, mesh)
            bpy.context.scene.collection.objects.link(obj)
            return obj
        body = plane('body', 0)
        group = body.vertex_groups.new(name='mixamorig:Hips')
        group.add([0, 1, 2, 3], 1., 'REPLACE')
        surface, points, faces, weights = body_surface_and_weights(body, rig)
        self.assertEqual(len(points), 4)
        self.assertEqual(len(faces), 2)
        self.assertTrue(all(row == {'mixamorig:Hips': 1.} for row in weights))
        self.assertIsNotNone(surface.find_nearest((0, 0, .1))[0])
        np.testing.assert_allclose(barycentric(np.array([.25, .25, 0.]), np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])), [.5, .25, .25])


if __name__ == '__main__':
    unittest.main(argv=[__file__])
