"""Safe source-token reconnection and glTF roundtrip."""
import sys
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'tools' / 'anatomy'), str(Path(__file__).resolve().parents[2] / 'common')]
from source_topology import is_smooth_source, restore
from gltf_import import import_connected


class SourceTopologyTests(unittest.TestCase):
    def test_articulated_seam_survives_export(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        rig_data = bpy.data.armatures.new('rig')
        rig = bpy.data.objects.new('rig', rig_data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for name, x in (('left', 0), ('right', 1)):
            bone = rig_data.edit_bones.new(name)
            bone.head, bone.tail = (x, 0, 0), (x, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        mesh = bpy.data.meshes.new('body')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, .3), (0, 0, 0), (0, 0, 1), (1, 0, 0)], [], [(0, 1, 2), (3, 4, 5)])
        obj = bpy.data.objects.new('body', mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.parent = rig
        for face in mesh.polygons:
            face.use_smooth = True
        material = bpy.data.materials.new('skin')
        mesh.materials.append(material)
        uv = mesh.uv_layers.new()
        for loop in mesh.loops:
            uv.data[loop.index].uv = (loop.index / 8, .25)
        for name, weight in (('left', .35), ('right', .65)):
            obj.vertex_groups.new(name=name).add(list(range(6)), weight, 'REPLACE')
        obj.modifiers.new('skin', 'ARMATURE').object = rig
        for frame, left, right in ((1, 0, 0), (7, .4, -.3), (13, -.5, .7)):
            for name, angle in (('left', left), ('right', right)):
                bone = rig.pose.bones[name]
                bone.rotation_mode = 'XYZ'
                bone.rotation_euler = (0, angle, 0)
                bone.keyframe_insert('rotation_euler', frame=frame)
        mapped = [(None, None, None, ('source', i)) for i in (0, 1, 2, 0, 3, 1)]

        def sample(body):
            result = {}
            for frame in (1, 7, 13):
                bpy.context.scene.frame_set(frame)
                evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
                posed = evaluated.to_mesh()
                result[frame] = {tuple(round(float(v), 5) for v in body.data.uv_layers.active.data[loop.index].uv):
                                 tuple(body.matrix_world @ posed.vertices[loop.vertex_index].co)
                                 for loop in body.data.loops}
                evaluated.to_mesh_clear()
            return result

        before = sample(obj)
        self.assertGreater(max(np.linalg.norm(np.subtract(before[1][key], before[13][key])) for key in before[1]), .01)
        self.assertEqual(restore(obj, mapped, {'source': True}, 1e-6), 2)
        after = sample(obj)
        for frame in before:
            self.assertEqual(set(before[frame]), set(after[frame]))
            for key in before[frame]:
                np.testing.assert_allclose(before[frame][key], after[frame][key], atol=1e-6)
        self.assertEqual([face.material_index for face in mesh.polygons], [0, 0])
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'animated.glb')
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_animations=True)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            import_connected(path, required=True)
            imported = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
            self.assertEqual(len(imported.data.vertices), 4)
            self.assertTrue(all(face.material_index == 0 for face in imported.data.polygons))
            roundtrip = sample(imported)
            for frame in before:
                self.assertEqual(set(before[frame]), set(roundtrip[frame]))
                for key in before[frame]:
                    np.testing.assert_allclose(before[frame][key], roundtrip[frame][key], atol=2e-5)

    def test_restore_and_roundtrip(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = bpy.data.meshes.new('skin')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0), (0, 0, 1), (1, 0, 0)], [], [(0, 1, 2), (3, 4, 5)])
        obj = bpy.data.objects.new('skin', mesh)
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        for face in mesh.polygons:
            face.use_smooth = True
        mesh.materials.append(bpy.data.materials.new('one'))
        mesh.materials.append(bpy.data.materials.new('two'))
        mesh.polygons[1].material_index = 1
        layer = mesh.uv_layers.new()
        for loop in mesh.loops:
            layer.data[loop.index].uv = (loop.index / 7, .25)
        obj.vertex_groups.new(name='joint').add(list(range(6)), 1, 'REPLACE')
        mapped = [(None, None, None, ('source', i)) for i in (0, 1, 2, 0, 3, 1)]
        uv = [tuple(x.uv) for x in layer.data]
        positions = [tuple(mesh.vertices[l.vertex_index].co) for l in mesh.loops]
        mesh.normals_split_custom_set([(0, 0, 1)] * 3 + [(0, 1, 0)] * 3)
        self.assertEqual(restore(obj, mapped, {'source': True}, 1e-6), 2)
        self.assertEqual(len(mesh.vertices), 4)
        self.assertEqual(uv, [tuple(x.uv) for x in mesh.uv_layers.active.data])
        self.assertEqual(positions, [tuple(mesh.vertices[l.vertex_index].co) for l in mesh.loops])
        self.assertEqual([face.material_index for face in mesh.polygons], [0, 1])
        self.assertTrue(all(abs(v.groups[0].weight - 1) < 1e-7 for v in mesh.vertices))
        for angle in (0, .3, -.7):
            rotation = Matrix.Rotation(angle, 4, 'X')
            actual = [rotation @ mesh.vertices[l.vertex_index].co for l in mesh.loops]
            expected = [rotation @ __import__('mathutils').Vector(p) for p in positions]
            np.testing.assert_allclose(actual, expected, atol=1e-7)
        self.assertFalse(mesh.has_custom_normals)
        mesh.polygons[1].material_index = 0
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'fixture.glb')
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB')
            bpy.ops.wm.read_factory_settings(use_empty=True)
            import_connected(path, required=True)
            imported = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
            self.assertEqual(len(imported.data.vertices), 4)
            self.assertEqual(uv, [tuple(x.uv) for x in imported.data.uv_layers.active.data])

    def test_hard_and_custom_sources_are_ineligible(self):
        mesh = bpy.data.meshes.new('hard')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
        self.assertFalse(is_smooth_source(mesh))
        mesh.polygons[0].use_smooth = True
        self.assertTrue(is_smooth_source(mesh))
        mesh.normals_split_custom_set([(0, 0, 1)] * 3)
        self.assertFalse(is_smooth_source(mesh))
        obj = bpy.data.objects.new('hard', mesh)
        before = [tuple(n.vector) for n in mesh.corner_normals]
        mapped = [(None, None, None, ('hard', i)) for i in range(3)]
        self.assertEqual(restore(obj, mapped, {'hard': False}, 1e-6), 0)
        self.assertEqual(before, [tuple(n.vector) for n in mesh.corner_normals])


if __name__ == '__main__':
    unittest.main(argv=[__file__])
