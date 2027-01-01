"""Connected glTF import preserves UV seams, skin weights and morph boundaries."""
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, '/engine')
from gltf_import import import_connected


class ConnectedImportTests(unittest.TestCase):
    def test_animated_bones_and_morphs_match_raw_import(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
            body = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH')
            bone = rig.pose.bones['A']
            bone.rotation_mode = 'XYZ'
            key = body.data.shape_keys.key_blocks['expression']
            for frame, angle, value in ((1, 0., 0.), (6, .4, .7), (11, -.2, .2)):
                bone.rotation_euler.y = angle
                bone.keyframe_insert(data_path='rotation_euler', frame=frame)
                key.value = value
                key.keyframe_insert(data_path='value', frame=frame)
            for data in (rig.animation_data, body.data.shape_keys.animation_data):
                action = data.action
                data.action = None
                track = data.nla_tracks.new()
                track.name = 'inspection'
                track.strips.new('inspection', 1, action)
            path = root / 'animated.glb'
            bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB', export_animations=True, export_animation_mode='NLA_TRACKS')

            def sampled(connected):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.context.scene.render.fps = 24
                if connected:
                    self.assertTrue(import_connected(str(path), required=True)['merged'])
                else:
                    bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
                rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
                body = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH')
                values = []
                for frame in (1, 6, 11):
                    bpy.context.scene.frame_set(frame)
                    bpy.context.view_layer.update()
                    matrix = rig.pose.bones['A'].matrix
                    values.append((tuple(round(float(value), 5) for row in matrix for value in row),
                                   round(body.data.shape_keys.key_blocks['expression'].value, 5)))
                return values
            raw, connected = sampled(False), sampled(True)
            self.assertEqual(raw, connected)
            self.assertNotEqual(raw[0], raw[1], 'fixture must animate')
            self.assertNotEqual(raw[0][1], raw[1][1], 'fixture must animate its morph')

    def fixture(self, root, difference='both'):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = bpy.data.meshes.new('Body')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0), (0, -1, 0)], [], [(0, 1, 2), (3, 5, 4)])
        uv = mesh.uv_layers.new(name='UVMap')
        for i, coordinate in enumerate(((0, 0), (.4, 0), (0, .4), (.6, .6), (.6, 1), (1, .6))):
            uv.data[i].uv = coordinate
        obj = bpy.data.objects.new('Body', mesh)
        bpy.context.scene.collection.objects.link(obj)
        rig_data = bpy.data.armatures.new('Rig')
        rig = bpy.data.objects.new('Rig', rig_data)
        bpy.context.scene.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        for name, x in (('A', 0), ('B', 1)):
            bone = rig_data.edit_bones.new(name)
            bone.head, bone.tail = (x, 0, 0), (x, 0, 1)
        bpy.ops.object.mode_set(mode='OBJECT')
        obj.parent = rig
        obj.modifiers.new('Armature', 'ARMATURE').object = rig
        obj.vertex_groups.new(name='A').add([0, 1, 2, 3, 5] + ([4] if difference == 'morph' else []), 1, 'REPLACE')
        if difference != 'morph':
            obj.vertex_groups.new(name='B').add([4], 1, 'REPLACE')
        obj.shape_key_add(name='Basis')
        key = obj.shape_key_add(name='expression')
        key.value = 0
        if difference != 'weight':
            key.data[4].co.z += .1
        for face in mesh.polygons:
            face.use_smooth = True
        path = root / 'fixture.glb'
        bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB', export_morph=True, export_skins=True)
        return path

    def test_compatible_uv_seam_merges_but_weights_and_morphs_do_not(self):
        def posed_corners():
            rig = next(obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE')
            body = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH')
            for name, angle in (('A', .25), ('B', -.35)):
                bone = rig.pose.bones[name]
                bone.rotation_mode = 'XYZ'
                bone.rotation_euler.y = angle
            body.data.shape_keys.key_blocks['expression'].value = .6
            bpy.context.view_layer.update()
            evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=bpy.context.evaluated_depsgraph_get())
            try:
                mesh.calc_loop_triangles()
                uv = mesh.uv_layers.active.data
                return sorted((tri.material_index, tuple(sorted((tuple(round(float(x), 5) for x in evaluated.matrix_world @ mesh.vertices[vi].co), tuple(round(float(x), 5) for x in uv[li].uv)) for vi, li in zip(tri.vertices, tri.loops)))) for tri in mesh.loop_triangles)
            finally:
                evaluated.to_mesh_clear()
        for difference in ('both', 'weight', 'morph'):
            with self.subTest(difference=difference), tempfile.TemporaryDirectory() as folder:
                path = self.fixture(Path(folder), difference)
                bpy.ops.wm.read_factory_settings(use_empty=True)
                bpy.ops.import_scene.gltf(filepath=str(path), disable_bone_shape=True)
                before = posed_corners()
                bpy.ops.wm.read_factory_settings(use_empty=True)
                self.assertTrue(import_connected(str(path), required=True)['merged'])
                body = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH')
                mesh = body.data
                zero = [v for v in mesh.vertices if (v.co - Vector((0, 0, 0))).length < 1e-6]
                one = [v for v in mesh.vertices if (v.co - Vector((1, 0, 0))).length < 1e-6]
                self.assertEqual(len(zero), 1, 'compatible seam did not merge')
                self.assertEqual(len(one), 2, 'different skin weights or morph deltas were merged')
                seam_uvs = {tuple(round(float(x), 4) for x in mesh.uv_layers.active.data[loop.index].uv)
                            for loop in mesh.loops if loop.vertex_index == zero[0].index}
                self.assertEqual(len(seam_uvs), 2, 'per-corner UV seam was lost')
                self.assertEqual(before, posed_corners(), 'posed geometry, UV corners or materials changed')

    def test_custom_point_attributes_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.fixture(Path(folder))
            data = path.read_bytes()
            length = struct.unpack_from('<I', data, 12)[0]
            document = json.loads(data[20:20 + length])
            primitive = document['meshes'][0]['primitives'][0]
            primitive['attributes']['_CUSTOM'] = primitive['attributes']['POSITION']
            encoded = json.dumps(document, separators=(',', ':')).encode()
            encoded += b' ' * (-len(encoded) % 4)
            tail = data[20 + length:]
            path.write_bytes(struct.pack('<4sII', b'glTF', 2, 20 + len(encoded) + len(tail)) + struct.pack('<II', len(encoded), 0x4e4f534a) + encoded + tail)
            with self.assertRaisesRegex(ValueError, 'custom point attributes'):
                import_connected(str(path), required=True)

    def test_intentional_hard_normals_remain_split(self):
        with tempfile.TemporaryDirectory() as folder:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.mesh.primitive_cube_add()
            path = Path(folder) / 'hard.glb'
            bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB')
            bpy.ops.wm.read_factory_settings(use_empty=True)
            import_connected(str(path), required=True)
            mesh = next(obj.data for obj in bpy.context.scene.objects if obj.type == 'MESH')
            self.assertGreaterEqual(len(mesh.vertices), 24, 'hard cube edges were welded smooth')

    def test_mixed_material_primitives_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = self.fixture(Path(folder))
            data = path.read_bytes()
            length = struct.unpack_from('<I', data, 12)[0]
            document = json.loads(data[20:20 + length])
            primitive = document['meshes'][0]['primitives'][0]
            document['meshes'][0]['primitives'].append({**primitive, 'material': 1})
            primitive['material'] = 0
            encoded = json.dumps(document, separators=(',', ':')).encode()
            encoded += b' ' * (-len(encoded) % 4)
            tail = data[20 + length:]
            path.write_bytes(struct.pack('<4sII', b'glTF', 2, 20 + len(encoded) + len(tail)) + struct.pack('<II', len(encoded), 0x4e4f534a) + encoded + tail)
            with self.assertRaisesRegex(ValueError, 'material boundaries'):
                import_connected(str(path), required=True)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
