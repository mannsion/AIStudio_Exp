"""CPU smoke for official native face parts and their expression correspondence."""
import importlib
import sys
import tempfile
import unittest

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

sys.path.insert(0, '/engine/tools')
from anatomy.face.parts import attach_face_parts
from anatomy.face.dental import DENTAL_CORRECTIVES, rigid_fit
from anatomy.face.tongue import TONGUE_NAMES
from soma import FOREARM_TWIST_HELPERS


class NativeFacePartsTests(unittest.TestCase):
    def test_assets_follow_the_body_targets_and_keep_uv_skin(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        repos = bpy.context.preferences.extensions.repos
        repo = repos.new(name='MPFB', module='aistudio_mpfb', custom_directory='/opt/mpfb', source='USER')
        repo.enabled = True
        bpy.ops.preferences.addon_enable(module='bl_ext.aistudio_mpfb.mpfb')
        services = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services')
        faces = importlib.import_module('bl_ext.aistudio_mpfb.mpfb.services.faceservice')
        macros = services.TargetService.get_default_macro_info_dict()
        macros['gender'] = 0.0
        human = services.HumanService.create_human(macro_detail_dict=macros)
        services.TargetService.bake_targets(human)
        source_rig = services.HumanService.add_builtin_rig(human, 'mixamo')
        faces.FaceService.load_targets(human, load_microsoft_visemes=False, load_arkit_faceunits=True)
        names = list(faces.ARKIT_FACEUNITS)
        self.assertEqual(len(names), 52)
        self.assertTrue(all(name in human.data.shape_keys.key_blocks for name in names))
        target_rig = source_rig.copy()
        target_rig.data = source_rig.data.copy()
        bpy.context.collection.objects.link(target_rig)
        before = np.asarray([vertex.co[:] for vertex in human.data.vertices])
        stack = [(modifier.name, modifier.type, modifier.show_viewport) for modifier in human.modifiers]
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/tongue.npz'
            with np.load('/opt/mpfb-assets/native-face/claire-mouth.npz') as source:
                neutral = source['tongue'].copy()
            offsets = {name: np.zeros_like(neutral) for name in TONGUE_NAMES}
            offsets['tongueStretch'][:, 2] = .1
            np.savez(path, neutral=neutral, **offsets)
            result = attach_face_parts(human, source_rig, target_rig, names, 1.0, path)
        self.assertEqual(len(result['objects']), 3)
        self.assertTrue(np.array_equal(before, np.asarray([vertex.co[:] for vertex in human.data.vertices])))
        self.assertEqual(stack, [(modifier.name, modifier.type, modifier.show_viewport) for modifier in human.modifiers])
        for piece in result['objects']:
            self.assertTrue(piece.data.uv_layers.active)
            self.assertTrue(piece.data.materials)
            self.assertTrue(all(name in piece.data.shape_keys.key_blocks for name in names))
            self.assertTrue(any(mod.type == 'ARMATURE' and mod.object == target_rig for mod in piece.modifiers))
            self.assertEqual(result['metrics']['parts'][piece.name]['unweighted'], 0)
        eyes = next(piece for piece in result['objects'] if piece.name == 'NativeEyes')
        eye_shader = next(node for node in eyes.data.materials[0].node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
        self.assertTrue(eye_shader.inputs['Base Color'].is_linked)
        self.assertEqual(eye_shader.inputs['Base Color'].links[0].from_node.type, 'TEX_IMAGE')
        base = np.asarray([vertex.co[:] for vertex in eyes.data.shape_keys.key_blocks['Basis'].data])
        posed = np.asarray([vertex.co[:] for vertex in eyes.data.shape_keys.key_blocks['eyeLookInLeft'].data])
        center = (base[:, 0].min() + base[:, 0].max()) / 2
        changes = [np.linalg.norm((posed - base)[side], axis=1).max() for side in (base[:, 0] < center, base[:, 0] > center)]
        self.assertGreater(max(changes), 1e-5)
        self.assertLess(min(changes), max(changes) * .1)
        from anatomy.face.eye_gaze import gaze_weights
        self.assertEqual(result['metrics']['parts']['NativeEyes']['gazeComposition'], 'rigid-quarter-hats-v1')
        angles = result['metrics']['parts']['NativeEyes']['gazeEndpointsDegrees']
        self.assertEqual(len(angles), 8)
        self.assertLess(angles['eyeLookInLeft']['degrees'], 0.)
        self.assertGreater(angles['eyeLookInRight']['degrees'], 0.)
        self.assertLess(angles['eyeLookUpLeft']['degrees'], 0.)
        self.assertGreater(angles['eyeLookDownRight']['degrees'], 0.)
        for name in ('eyeBlinkLeft', 'eyeBlinkRight', 'mouthSmileLeft'):
            self.assertTrue(np.allclose(base, [vertex.co[:] for vertex in eyes.data.shape_keys.key_blocks[name].data]))
        values = {'eyeLookInLeft': .63, 'eyeLookUpLeft': .88, 'eyeBlinkLeft': 1.}
        values.update(gaze_weights(values))
        combined = base.copy()
        for name, weight in values.items():
            if weight:
                coordinates = np.asarray([vertex.co[:] for vertex in eyes.data.shape_keys.key_blocks[name].data])
                combined += weight * (coordinates - base)
        edges = np.asarray([edge.vertices[:] for edge in eyes.data.edges], dtype=int)
        before = np.linalg.norm(base[edges[:, 0]] - base[edges[:, 1]], axis=1)
        after = np.linalg.norm(combined[edges[:, 0]] - combined[edges[:, 1]], axis=1)
        valid = before > 1e-8
        self.assertLess(np.max(np.abs(after[valid] / before[valid] - 1.)), .002)
        tongue = next(piece for piece in result['objects'] if piece.name == 'NativeTongue')
        calibration = result['metrics']['parts']['NativeTongue']['a2fCalibration']
        self.assertEqual(calibration['neutralCrownIntersections'], 0)
        self.assertGreaterEqual(calibration['lateralScale'], .95)
        self.assertGreaterEqual(calibration['depthScale'], .95)
        self.assertEqual(len(tongue.data.vertices), 5602)
        self.assertEqual(len(tongue.data.polygons), 11200)
        self.assertTrue(all(name in tongue.data.shape_keys.key_blocks for name in TONGUE_NAMES))
        material = tongue.data.materials[0]
        shader = material.node_tree.nodes.get('Principled BSDF')
        self.assertAlmostEqual(shader.inputs['Roughness'].default_value, .34, places=2)
        self.assertTrue(shader.inputs['Normal'].is_linked)
        neutral = np.asarray([vertex.co[:] for vertex in tongue.data.shape_keys.key_blocks['Basis'].data])
        jaw = np.asarray([vertex.co[:] for vertex in tongue.data.shape_keys.key_blocks['jawOpen'].data])
        teeth = next(piece for piece in result['objects'] if piece.name == 'NativeTeeth')
        tooth_base = np.asarray([teeth.matrix_world @ vertex.co for vertex in teeth.data.shape_keys.key_blocks['Basis'].data])
        tooth_jaw = np.asarray([teeth.matrix_world @ vertex.co for vertex in teeth.data.shape_keys.key_blocks['jawOpen'].data])
        lower = [index for index in result['crownIndices'] if np.linalg.norm(tooth_jaw[index] - tooth_base[index]) > 1e-8]
        center, translation, rotation = rigid_fit(tooth_base[lower], tooth_jaw[lower])
        world = np.asarray(tongue.matrix_world)
        neutral_world = neutral @ world[:3, :3].T + world[:3, 3]
        quaternion = Matrix(rotation.T.tolist()).to_quaternion()
        for name, amount in zip(DENTAL_CORRECTIVES, (.25, .5, .75)):
            correction = np.asarray([vertex.co[:] for vertex in tongue.data.shape_keys.key_blocks[name].data]) - neutral
            local = neutral + amount * (jaw - neutral) + correction
            actual = local @ world[:3, :3].T + world[:3, 3]
            partial = np.asarray(Quaternion((1, 0, 0, 0)).slerp(quaternion, amount).to_matrix()).T
            expected = (neutral_world - center) @ partial + center + amount * translation
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
        moved = np.asarray([vertex.co[:] for vertex in tongue.data.shape_keys.key_blocks['tongueOut'].data])
        self.assertGreater(np.linalg.norm(moved - neutral, axis=1).max(), 1e-5)
        bpy.ops.object.select_all(action='DESELECT')
        target_rig.select_set(True)
        bpy.context.view_layer.objects.active = target_rig
        bpy.ops.object.mode_set(mode='EDIT')
        for name, parent_key in FOREARM_TWIST_HELPERS.items():
            parent = target_rig.data.edit_bones[f'mixamorig:{parent_key}']
            helper = target_rig.data.edit_bones.new(name)
            helper.head, helper.tail = parent.head.copy(), parent.tail.copy()
            helper.parent = parent
        bpy.ops.object.mode_set(mode='OBJECT')
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/tongue.npz'
            with np.load('/opt/mpfb-assets/native-face/claire-mouth.npz') as source:
                neutral = source['tongue'].copy()
            offsets = {name: np.zeros_like(neutral) for name in TONGUE_NAMES}
            np.savez(path, neutral=neutral, **offsets)
            extended = attach_face_parts(human, source_rig, target_rig, names, 1.0, path)
        self.assertEqual(len(target_rig.data.bones), 52 + len(FOREARM_TWIST_HELPERS))
        self.assertTrue(all(any(mod.type == 'ARMATURE' and mod.object == target_rig for mod in part.modifiers)
                            for part in extended['objects']))
        with tempfile.TemporaryDirectory() as folder:
            path = f'{folder}/eyes.glb'
            from anatomy.face.eye_material import set_eye_albedo
            image = bpy.data.images.new('SyntheticCalibratedEyes', width=4, height=4, alpha=True)
            image.generated_color = (.35, .3, .12, 1.)
            image.filepath_raw = f'{folder}/calibrated.png'
            image.file_format = 'PNG'
            image.save()
            set_eye_albedo(eyes, image.filepath_raw)
            bpy.ops.object.select_all(action='DESELECT')
            eyes.select_set(True)
            target_rig.select_set(True)
            bpy.context.view_layer.objects.active = target_rig
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True,
                                      export_animations=False, export_skins=True, export_morph=True)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=path, disable_bone_shape=True, merge_vertices=True)
            imported = next(obj for obj in bpy.context.scene.objects if obj.type == 'MESH')
            imported_shader = next(node for node in imported.data.materials[0].node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
            imported_image = imported_shader.inputs['Base Color'].links[0].from_node.image
            self.assertEqual(tuple(imported_image.size), (4, 4))
            keys = imported.data.shape_keys.key_blocks
            required = set(result['metrics']['parts']['NativeEyes']['gazeArcTargets'] + result['metrics']['parts']['NativeEyes']['gazeCrossTargets'])
            self.assertTrue(required.issubset({key.name for key in keys}))
            self.assertTrue(all(keys[name].value == 0 for name in required))
            neutral = np.asarray([vertex.co[:] for vertex in keys['Basis'].data])
            posed = neutral.copy()
            for name, weight in values.items():
                if weight:
                    posed += weight * (np.asarray([vertex.co[:] for vertex in keys[name].data]) - neutral)
            edges = np.asarray([edge.vertices[:] for edge in imported.data.edges], dtype=int)
            old = np.linalg.norm(neutral[edges[:, 0]] - neutral[edges[:, 1]], axis=1)
            new = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
            valid = old > 1e-8
            self.assertLess(np.max(np.abs(new[valid] / old[valid] - 1.)), .002)


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
