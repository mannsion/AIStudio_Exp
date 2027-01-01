"""A measured hem extension covers the retained face without masking exposed skin."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import bpy
from mathutils import Matrix

sys.path.insert(0, '/engine/tools')
from anatomy.hem_reference import PROPERTY, capture, resolve


class GarmentHemTests(unittest.TestCase):
    def test_authored_hem_survives_uv_split_and_rejects_changed_atlas(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        mesh = bpy.data.meshes.new('band')
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, -.1), (1, 0, -.1)],
                         [], [(0, 1, 2, 3), (1, 0, 4, 5)])
        obj = bpy.data.objects.new('band', mesh)
        bpy.context.scene.collection.objects.link(obj)
        layer = mesh.uv_layers.new(name='atlas')
        for polygon, corners in zip(mesh.polygons, (((0, 0), (1, 0), (1, 1), (0, 1)),
                                                    ((.8, .8), (.7, .8), (.7, .9), (.8, .9)))):
            for loop, uv in zip(polygon.loop_indices, corners):
                layer.data[loop].uv = uv
        self.assertEqual(capture(obj, [(0, 1)], {0}), 1)
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'band.glb')
            bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_extras=True)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=path)
            imported = next(item for item in bpy.context.scene.objects if item.type == 'MESH')
            self.assertEqual(len(resolve(imported, imported.data)), 1)
            reference = json.loads(imported[PROPERTY])
            missing = json.loads(imported[PROPERTY])
            missing['edges'][0][0][0] += .05
            imported[PROPERTY] = json.dumps(missing)
            with self.assertRaisesRegex(ValueError, 'edges are missing'):
                resolve(imported, imported.data)
            reference['atlas']['mean'][0] += .01
            imported[PROPERTY] = json.dumps(reference)
            with self.assertRaisesRegex(ValueError, 'atlas signature'):
                resolve(imported, imported.data)
            del imported[PROPERTY]
            self.assertIsNone(resolve(imported, imported.data))

    def test_extension_covers_near_hem_face_but_not_exposed_face(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        arm_data = bpy.data.armatures.new('rig')
        arm = bpy.data.objects.new('rig', arm_data)
        bpy.context.scene.collection.objects.link(arm)
        bpy.context.view_layer.objects.active = arm
        arm.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bone = arm_data.edit_bones.new('mixamorig:Hips')
        bone.head, bone.tail = (0, 0, 0), (0, 0, .1)
        bpy.ops.object.mode_set(mode='OBJECT')

        def make_mesh(name, vertices, faces, asset=None):
            data = bpy.data.meshes.new(name)
            data.from_pydata(vertices, [], faces)
            data.update()
            obj = bpy.data.objects.new(name, data)
            bpy.context.scene.collection.objects.link(obj)
            obj.parent = arm
            group = obj.vertex_groups.new(name='mixamorig:Hips')
            group.add(list(range(len(vertices))), 1., 'REPLACE')
            obj.modifiers.new('Armature', 'ARMATURE').object = arm
            if asset:
                obj['asset_name'] = asset
            return obj

        body = make_mesh('body', [(-.006, 0, .7488), (.006, 0, .7488), (0, 0, .74935),
                                  (.5, .5, 0), (.51, .5, 1), (.52, .5, 0)], [(0, 1, 2), (3, 4, 5)])
        briefs = make_mesh('briefs', [(.5, -.001, .1), (.6, -.001, .1), (.6, -.001, .2), (.5, -.001, .2)],
                           [(0, 1, 2), (0, 2, 3)], 'mpfb_body_fitted_briefs')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = ('rest', 'left hip raised', 'right hip raised', 'left hip out 60', 'right hip out 60',
                     'left shoulder reach assisted', 'right shoulder reach assisted')
            poses = [{'name': name, 'boneBasis': {'mixamorig:Hips': [list(row) for row in Matrix.Identity(4)]}}
                     for name in names]
            (root / 'poses.json').write_text(json.dumps({'poses': poses}))
            for label, extension in (('old', 0.), ('extended', .0015)):
                band = make_mesh('band', [(-.05, -.001, .65), (.05, -.001, .65),
                                          (.05, -.001, .75 + extension), (-.05, -.001, .75 + extension)],
                                 [(0, 1, 2), (0, 2, 3)], 'mpfb_body_fitted_bandeau')
                bpy.ops.object.select_all(action='DESELECT')
                for obj in (arm, body, briefs, band):
                    obj.select_set(True)
                bpy.context.view_layer.objects.active = arm
                mesh = root / f'{label}.glb'
                bpy.ops.export_scene.gltf(filepath=str(mesh), export_format='GLB', use_selection=True,
                                          export_animations=False, export_skins=True, export_extras=True)
                bpy.data.objects.remove(band, do_unlink=True)
                args = {'mesh': str(mesh), 'poses': str(root / 'poses.json'), 'unmasked': str(root / f'{label}.blend'),
                        'out': str(root / f'{label}-masked.glb'), 'metrics': str(root / f'{label}.json')}
                path = root / f'{label}-args.json'
                path.write_text(json.dumps(args))
                subprocess.run([bpy.app.binary_path, '-b', '--python-exit-code', '1', '-P',
                                '/engine/tools/anatomy/garment_mask.py', '--', str(path)], check=True,
                               stdout=subprocess.DEVNULL)
            old = json.loads((root / 'old.json').read_text())
            extended = json.loads((root / 'extended.json').read_text())
            self.assertTrue(old['connectedImport']['merged'])
            self.assertTrue(extended['connectedImport']['merged'])
            self.assertEqual(old['bodyFacesMasked'], 0)
            self.assertEqual(extended['bodyFacesMasked'], 1)
            self.assertTrue(all(value == 1 for value in extended['coveredFacesAfterPose'].values()))
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(root / 'extended-masked.glb'), disable_bone_shape=True)
            retained = max((obj for obj in bpy.context.scene.objects if obj.type == 'MESH' and not obj.get('asset_name')),
                           key=lambda obj: len(obj.data.vertices))
            self.assertEqual(len(retained.data.polygons), 1)
            self.assertTrue(all(vertex.co.x > .4 for vertex in retained.data.vertices))


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0]])
