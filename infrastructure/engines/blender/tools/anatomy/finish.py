"""Finish the exact reviewed anatomy template with authored garments."""
import hashlib
import json
import os
import sys

import bpy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from anatomy.helper_garments import fit_helper_garments

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
with open(args['mesh'], 'rb') as source:
    digest = hashlib.file_digest(source, 'sha256').hexdigest()
bpy.ops.wm.open_mainfile(filepath=args['template'])
human = bpy.data.objects.get('Person')
if human is None or human.get('native_refine_mesh_sha256') != digest:
    raise RuntimeError('The selected refined mesh does not match its anatomy template')
rigs = [obj for obj in bpy.context.scene.objects if obj.type == 'ARMATURE']
if len(rigs) != 1:
    raise RuntimeError('The refined template must contain exactly one armature')
rig = rigs[0]
metadata = json.loads(human['native_fit_metadata'])
height = float(metadata['fitHeight'])
if height <= 0:
    raise RuntimeError('The refined template has invalid fitted height')
garments, garment_metrics = fit_helper_garments(human, rig, height)
out = args['out']
bpy.ops.wm.save_as_mainfile(filepath=f'{out}/template.blend', compress=True)
bpy.ops.object.select_all(action='DESELECT')
human.select_set(True)
rig.select_set(True)
for obj in garments:
    obj.select_set(True)
bpy.context.view_layer.objects.active = human
bpy.ops.export_scene.gltf(filepath=f'{out}/mesh.glb', export_format='GLB', use_selection=True,
                          export_yup=True, export_apply=True, export_skins=True, export_animations=False, export_extras=True)
rig.select_set(False)
bpy.ops.wm.obj_export(filepath=f'{out}/quads.obj', export_selected_objects=True, apply_modifiers=True,
                      export_uv=True, export_normals=True, export_materials=False, forward_axis='Y', up_axis='Z')
with open(f'{out}/finish.json', 'w') as output:
    json.dump({'method': 'authored-refined-template', 'refinedMeshSha256': digest,
               'faceLandmarks': metadata['faceLandmarks'], 'garments': garment_metrics}, output)
