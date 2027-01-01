"""Inside Blender: the pockets under what a figure wears, closed over in the sculpt itself. Closed only in the copy the quads are laid on, they stayed open in what the quads are then
fitted to and the normal map is baked from: the quads over a mouth were drawn down into it, a dent on the band along the spine.
usage: blender -b -P seal_sculpt.py -- <job.json>   job: mesh, out (a .glb, written only when something was closed), report (a .json), sealVoxel, sealReach (shares of the height)"""
import bpy
import json
import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body
import pockets

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))


_began = time.time()


def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)
    print(f'[seal {time.time() - _began:.1f}s] {stage}', flush=True)


say('Reading the sculpt', 0, 3)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'])
objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
bpy.context.view_layer.objects.active = objects[0]
for obj in objects:
    obj.select_set(True)
if len(objects) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mesh = obj.data
points = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
mesh.vertices.foreach_get('co', points)
frame = body.measure(points.reshape(-1, 3))
say('Closing the pockets', 1, 3)
# (on the trunk only, as Retopo closes them: fingers, toes, ears and hair have gaps of their own that are meant)
removed, caps = pockets.seal(obj, frame['crotch'] - 0.06 * frame['height'], frame['neck_base'], frame['center_x'], frame['shoulder_reach'],
                             float(args.get('sealVoxel', 0.001)) * frame['height'], float(args.get('sealReach', 0.005)) * frame['height'])
print(f'sealed {removed} faces of pockets, {caps} mouths capped', flush=True)
say('Taking spikes off', 2, 4)
# a horn on a band's edge, a thorn on a breast: a view picture can show one and the shape model builds it. Nothing on a body stands out of it that thin and that short
shaved = {'spikes': 0, 'spikeFaces': 0, 'spikesLeft': 0}
try:
    shaved = pockets.shave_trunk(obj, frame, args)
except Exception as error:
    print(f'spikes were not looked for: {error}', flush=True)
print(f"shaved {shaved['spikes']} spikes ({shaved['spikeFaces']} faces), {shaved['spikesLeft']} left after: {shaved.get('spikeList')}", flush=True)
with open(args['report'], 'w') as file:
    json.dump({'sealedFaces': removed, 'sealedMouths': caps, **shaved}, file)
if removed or shaved['spikes']:
    say('Saving', 3, 4)
    mesh.materials.clear()
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=args['out'], export_format='GLB', export_yup=True, use_selection=True, export_materials='NONE', export_normals=False, export_texcoords=False, export_apply=False)
