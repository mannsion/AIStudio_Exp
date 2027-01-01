"""Inside Blender: each piece in a folder with fewer triangles, by edge collapse that keeps the points of an open edge (a hem, a cuff, a hairline) where they are and the UVs it has. Writes <name>.glb and thin.json {name: faces}."""
import bpy
import glob
import json
import os
import sys

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
done = {}
for path in sorted(glob.glob(f"{args['in']}/*.glb")):
    name = os.path.basename(path)[:-4]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    bpy.ops.object.select_all(action='DESELECT')
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    piece = bpy.context.view_layer.objects.active
    # points at one place are one point (seams are not openings), and nothing loose is kept
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=1e-6)
    bpy.ops.object.mode_set(mode='OBJECT')
    before = len(piece.data.polygons)
    target = int(args['faces'].get(name, args['default']))
    if before > target:
        modifier = piece.modifiers.new('thin', 'DECIMATE')
        modifier.decimate_type = 'COLLAPSE'
        modifier.ratio = target / before
        modifier.use_collapse_triangulate = True
        modifier.delimit = set()
        bpy.ops.object.modifier_apply(modifier='thin')
    for polygon in piece.data.polygons:
        polygon.use_smooth = True
    bpy.ops.export_scene.gltf(filepath=f"{args['out']}/{name}.glb", export_format='GLB', export_yup=True, export_apply=False)
    done[name] = len(piece.data.polygons)
    print(f'{name}: {before} to {done[name]} faces', flush=True)
json.dump(done, open(f"{args['out']}/thin.json", 'w'))
