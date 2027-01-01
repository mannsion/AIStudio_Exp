"""Inside Blender: a hair solid brought to its face budget. In: args.json {obj, out, faces}: a plain OBJ (y up, front +z); out: the same surface as an OBJ with `faces` triangles or so (an edge collapse, then a few Taubin rounds to fair the facets).
The unwrap is not done here: hair_item.py cuts the surface into charts by the view that sees each part best, so the paint is the views' own pixels."""
import json
import math
import sys

import bpy

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=args['obj'], forward_axis='NEGATIVE_Z', up_axis='Y')
obj = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = obj
budget = int(args.get('faces', 0))
if budget and len(obj.data.polygons) > budget:
    # an edge collapse to the budget: flat stretches get big triangles, the lock edges keep theirs
    modifier = obj.modifiers.new('budget', 'DECIMATE')
    modifier.ratio = budget / len(obj.data.polygons)
    bpy.ops.object.modifier_apply(modifier='budget')
    print(f'Brought to {len(obj.data.polygons)} faces', flush=True)
# the collapse leaves facets: a few Taubin rounds (shrink, then grow back) fair them without taking the volume
for _ in range(int(args.get('fair', 8))):
    for factor in (0.5, -0.53):
        modifier = obj.modifiers.new('fair', 'SMOOTH')
        modifier.factor = factor
        modifier.iterations = 1
        bpy.ops.object.modifier_apply(modifier='fair')
bpy.ops.wm.obj_export(filepath=args['out'], forward_axis='NEGATIVE_Z', up_axis='Y', export_selected_objects=True, export_uv=False, export_normals=False, export_materials=False, apply_modifiers=False)
print(f'Faired {len(obj.data.polygons)} faces', flush=True)
