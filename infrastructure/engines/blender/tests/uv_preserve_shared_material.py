"""Run with Blender: shared-atlas overlap must be detected across objects."""
import json
import os
import runpy
import sys
import tempfile

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
material = bpy.data.materials.new('SharedAtlas')
for name, offset in (('first', 0), ('second', 2)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(offset, 0, 0), (offset + 1, 0, 0), (offset, 1, 0)], [], [(0, 1, 2)])
    uv = mesh.uv_layers.new()
    for loop, value in zip(mesh.loops, ((0, 0), (1, 0), (0, 1))):
        uv.data[loop.index].uv = value
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
with tempfile.TemporaryDirectory(prefix='aistudio-uv-') as folder:
    path = os.path.join(folder, 'mesh.glb')
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB')
    config = os.path.join(folder, 'args.json')
    output = os.path.join(folder, 'result.json')
    with open(config, 'w') as file:
        json.dump({'mesh': path, 'output': output}, file)
    sys.argv = ['uv_preserve.py', '--', config]
    runpy.run_path('/engine/tools/anatomy/uv_preserve.py', run_name='__main__')
    with open(output) as file:
        result = json.load(file)
    assert not result['quality']['accepted']
    assert len(result['uv']['surfaces']) == 1
    assert len(result['uv']['surfaces'][0]['objects']) == 2
    assert result['uv']['surfaces'][0]['overlapPixels'] > 0
print('Shared-material UV overlap regression passed')
