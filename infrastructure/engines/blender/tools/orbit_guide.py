"""Render a fixed-framing depth orbit from a disposable proxy mesh on CPU."""
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, '/engine')
from view_cameras import DISTANCE, FOV, camera_transform

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
out = args['out']
size = int(args.get('size', 768))
count = int(args.get('frames', 73))
profile_elevation = float(args.get('profileElevationDegrees', 0))
if not 0 <= profile_elevation <= 20:
    raise ValueError('profileElevationDegrees must be between 0 and 20.')
if count < 2 or size < 32:
    raise ValueError('At least two frames and a 32-pixel image are required.')
os.makedirs(os.path.join(out, 'depth'), exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
meshes = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
if not meshes:
    raise ValueError('The proxy contains no mesh.')
bpy.ops.object.select_all(action='DESELECT')
for obj in meshes:
    obj.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
person = bpy.context.view_layer.objects.active
bpy.context.view_layer.update()
coordinates = [person.matrix_world @ vertex.co for vertex in person.data.vertices]
if not coordinates:
    raise ValueError('The proxy contains no vertices.')
low = Vector(tuple(min(point[k] for point in coordinates) for k in range(3)))
high = Vector(tuple(max(point[k] for point in coordinates) for k in range(3)))
span = max(high - low)
if span <= 1e-8:
    raise ValueError('The proxy has zero size.')
center = (low + high) / 2
person.data.transform(person.matrix_world)
person.matrix_world.identity()
for vertex in person.data.vertices:
    vertex.co = (vertex.co - center) / span
person.data.update()
radius = max(vertex.co.length for vertex in person.data.vertices)
near, far = DISTANCE - radius - 0.02, DISTANCE + radius + 0.02
if near <= 0:
    raise ValueError('The proxy intersects the camera.')
material = bpy.data.materials.new('orbit depth')
material.use_nodes = True
nodes, links = material.node_tree.nodes, material.node_tree.links
nodes.clear()
camera_data = nodes.new('ShaderNodeCameraData')
levels = nodes.new('ShaderNodeMapRange')
levels.inputs['From Min'].default_value = near
levels.inputs['From Max'].default_value = far
levels.inputs['To Min'].default_value = 1.0
levels.inputs['To Max'].default_value = 0.2
levels.clamp = True
emission = nodes.new('ShaderNodeEmission')
output = nodes.new('ShaderNodeOutputMaterial')
links.new(camera_data.outputs['View Z Depth'], levels.inputs['Value'])
links.new(levels.outputs['Result'], emission.inputs['Color'])
links.new(emission.outputs['Emission'], output.inputs['Surface'])
person.data.materials.clear()
person.data.materials.append(material)
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 1
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 0
scene.render.resolution_x = scene.render.resolution_y = size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'BW'
scene.render.image_settings.color_depth = '8'
scene.view_settings.view_transform = 'Raw'
scene.view_settings.look = 'None'
scene.world = None
camera = bpy.data.cameras.new('camera')
camera.sensor_fit = 'HORIZONTAL'
camera.angle = FOV
camera.clip_start = 0.1
camera.clip_end = 20
holder = bpy.data.objects.new('camera', camera)
scene.collection.objects.link(holder)
scene.camera = holder
frames = []
for index in range(count):
    angle = 360.0 * index / (count - 1)
    elevation = profile_elevation * math.sin(math.radians(angle)) ** 2
    matrix = camera_transform(angle, elevation)
    frames.append({'frame': index, 'azimuthDegrees': angle, 'elevationDegrees': elevation, 'transform_matrix': matrix, 'file_path': f'depth/{index:03d}.png'})
    if index == count - 1:
        import shutil
        shutil.copyfile(os.path.join(out, 'depth/000.png'), os.path.join(out, f'depth/{index:03d}.png'))
        continue
    holder.matrix_world = Matrix(matrix)
    scene.render.filepath = os.path.join(out, f'depth/{index:03d}.png')
    print('@@' + json.dumps({'stage': 'Rendering proxy depth orbit', 'value': index, 'max': count}), flush=True)
    bpy.ops.render.render(write_still=True)
with open(os.path.join(out, 'guide-cameras.json'), 'w') as output:
    json.dump({'camera_angle_x': FOV, 'distance': DISTANCE, 'mesh_scale': 1.0, 'depthNear': near, 'depthFar': far,
               'profileElevationDegrees': profile_elevation, 'depthConvention': 'near bright, far dark, background black; fixed range', 'depthTransfer': 'linear 8-bit, Blender Raw view transform', 'frames': frames}, output)
