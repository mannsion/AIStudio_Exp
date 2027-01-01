"""One picture of the person standing relaxed on a plain floor, with her own textures: a video model's first frame."""
import json
import math
import sys

import bpy
from mathutils import Matrix, Vector

sys.path.insert(0, '/engine')
from cycles_device import configure

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
azimuth = float(args.get('azimuth', 30))
width, height = int(args.get('width', 768)), int(args.get('height', 1024))
ARM_DEGREES, ELBOW_DEGREES = 12., 8.
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
rigs = [obj for obj in scene.objects if obj.type == 'ARMATURE']
meshes = [obj for obj in scene.objects if obj.type == 'MESH']
if len(rigs) != 1 or not meshes:
    raise RuntimeError('The stance needs one rigged person')
arm = rigs[0]
pose = arm.pose.bones
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode='POSE')


def bone(side, plain):
    for item in pose:
        if item.name.split(':')[-1].replace('mixamorig', '') == side + plain:
            return item
    raise RuntimeError(f'No {side}{plain} bone')


def head(item):
    return Vector(item.matrix.translation)


def turn(item, rotation):
    """Rotate a pose bone about its own head by a 3x3 rotation in armature space."""
    here = Matrix.Translation(head(item))
    item.matrix = here @ rotation.to_4x4() @ here.inverted() @ item.matrix
    bpy.context.view_layer.update()


def flat(vector, up):
    return vector - up * vector.dot(up)


up = Vector((0, 0, 1))
foot = bone('Left', 'Foot')
toe = bone('Left', 'ToeBase')
front = flat(head(toe) - head(foot), up).normalized()
left = up.cross(front)
applied = {}
for side in ('Left', 'Right'):
    upper, fore, hand = bone(side, 'Arm'), bone(side, 'ForeArm'), bone(side, 'Hand')
    along = (head(fore) - head(upper)).normalized()
    out = flat(along, up).normalized()
    target = (-up * math.cos(math.radians(ARM_DEGREES)) + out * math.sin(math.radians(ARM_DEGREES))).normalized()
    turn(upper, along.rotation_difference(target).to_matrix())
    along = (head(hand) - head(fore)).normalized()
    axis = along.cross(front)
    if axis.length > 1e-6:
        turn(fore, Matrix.Rotation(math.radians(ELBOW_DEGREES), 3, axis.normalized()))
    applied[side] = {'upperArmFromBodyDegrees': ARM_DEGREES, 'elbowBendDegrees': ELBOW_DEGREES}
bpy.ops.object.mode_set(mode='OBJECT')
depsgraph = bpy.context.evaluated_depsgraph_get()
points = []
for obj in meshes:
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    points.extend(obj.matrix_world @ v.co for v in mesh.vertices)
    evaluated.to_mesh_clear()
low = min(p.z for p in points)
high = max(p.z for p in points)
body = high - low
center = Vector((sum(p.x for p in points) / len(points), sum(p.y for p in points) / len(points), 0))

# the floor, the sky, the light
scene.render.engine = 'CYCLES'
scene.cycles.samples = 48
scene.cycles.use_denoising = True
device = configure(scene)
scene.view_settings.view_transform = 'Standard'
scene.render.resolution_x, scene.render.resolution_y = width, height
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.render.image_settings.file_format = 'PNG'
scene.world = bpy.data.worlds.new('stance')
scene.world.use_nodes = True
background = scene.world.node_tree.nodes['Background']
background.inputs['Color'].default_value = (0.62, 0.62, 0.62, 1)
background.inputs['Strength'].default_value = 1.0
bpy.ops.mesh.primitive_plane_add(size=40, location=(center.x, center.y, low))
floor = bpy.context.active_object
material = bpy.data.materials.new('stance floor')
material.use_nodes = True
shader = material.node_tree.nodes['Principled BSDF']
shader.inputs['Base Color'].default_value = (0.5, 0.5, 0.5, 1)
shader.inputs['Roughness'].default_value = 0.9
floor.data.materials.append(material)
direction = front * math.cos(math.radians(azimuth)) + left * math.sin(math.radians(azimuth))
light_data = bpy.data.lights.new('soft', 'AREA')
light_data.energy = 400
light_data.size = 4
light = bpy.data.objects.new('soft', light_data)
scene.collection.objects.link(light)
light.location = center + direction * 3 + Vector((0, 0, low + body * 1.6))
light.rotation_euler = (center + Vector((0, 0, low + body * .5)) - light.location).to_track_quat('-Z', 'Y').to_euler()

# the camera: eye level at the chest, 50 mm, the body framed with 8% above and below by shifting the sensor, not tilting
chest = low + body * 0.72
sensor = 24.
visible = body * 1.16
distance = visible * 50 / sensor
camera_data = bpy.data.cameras.new('stance')
camera_data.lens = 50
camera_data.sensor_fit = 'VERTICAL'
camera_data.sensor_height = sensor
camera_data.shift_y = ((low + body / 2) - chest) / visible
camera_data.clip_end = 100
camera = bpy.data.objects.new('stance', camera_data)
scene.collection.objects.link(camera)
camera.location = center + direction * distance + Vector((0, 0, chest))
camera.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
scene.camera = camera
scene.render.filepath = args['out']
bpy.ops.render.render(write_still=True)
json.dump({'camera': {'azimuthDegrees': azimuth, 'lensMm': 50, 'distance': distance, 'height': chest - low, 'bodyHeight': body},
           'pose': applied, 'size': [width, height], 'renderDevice': device}, open(args['metrics'], 'w'))
