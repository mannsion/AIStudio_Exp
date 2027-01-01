"""Inside Blender, on the finished master.blend: the character, dressed, in a soft neutral studio light, as a short turntable (MP4) and the first frame as sheet.jpg.
EEVEE on the card when there is one (a few seconds); without a card, or if EEVEE cannot start, Cycles draws four stills for a 2x2 sheet instead. Colour is Standard, never Filmic or AgX, which grey out toon colours."""
import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector

sys.path.insert(0, '/engine')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common'))
args = json.loads(sys.argv[sys.argv.index('--') + 1])
OUT = args['out']
WIDTH, HEIGHT = int(args.get('width', 640)), int(args.get('height', 960))
FRAMES = int(args.get('frames', 72))
FPS = int(args.get('fps', 24))
scene = bpy.context.scene
started = time.time()


def log(text):
    print(f'[turntable +{time.time() - started:.1f}s] {text}', flush=True)


# ---- the pose: the idle clip a moment in, the face and the other clips off
armature = next((o for o in scene.objects if o.type == 'ARMATURE'), None)
chosen = None
if armature and armature.animation_data:
    for track in armature.animation_data.nla_tracks:
        track.mute = track.name != args.get('clip')
        if not track.mute and track.strips:
            chosen = track.strips[0]
    armature.animation_data.action = None
for obj in scene.objects:
    keys = getattr(obj.data, 'shape_keys', None) if obj.type == 'MESH' else None
    if keys and keys.animation_data:
        for track in keys.animation_data.nla_tracks:
            track.mute = True
if chosen is not None:
    scene.frame_set(int(chosen.frame_start + 0.3 * (chosen.frame_end - chosen.frame_start)))
else:
    scene.frame_set(0)
# the pose is held by hand from here on: the turn is the only thing that moves
if armature:
    held = {bone.name: (bone.location.copy(), bone.rotation_quaternion.copy(), bone.scale.copy()) for bone in armature.pose.bones}
    armature.animation_data_clear()
    for bone in armature.pose.bones:
        bone.rotation_mode = 'QUATERNION'
        bone.location, bone.rotation_quaternion, bone.scale = held[bone.name]
# nothing but the character is drawn
shown = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render]
depsgraph = bpy.context.evaluated_depsgraph_get()
low, high = Vector((1e9, 1e9, 1e9)), Vector((-1e9, -1e9, -1e9))
for obj in shown:
    evaluated = obj.evaluated_get(depsgraph)
    for corner in evaluated.bound_box:
        point = obj.matrix_world @ Vector(corner)
        low = Vector((min(low[i], point[i]) for i in range(3)))
        high = Vector((max(high[i], point[i]) for i in range(3)))
size = high - low
centre = (low + high) / 2
log(f'character {size.x:.2f} x {size.y:.2f} x {size.z:.2f}')

# ---- the studio: a floor and a sky of the same soft grey, three lights
world = bpy.data.worlds.new('studio')
world.use_nodes = True
background = world.node_tree.nodes['Background']
background.inputs['Color'].default_value = (0.74, 0.76, 0.80, 1)
background.inputs['Strength'].default_value = 0.8
scene.world = world
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0
scene.view_settings.gamma = 1
scene.display_settings.display_device = 'sRGB'

floor_mesh = bpy.data.meshes.new('floor')
floor_mesh.from_pydata([(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [], [(0, 1, 2, 3)])
floor = bpy.data.objects.new('floor', floor_mesh)
floor.location = (centre.x, centre.y, low.z - 0.002)
scene.collection.objects.link(floor)
# the floor is the colour of the sky and fades into it a little way from the feet, so only the shadows are seen
material = bpy.data.materials.new('floor')
material.use_nodes = True
try:
    material.surface_render_method = 'BLENDED'
except (AttributeError, TypeError):
    material.blend_method = 'BLEND'
shader = material.node_tree.nodes['Principled BSDF']
shader.inputs['Base Color'].default_value = (0.66, 0.68, 0.72, 1)
shader.inputs['Roughness'].default_value = 1.0
tree = material.node_tree
coordinate = tree.nodes.new('ShaderNodeTexCoord')
length = tree.nodes.new('ShaderNodeVectorMath')
length.operation = 'LENGTH'
ramp = tree.nodes.new('ShaderNodeMapRange')
ramp.inputs['From Min'].default_value = 0.6
ramp.inputs['From Max'].default_value = 2.6
ramp.inputs['To Min'].default_value = 1.0
ramp.inputs['To Max'].default_value = 0.0
tree.links.new(coordinate.outputs['Object'], length.inputs[0])
tree.links.new(length.outputs['Value'], ramp.inputs['Value'])
tree.links.new(ramp.outputs['Result'], shader.inputs['Alpha'])
floor_mesh.materials.append(material)


def light(name, kind, where, energy, size_m, color=(1, 1, 1)):
    data = bpy.data.lights.new(name, kind)
    data.energy = energy
    data.color = color
    if kind == 'AREA':
        data.size = size_m
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = centre + Vector(where) * size.z
    direction = centre + Vector((0, 0, size.z * 0.1)) - obj.location
    obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    return obj


# the front of the character looks down -Y in Blender
light('key', 'AREA', (-0.9, -1.4, 1.1), 110, 2.4, (1.0, 0.97, 0.93))
light('fill', 'AREA', (1.3, -0.9, 0.5), 45, 3.0, (0.92, 0.96, 1.0))
light('rim', 'AREA', (0.2, 1.4, 1.0), 70, 1.6, (1, 1, 1))

# ---- the camera on a turning stand
stand = bpy.data.objects.new('stand', None)
stand.location = centre
scene.collection.objects.link(stand)
camera_data = bpy.data.cameras.new('camera')
camera_data.lens = 70
camera_data.sensor_fit = 'VERTICAL'
camera_data.sensor_height = 36
camera = bpy.data.objects.new('camera', camera_data)
scene.collection.objects.link(camera)
camera.parent = stand
vertical = 2 * math.atan(18 / 70)
distance = (size.z * 1.14 / 2) / math.tan(vertical / 2)
# the width the camera sees is HEIGHT/WIDTH of the height it sees: wide poses need more room
distance = max(distance, (max(size.x, size.y) * 1.2 / 2) / (math.tan(vertical / 2) * WIDTH / HEIGHT))
camera.location = (0, -distance, size.z * 0.02)
camera.rotation_euler = (math.radians(90), 0, 0)
scene.camera = camera
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = WIDTH, HEIGHT, 100
scene.render.film_transparent = False
scene.frame_start, scene.frame_end = 1, FRAMES
scene.render.fps = FPS
# a quarter turn off the front reads best as the cover: the turntable starts there
START = math.radians(-28)


def turn_to(frame):
    stand.rotation_euler = (0, 0, START + 2 * math.pi * (frame - 1) / FRAMES)


def eevee():
    for name in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT'):
        try:
            scene.render.engine = name
            return True
        except TypeError:
            continue
    return False


def still(path, azimuth):
    stand.rotation_euler = (0, 0, azimuth)
    scene.render.image_settings.file_format = 'JPEG'
    scene.render.image_settings.quality = 92
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


engine = None
sheet = f'{OUT}/sheet.jpg'
try:
    if args.get('device') == 'gpu' and eevee():
        scene.eevee.taa_render_samples = int(args.get('samples', 24))
        engine = 'eevee'
        still(sheet, START)
        log('eevee still done')
except Exception as error:
    log(f'EEVEE could not render: {error}')
    engine = None
if engine is None:
    from cycles_device import configure
    scene.render.engine = 'CYCLES'
    device = configure(scene)
    scene.cycles.samples = int(args.get('cyclesSamples', 24))
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 512, 768
    engine = 'cycles'
    log(f"cycles on {device['backend']}")
    os.makedirs(f'{OUT}/_turntable', exist_ok=True)
    for index, turn in enumerate((-28, 62, 152, 242)):
        still(f'{OUT}/_turntable/{index}.jpg', math.radians(turn))
    os.replace(f'{OUT}/_turntable/0.jpg', sheet)
    json.dump({'engine': engine, 'views': 4, 'seconds': round(time.time() - started, 1)}, open(f'{OUT}/turntable.json', 'w'))
    sys.exit(0)

# the turntable itself: EEVEE draws every frame of one full turn
scene.render.filepath = f'{OUT}/turntable.mp4'
try:
    scene.render.image_settings.media_type = 'VIDEO'
except (AttributeError, TypeError):
    pass
scene.render.image_settings.file_format = 'FFMPEG'
scene.render.ffmpeg.format = 'MPEG4'
scene.render.ffmpeg.codec = 'H264'
scene.render.ffmpeg.constant_rate_factor = 'HIGH'
scene.render.ffmpeg.ffmpeg_preset = 'GOOD'
bpy.app.handlers.frame_change_pre.append(lambda scene_, graph_=None: turn_to(scene_.frame_current))
bpy.ops.render.render(animation=True)
json.dump({'engine': engine, 'frames': FRAMES, 'fps': FPS, 'seconds': round(time.time() - started, 1)}, open(f'{OUT}/turntable.json', 'w'))
log('turntable done')
