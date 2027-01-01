"""Inside Blender: a quick 3D guess of a person as depth, from Pixal3D's own four cameras, so that what is drawn over it can only agree: one pose, one scale, the arms where they really are.
usage: blender -b -P guide_views.py -- <job.json>   job: mesh, out (a folder), size, sideElevation, color (also the mesh's own colours, unlit: its texture, else its vertex colours), background (#rrggbb behind them),
aligned (the mesh is a pixel-aligned guess of the hero: it stands where the hero's own camera puts it), silhouette (the hero's alpha, what the guess is cut to from the front)
The object fills 1/1.1 of the frame as Pixal3D's rig has it: 20 degrees, 3.1192 away. Near is bright, far is dark, the background black, each view over its own range, so a guide reads like any depth picture."""
import bpy
import json
import math
import os
import sys
from mathutils import Matrix, Vector
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from view_cameras import DISTANCE, FOV, camera_transform, views_with

args = json.load(open(sys.argv[sys.argv.index('--') + 1]))
OUT = args['out']
SIZE = int(args.get('size', 2048))



def say(stage, value=0, maximum=1):
    print('@@' + json.dumps({'stage': stage, 'value': value, 'max': maximum}), flush=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
say('Reading the guess', 0, 5)
bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
bpy.ops.object.select_all(action='DESELECT')
for mesh in meshes:
    mesh.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
person = bpy.context.view_layer.objects.active
bpy.context.view_layer.update()
corners = [person.matrix_world @ v.co for v in person.data.vertices]
low = Vector((min(c[k] for c in corners) for k in range(3)))
high = Vector((max(c[k] for c in corners) for k in range(3)))
scale = 1 / max(high - low)
middle = (low + high) / 2
if args.get('aligned'):
    # a pixel-aligned guess stands in its model's own box, where the hero's camera is known: the figure fills 1/1.1 of the box and its picture is centred on the box's middle.
    # Its own bounding box says the same of a clean guess, and something else as soon as a shard hangs off a fingertip: so the box is taken, not measured
    scale = float(args.get('alignedScale', 1.1))
    middle = Vector((0.0, 0.0, 0.0))
person.data.transform(person.matrix_world)
person.matrix_world.identity()
for vertex in person.data.vertices:
    vertex.co = (vertex.co - middle) * scale
person.data.update()


def hero_outline():
    """The hero's alpha as the front camera sees it, grown by a little: nothing of a pixel-aligned guess can stand outside it."""
    import numpy as np
    path = args.get('silhouette')
    if not path or not os.path.exists(path):
        return None
    image = bpy.data.images.load(path)
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    channels = pixels.reshape(height, width, 4)
    # a grey picture loads as three equal colours and a full alpha: the figure is whatever is bright
    solid = (channels[..., 0] > 0.05) if float(channels[..., 3].min()) > 0.99 else (channels[..., 3] > 0.05)
    reach = max(int(round(float(args.get('silhouetteMargin', 0.004)) * width)), 1)
    grown = solid.copy()
    for axis in (0, 1):
        total = grown.copy()
        for step in range(1, reach + 1):
            total |= np.roll(grown, step, axis=axis) | np.roll(grown, -step, axis=axis)
        grown = total
    return grown


def drop_crumbs(mesh):
    """What a cut left hanging in the air beside the body (the near end of a shard, a crumb) goes too: seams are welded first, so a painted mesh counts as the one surface it is."""
    import bmesh
    removed = 0
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts[:], dist=1e-7)
    mesh.verts.ensure_lookup_table()
    mesh.faces.ensure_lookup_table()
    part = {}
    sizes = []
    for start in mesh.verts:
        if start.index in part:
            continue
        label, stack, faces = len(sizes), [start], set()
        part[start.index] = label
        while stack:
            vertex = stack.pop()
            faces.update(face.index for face in vertex.link_faces)
            for edge in vertex.link_edges:
                other = edge.other_vert(vertex)
                if other.index not in part:
                    part[other.index] = label
                    stack.append(other)
        sizes.append(len(faces))
    if sizes:
        floor = max(float(args.get('looseShare', 0.004)) * sum(sizes), 1)
        small = [face for face in mesh.faces if sizes[part[face.verts[0].index]] < floor]
        if small and len(small) < len(mesh.faces):
            removed += len(small)
            bmesh.ops.delete(mesh, geom=small, context='FACES')
    loose = [vertex for vertex in mesh.verts if not vertex.link_faces]
    if loose:
        bmesh.ops.delete(mesh, geom=loose, context='VERTS')
    return removed


def vertex_colours(nodes, attribute):
    """The mesh's colour attribute as a shader output (scene linear, as the file stores vertex colours)."""
    node = nodes.new('ShaderNodeVertexColor')
    node.layer_name = attribute
    return node.outputs['Color']


def cut_to_hero(obj, outline):
    """Removes what the front camera sees outside the hero's outline: shards past a fingertip, slabs beside the body."""
    import bmesh
    import numpy as np
    if outline is None:
        return 0
    height, width = outline.shape
    view = np.array(Matrix(camera_transform(0, 0)).inverted())
    count = len(obj.data.vertices)
    co = np.empty(count * 3, dtype=np.float64)
    obj.data.vertices.foreach_get('co', co)
    seen = np.c_[co.reshape(-1, 3), np.ones(count)] @ view.T
    depth = np.maximum(-seen[:, 2], 1e-9)
    half = math.tan(FOV / 2)
    column = ((seen[:, 0] / depth / half) * 0.5 + 0.5) * width
    row = ((seen[:, 1] / depth / half) * 0.5 + 0.5) * height
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    kept = np.zeros(count, dtype=bool)
    kept[inside] = outline[row[inside].astype(int), column[inside].astype(int)]
    if kept.all():
        return 0
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    # the outline is already grown past where the real surface can reach: a face with any corner outside it is not the person
    gone = [face for face in mesh.faces if not all(kept[vertex.index] for vertex in face.verts)]
    removed = len(gone)
    if removed:
        bmesh.ops.delete(mesh, geom=gone, context='FACES')
        removed += drop_crumbs(mesh)
        mesh.to_mesh(obj.data)
        obj.data.update()
    mesh.free()
    return removed


def cut_fins(obj, outline):
    """Removes the blades a pixel-aligned guess grows along the hero camera's own rays: a lash, a jawline or the edge of the hair smeared through depth, which that camera sees edge-on as a hair's breadth
    and every other camera sees as a wall across the face. Along the hero's rays the body has a near side and a far side; each is taken with everything thinner than a few pixels closed away,
    and a face that stands well in front of the near side or well behind the far side is a blade."""
    import bmesh
    import numpy as np
    from mathutils.bvhtree import BVHTree
    if outline is None:
        return 0
    size = int(args.get('finSize', 1024))
    reach = max(int(args.get('finWidth', 5)) // 2, 1)
    margin = float(args.get('finDepth', 0.004))
    rows, columns = outline.shape
    # the outline at the size the rays are cast at
    pick_row = np.minimum((np.arange(size) + 0.5) / size * rows, rows - 1).astype(int)
    pick_column = np.minimum((np.arange(size) + 0.5) / size * columns, columns - 1).astype(int)
    mask = outline[pick_row][:, pick_column]
    world = Matrix(camera_transform(0, 0))
    origin = world.translation.copy()
    turn = world.to_3x3()
    forward = (turn @ Vector((0.0, 0.0, -1.0))).normalized()
    half = math.tan(FOV / 2)
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    tree = BVHTree.FromBMesh(mesh)
    near = np.full((size, size), np.nan)
    far = np.full((size, size), np.nan)
    beyond = DISTANCE * 2
    for row, column in zip(*np.nonzero(mask)):
        ray = (turn @ Vector((((column + 0.5) / size * 2 - 1) * half, ((row + 0.5) / size * 2 - 1) * half, -1.0))).normalized()
        hit = tree.ray_cast(origin, ray)[0]
        if hit is None:
            continue
        near[row, column] = (hit - origin).dot(forward)
        back = tree.ray_cast(origin + ray * beyond, -ray)[0]
        far[row, column] = (back - origin).dot(forward) if back is not None else near[row, column]
    solid = np.isfinite(near)

    def spread(field, pick, empty):
        out = np.where(solid, field, empty)
        for axis in (0, 1):
            line = out.copy()
            for step in range(1, reach + 1):
                line = pick(line, pick(np.roll(out, step, axis=axis), np.roll(out, -step, axis=axis)))
            out = line
        return out
    # the near side: a thin thing in front of a wide thing is closed away (the widest reach of the far, then the nearest of that); the far side the other way round
    front = spread(np.where(solid, spread(near, np.maximum, -np.inf), np.inf), np.minimum, np.inf)
    rear = spread(np.where(solid, spread(far, np.minimum, np.inf), -np.inf), np.maximum, -np.inf)
    view = np.array(world.inverted())
    count = len(mesh.faces)
    centres = np.array([face.calc_center_median() for face in mesh.faces]) if count else np.zeros((0, 3))
    seen = np.c_[centres, np.ones(count)] @ view.T
    away = np.maximum(-seen[:, 2], 1e-9)
    column = np.clip((((seen[:, 0] / away / half) * 0.5 + 0.5) * size).astype(int), 0, size - 1)
    row = np.clip((((seen[:, 1] / away / half) * 0.5 + 0.5) * size).astype(int), 0, size - 1)
    ahead, behind = front[row, column], rear[row, column]
    blade = (np.isfinite(ahead) & (away < ahead - margin)) | (np.isfinite(behind) & (away > behind + margin))
    removed = int(blade.sum())
    if removed:
        mesh.faces.ensure_lookup_table()
        bmesh.ops.delete(mesh, geom=[mesh.faces[index] for index in np.nonzero(blade)[0]], context='FACES')
        removed += drop_crumbs(mesh)
        mesh.to_mesh(obj.data)
        obj.data.update()
    mesh.free()
    return removed


outline = hero_outline() if args.get('aligned') else None
cut = cut_to_hero(person, outline)
if cut:
    print(f'{cut} faces of the guess stood outside the hero and were removed', flush=True)
blades = cut_fins(person, outline)
if blades:
    print(f'{blades} faces of the guess stood out of its surface as blades and were removed', flush=True)
for polygon in person.data.polygons:
    polygon.use_smooth = True

material = bpy.data.materials.new('depth')
material.use_nodes = True
nodes, links = material.node_tree.nodes, material.node_tree.links
nodes.clear()
camera_data = nodes.new('ShaderNodeCameraData')
range_node = nodes.new('ShaderNodeMapRange')
range_node.inputs['From Min'].default_value = DISTANCE - 0.56
range_node.inputs['From Max'].default_value = DISTANCE + 0.56
range_node.inputs['To Min'].default_value = 1.0
range_node.inputs['To Max'].default_value = 0.2
range_node.clamp = True
emission = nodes.new('ShaderNodeEmission')
output = nodes.new('ShaderNodeOutputMaterial')
links.new(camera_data.outputs['View Z Depth'], range_node.inputs['Value'])
links.new(range_node.outputs['Result'], emission.inputs['Color'])
links.new(emission.outputs['Emission'], output.inputs['Surface'])
person.data.materials.clear()
person.data.materials.append(material)

scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 8
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 0
scene.render.resolution_x = scene.render.resolution_y = SIZE
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'BW'
scene.render.image_settings.color_depth = '8'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
# no world at all: what is not the person renders black
scene.world = None
camera = bpy.data.cameras.new('camera')
camera.sensor_fit = 'HORIZONTAL'
camera.angle = FOV
camera.clip_start = 0.1
camera.clip_end = 20
holder = bpy.data.objects.new('camera', camera)
scene.collection.objects.link(holder)
scene.camera = holder
VIEWS = views_with(float(args.get('sideElevation', 0)))
for index, (name, _, azimuth, elevation) in enumerate(VIEWS):
    say('Drawing the guides', index + 1, len(VIEWS))
    holder.matrix_world = Matrix(camera_transform(azimuth, elevation))
    # the range of this view: a figure takes a small part of the frame's depth, and flat grey says little
    forward = -holder.location.normalized()
    depths = [(vertex.co - holder.location).dot(forward) for vertex in person.data.vertices]
    range_node.inputs['From Min'].default_value = min(depths)
    range_node.inputs['From Max'].default_value = max(depths)
    scene.render.filepath = f'{OUT}/guide_{name}.png'
    bpy.ops.render.render(write_still=True)

if args.get('color'):
    # the mesh's own base colour, unlit, over white, from the same cameras; after every depth render so those stay as they are
    say('Drawing the colours', 0, len(VIEWS))
    reload_scene = [o for o in scene.objects if o.type == 'MESH']
    for obj in reload_scene:
        obj.hide_render = True
    holder_objects = []
    bpy.ops.import_scene.gltf(filepath=args['mesh'], disable_bone_shape=True)
    shown = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o not in reload_scene]
    for obj in shown:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = shown[0]
    if len(shown) > 1:
        bpy.ops.object.join()
    painted = bpy.context.view_layer.objects.active
    bpy.context.view_layer.update()
    painted.data.transform(painted.matrix_world)
    painted.matrix_world.identity()
    for vertex in painted.data.vertices:
        vertex.co = (vertex.co - middle) * scale
    painted.data.update()
    cut_to_hero(painted, outline)
    cut_fins(painted, outline)
    for polygon in painted.data.polygons:
        polygon.use_smooth = True
    if args.get('mend', True):
        try:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            import paint_mend
            mended_share = paint_mend.mend(painted)
            print(f'Paint: {mended_share * 100:.1f}% of the guess was unsure of its colour and took it from the paint around it', flush=True)
        except Exception as error:
            print(f'Paint: left as the guess made it ({error})', flush=True)
    # a mesh coloured by its vertices (the bust grow_bust cuts from a guess, its texture sampled onto it) draws those colours; a mesh with none keeps its materials' own
    attribute = painted.data.color_attributes[0].name if len(painted.data.color_attributes) else None
    if attribute and not painted.material_slots:
        painted.data.materials.append(bpy.data.materials.new('vertex colours'))
    for slot in painted.material_slots:
        if attribute and slot.material is not None:
            slot.material.use_nodes = True
    # every material: its base colour (texture, vertex colours or factor) straight into an emission
    for slot in painted.material_slots:
        found = slot.material
        if found is None or not found.use_nodes:
            continue
        found_nodes, found_links = found.node_tree.nodes, found.node_tree.links
        principled = next((n for n in found_nodes if n.type == 'BSDF_PRINCIPLED'), None)
        glow = found_nodes.new('ShaderNodeEmission')
        glow.inputs['Strength'].default_value = 1.0
        if principled is not None:
            base = principled.inputs['Base Color']
            if base.links and base.links[0].from_node.type == 'TEX_IMAGE':
                found_links.new(base.links[0].from_socket, glow.inputs['Color'])
            elif attribute:
                found_links.new(vertex_colours(found_nodes, attribute), glow.inputs['Color'])
            elif base.links:
                found_links.new(base.links[0].from_socket, glow.inputs['Color'])
            else:
                glow.inputs['Color'].default_value = base.default_value
        elif attribute:
            found_links.new(vertex_colours(found_nodes, attribute), glow.inputs['Color'])
        out_node = next((n for n in found_nodes if n.type == 'OUTPUT_MATERIAL'), None) or found_nodes.new('ShaderNodeOutputMaterial')
        found_links.new(glow.outputs['Emission'], out_node.inputs['Surface'])
    # a plain world of one colour (white unless the job names another), standard view transform, colour with no alpha
    def linear(channel):
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
    tint = str(args.get('background') or '#ffffff').lstrip('#')
    backdrop = tuple(linear(int(tint[i:i + 2], 16) / 255) for i in (0, 2, 4))
    white = bpy.data.worlds.new('backdrop')
    white.use_nodes = True
    background = white.node_tree.nodes['Background']
    background.inputs['Color'].default_value = (*backdrop, 1)
    background.inputs['Strength'].default_value = 1.0
    scene.world = white
    scene.render.film_transparent = False
    scene.render.image_settings.color_mode = 'RGB'
    scene.cycles.samples = 32
    made = []
    for index, (name, _, azimuth, elevation) in enumerate(VIEWS):
        say('Drawing the colours', index + 1, len(VIEWS))
        holder.matrix_world = Matrix(camera_transform(azimuth, elevation))
        scene.render.filepath = f'{OUT}/color_{name}.png'
        bpy.ops.render.render(write_still=True)
        made.append(name)
    json.dump({'views': made}, open(f'{OUT}/colors.json', 'w'))
    try:
        from PIL import Image
        tiles = [Image.open(f'{OUT}/color_{name}.png').convert('RGB') for name in made]
        cell = 512
        rows = (len(tiles) + 4) // 5
        sheet = Image.new('RGB', (cell * min(5, len(tiles)), cell * rows), '#' + tint)
        for position, tile in enumerate(tiles):
            sheet.paste(tile.resize((cell, cell)), (position % 5 * cell, position // 5 * cell))
        sheet.save(f'{OUT}/colors.jpg', quality=90)
    except Exception:
        pass
