"""Bake a separate diagnostic forefoot albedo atlas from the source surface."""
import math

import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.geometry import barycentric_transform


def transfer(obj, bm, faces, height, resolution=2048):
    if not obj.data.uv_layers.active or not obj.data.materials:
        raise ValueError('Forefoot paint requires a textured source mesh.')
    material = obj.data.materials[0]
    shader = next((n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) if material.use_nodes else None
    if not shader or not shader.inputs['Base Color'].is_linked:
        raise ValueError('Forefoot paint requires an image-linked source albedo.')
    node = shader.inputs['Base Color'].links[0].from_node
    if node.type != 'TEX_IMAGE' or not node.image:
        raise ValueError('Unsupported source albedo node graph.')
    image = node.image
    pixels = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape((image.size[1], image.size[0], 4))
    def upstream_image(socket):
        visited = set()
        stack = [link.from_node for link in socket.links]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            if current.type == 'TEX_IMAGE' and current.image:
                return current.image
            stack.extend(link.from_node for input_socket in current.inputs for link in input_socket.links)
        return None

    orm_image = upstream_image(shader.inputs['Roughness'])
    group = next((n for n in material.node_tree.nodes if n.type == 'GROUP' and n.inputs.get('Occlusion')), None)
    ao_image = upstream_image(group.inputs['Occlusion']) if group else None
    def image_pixels(source):
        if source is None:
            return None
        values = np.empty(source.size[0] * source.size[1] * 4, dtype=np.float32)
        source.pixels.foreach_get(values)
        return values.reshape((source.size[1], source.size[0], 4))
    orm_pixels = image_pixels(orm_image)
    ao_pixels = image_pixels(ao_image)
    coordinates = [v.co.copy() for v in obj.data.vertices]
    uv_source = obj.data.uv_layers.active
    z0 = min(v.z for v in coordinates)
    polygons = [p for p in obj.data.polygons if len(p.vertices) == 3 and all(coordinates[i].z < z0 + .14 * height for i in p.vertices)]
    if not polygons:
        raise ValueError('No source foot triangles for paint sampling.')
    tree = BVHTree.FromPolygons(coordinates, [tuple(p.vertices) for p in polygons], all_triangles=True)
    uv_layer = bm.loops.layers.uv.active
    grid = math.ceil(math.sqrt(len(faces)))
    cell = resolution // grid
    if cell < 8:
        raise ValueError('Forefoot atlas is too small for the triangle count.')
    atlas = np.zeros((resolution, resolution, 4), dtype=np.float32)
    orm_atlas = np.zeros_like(atlas) if orm_pixels is not None else None
    ao_atlas = np.zeros_like(atlas) if ao_pixels is not None else None
    distances = []
    directional_replacements = 0
    for index, face in enumerate(faces):
        if len(face.loops) != 3:
            raise ValueError('Forefoot paint requires triangulated faces.')
        col, row = index % grid, index // grid
        x0, y0 = col * cell + 2, row * cell + 2
        extent = cell - 5
        xy = ((x0, y0), (x0 + extent, y0), (x0, y0 + extent))
        for loop, (x, y) in zip(face.loops, xy):
            loop[uv_layer].uv = ((x + .5) / resolution, (y + .5) / resolution)
        points = [loop.vert.co.copy() for loop in face.loops]
        for py in range(row * cell, min((row + 1) * cell, resolution)):
            for px in range(col * cell, min((col + 1) * cell, resolution)):
                a = max(0., (px - x0) / extent)
                b = max(0., (py - y0) / extent)
                if a + b > 1:
                    a, b = a / (a + b), b / (a + b)
                position = points[0] * (1 - a - b) + points[1] * a + points[2] * b
                nearest, source_normal, poly_index, distance = tree.find_nearest(position)
                if nearest is not None and source_normal.dot(face.normal) < .2:
                    limit = height * .015
                    choices = []
                    for direction in (face.normal, -face.normal):
                        origin = position - direction * limit
                        hit, normal, hit_index, hit_distance = tree.ray_cast(origin, direction, 2 * limit)
                        if hit is not None and normal.dot(face.normal) >= .2:
                            choices.append(((hit - position).length, hit, hit_index))
                    if choices:
                        distance, nearest, poly_index = min(choices, key=lambda choice: choice[0])
                        directional_replacements += 1
                if nearest is None:
                    raise ValueError('Forefoot paint projection failed.')
                poly = polygons[poly_index]
                positions = [coordinates[i] for i in poly.vertices]
                uvs = [mathutils.Vector((*uv_source.data[i].uv, 0.)) for i in poly.loop_indices]
                uv = barycentric_transform(nearest, *positions, *uvs)
                x = min(image.size[0] - 1, max(0, int(uv.x * (image.size[0] - 1))))
                y = min(image.size[1] - 1, max(0, int(uv.y * (image.size[1] - 1))))
                atlas[py, px] = pixels[y, x]
                for target_atlas, source_pixels in ((orm_atlas, orm_pixels), (ao_atlas, ao_pixels)):
                    if target_atlas is not None:
                        xx = min(source_pixels.shape[1] - 1, max(0, int(uv.x * (source_pixels.shape[1] - 1))))
                        yy = min(source_pixels.shape[0] - 1, max(0, int(uv.y * (source_pixels.shape[0] - 1))))
                        target_atlas[py, px] = source_pixels[yy, xx]
                distances.append(distance)
    baked = bpy.data.images.new('forefoot source paint', width=resolution, height=resolution, alpha=True)
    baked.pixels.foreach_set(atlas.ravel())
    baked.pack()
    target = bpy.data.materials.new('forefoot source paint')
    target.use_nodes = True
    target_shader = next(n for n in target.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    texture = target.node_tree.nodes.new('ShaderNodeTexImage')
    texture.image = baked
    target.node_tree.links.new(texture.outputs['Color'], target_shader.inputs['Base Color'])
    def attach_image(name, values):
        result = bpy.data.images.new(name, width=resolution, height=resolution, alpha=True)
        result.colorspace_settings.name = 'Non-Color'
        result.pixels.foreach_set(values.ravel())
        result.pack()
        tex = target.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image = result
        return tex
    if orm_atlas is not None:
        tex = attach_image('forefoot roughness metallic', orm_atlas)
        separate = target.node_tree.nodes.new('ShaderNodeSeparateColor')
        target.node_tree.links.new(tex.outputs['Color'], separate.inputs['Color'])
        target.node_tree.links.new(separate.outputs['Green'], target_shader.inputs['Roughness'])
        target.node_tree.links.new(separate.outputs['Blue'], target_shader.inputs['Metallic'])
    else:
        target_shader.inputs['Roughness'].default_value = shader.inputs['Roughness'].default_value
    if ao_atlas is not None and group:
        tex = attach_image('forefoot occlusion', ao_atlas)
        separate = target.node_tree.nodes.new('ShaderNodeSeparateColor')
        target.node_tree.links.new(tex.outputs['Color'], separate.inputs['Color'])
        target_group = target.node_tree.nodes.new('ShaderNodeGroup')
        target_group.node_tree = group.node_tree
        target.node_tree.links.new(separate.outputs['Red'], target_group.inputs['Occlusion'])

    obj.data.materials.append(target)
    slot = len(obj.data.materials) - 1
    for face in faces:
        face.material_index = slot
    return {'method': 'per-pixel oriented source surface on dedicated triangle atlas', 'resolution': resolution,
            'triangles': len(faces), 'samples': len(distances), 'directionalReplacements': directional_replacements, 'medianDistance': float(np.median(distances)),
            'maxDistance': float(max(distances)), 'normalMapAdapted': False,
            'roughnessMetallicTransferred': orm_atlas is not None, 'occlusionTransferred': ao_atlas is not None,
            'limitations': 'Experimental surface projection; tangent normal map is not transferred.'}
