"""Temporarily expose packed glTF material channels to Blender's FBX exporter."""
from contextlib import contextmanager

import bpy
import numpy as np


def _channel(socket):
    """Return a direct image/channel/factor for glTF's separate-color graph."""
    if not socket.is_linked:
        return None
    link = socket.links[0]
    node, output = link.from_node, link.from_socket
    factor = 1.
    if node.type == 'MATH' and node.operation == 'MULTIPLY':
        inputs = list(node.inputs[:2])
        linked = [item for item in inputs if item.is_linked]
        if len(linked) != 1:
            raise ValueError('FBX material channel has an unsupported multiply graph')
        factor = float(next(item for item in inputs if not item.is_linked).default_value)
        link = linked[0].links[0]
        node, output = link.from_node, link.from_socket
    if node.type == 'TEX_IMAGE':
        if factor != 1.:
            raise ValueError('FBX direct material image has an unsupported factor')
        return None  # Already visible to Blender's FBX wrapper.
    if node.type not in ('SEPARATE_COLOR', 'SEPRGB'):
        raise ValueError('FBX material channel has an unsupported source graph')
    channels = {'Red': 0, 'Green': 1, 'Blue': 2, 'R': 0, 'G': 1, 'B': 2}
    if output.name not in channels:
        raise ValueError('FBX material channel is not a color component')
    color = node.inputs.get('Color') or node.inputs.get('Image')
    if color is None or not color.is_linked or color.links[0].from_node.type != 'TEX_IMAGE':
        raise ValueError('FBX packed material channel has no direct image')
    texture = color.links[0].from_node
    if texture.image is None or not np.isfinite(factor) or factor < 0:
        raise ValueError('FBX packed material channel has invalid image or factor')
    return texture, channels[output.name], factor


def _unpack(source, component, factor):
    width, height = map(int, source.size)
    if width < 1 or height < 1:
        raise ValueError('FBX packed material image is empty')
    pixels = np.empty(width * height * 4, dtype=np.float32)
    source.pixels.foreach_get(pixels)
    pixels = pixels.reshape(-1, 4)
    values = np.clip(pixels[:, component].copy() * factor, 0., 1.)
    pixels[:, :3] = values[:, None]
    pixels[:, 3] = 1.
    image = bpy.data.images.new(f'{source.name}_FBX_channel_{component}', width=width, height=height, alpha=True)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    image.file_format = 'PNG'
    image.pack()
    return image


@contextmanager
def direct_fbx_channels(meshes):
    """Expose roughness/metallic channels for FBX, then restore source nodes."""
    changes, images, nodes = [], [], []
    cache = {}
    report = {'converted': [], 'mapping': 'FBX ShininessExponent and ReflectionFactor; interpretation varies by importer'}
    try:
        materials = {slot.material for obj in meshes for slot in obj.material_slots if slot.material}
        for material in materials:
            if not material.use_nodes or not material.node_tree:
                continue
            tree = material.node_tree
            shader = next((node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
            if shader is None:
                continue
            for name in ('Roughness', 'Metallic'):
                socket = shader.inputs[name]
                info = _channel(socket)
                if info is None:
                    continue
                source, component, factor = info
                report['converted'].append({'material': material.name, 'input': name, 'sourceImage': source.image.name,
                                            'component': component, 'factor': factor})
                old_link = socket.links[0]
                changes.append((tree, socket, old_link.from_socket, float(socket.default_value)))
                if factor == 0:
                    tree.links.remove(old_link)
                    socket.default_value = 0.
                    continue
                key = (source.image.name, component, factor)
                if key not in cache:
                    cache[key] = _unpack(source.image, component, factor)
                    images.append(cache[key])
                texture = tree.nodes.new('ShaderNodeTexImage')
                nodes.append((tree, texture))
                texture.image = cache[key]
                texture.extension, texture.interpolation, texture.projection = source.extension, source.interpolation, source.projection
                if source.inputs['Vector'].is_linked:
                    tree.links.new(source.inputs['Vector'].links[0].from_socket, texture.inputs['Vector'])
                tree.links.new(texture.outputs['Color'], socket)
        yield report
    finally:
        for tree, socket, output, default in reversed(changes):
            socket.default_value = default
            tree.links.new(output, socket)
        for tree, node in nodes:
            tree.nodes.remove(node)
        for image in images:
            bpy.data.images.remove(image)
