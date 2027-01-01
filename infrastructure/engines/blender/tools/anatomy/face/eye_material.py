"""Bind a calibrated eye atlas to the existing native eye material."""
import bpy


def set_eye_albedo(eyes, path):
    material = eyes.data.materials[0] if eyes.data.materials else None
    shader = next((node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED'), None) if material and material.use_nodes else None
    if not shader or not shader.inputs['Base Color'].is_linked:
        raise ValueError('Native eye material has no linked base-color texture')
    texture = shader.inputs['Base Color'].links[0].from_node
    if texture.type != 'TEX_IMAGE':
        raise ValueError('Native eye base color is not an image texture')
    original = texture.image
    if original is None:
        raise ValueError('Native eye base-color image is missing')
    calibrated = bpy.data.images.load(path, check_existing=False)
    calibrated.colorspace_settings.name = 'sRGB'
    calibrated.pack()
    for node in material.node_tree.nodes:
        if node.type == 'TEX_IMAGE' and node.image == original:
            node.image = calibrated
