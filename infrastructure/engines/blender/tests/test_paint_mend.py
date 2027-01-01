"""A guess's unsure paint takes the colour of the sure paint around it, across the cuts between its patches, and the head keeps what it has; runs inside CPU Blender."""
import os
import sys
import unittest

import bmesh
import bpy
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
sys.path.insert(0, '/engine/tools')
import paint_mend

SKIN = (0.9, 0.6, 0.5)
GREY = (0.5, 0.5, 0.5)


def linear(channel):
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def painted_wall(unsure=0.3):
    """A wall two units tall and one wide, cut in three across the way a painted guess is cut into patches: each part has its own vertices along a cut.
    Its picture is skin. The whole middle part, a band from cut to cut, and a patch near the top are grey and see-through: the band has no sure paint of its own."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mesh = bpy.data.meshes.new('wall')
    grid = bmesh.new()
    columns, rows = 8, 40
    made = [[grid.verts.new((x / columns - 0.5, 0.0, 2.0 * z / rows)) for x in range(columns + 1)] for z in range(rows + 1)]
    uv = grid.loops.layers.uv.new('UVMap')
    for z in range(rows):
        for x in range(columns):
            face = grid.faces.new((made[z][x], made[z][x + 1], made[z + 1][x + 1], made[z + 1][x]))
            for loop in face.loops:
                loop[uv].uv = (loop.vert.co.x + 0.5, loop.vert.co.z / 2.0)
    grid.edges.ensure_lookup_table()
    cut = [edge for edge in grid.edges if any(all(abs(vertex.co.z - height) < 1e-6 for vertex in edge.verts) for height in (0.6, 1.0))]
    bmesh.ops.split_edges(grid, edges=cut)
    grid.to_mesh(mesh)
    grid.free()
    wall = bpy.data.objects.new('wall', mesh)
    bpy.context.scene.collection.objects.link(wall)
    size = 64
    image = bpy.data.images.new('paint', size, size, alpha=True)
    pixels = np.zeros((size, size, 4), dtype=np.float32)
    pixels[..., :3] = SKIN
    pixels[..., 3] = 1.0
    for low, high in ((0.3, 0.5), (0.9, 0.95)):
        pixels[int(low * size):int(high * size), :, :3] = GREY
        pixels[int(low * size):int(high * size), :, 3] = unsure
    image.pixels.foreach_set(pixels.ravel())
    material = bpy.data.materials.new('paint')
    material.use_nodes = True
    picture = material.node_tree.nodes.new('ShaderNodeTexImage')
    picture.image = image
    principled = next(node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    material.node_tree.links.new(picture.outputs['Color'], principled.inputs['Base Color'])
    mesh.materials.append(material)
    return wall


def carried(wall):
    """The colour and the fourth value the mend left on every vertex, with each vertex's height."""
    values = np.empty(len(wall.data.vertices) * 4, dtype=np.float32)
    wall.data.color_attributes['mended'].data.foreach_get('color', values)
    heights = np.array([vertex.co.z for vertex in wall.data.vertices])
    return values.reshape(-1, 4), heights


def base_source(wall):
    principled = next(node for node in wall.data.materials[0].node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
    return principled.inputs['Base Color'].links[0].from_node


class PaintMend(unittest.TestCase):
    def test_unsure_paint_takes_the_colour_around_it_across_the_cuts(self):
        wall = painted_wall()
        self.assertEqual(len(wall.data.vertices), 41 * 9 + 18, 'the wall is cut along two rows, and the band between them is a part of its own')
        share = paint_mend.mend(wall, chin=1.7)
        self.assertGreater(share, 0.15)
        self.assertLess(share, 0.3)
        values, heights = carried(wall)
        band = (heights > 0.6) & (heights < 1.0)
        self.assertTrue(band.any())
        for channel in range(3):
            self.assertLess(float(np.abs(values[band, channel] - linear(SKIN[channel])).max()), 0.02, 'the band is skin now, not grey')
        # the picture is still used wherever it is sure: the mend only fills in
        mix = base_source(wall)
        self.assertEqual(mix.type, 'MIX')
        self.assertEqual(mix.inputs[7].links[0].from_node.type, 'TEX_IMAGE')
        self.assertEqual(mix.inputs[6].links[0].from_node.type, 'ATTRIBUTE')

    def test_the_head_keeps_the_paint_it_has(self):
        wall = painted_wall()
        paint_mend.mend(wall, chin=1.7)
        values, heights = carried(wall)
        self.assertTrue(np.all(values[heights > 1.71, 3] == 0.0), 'from the chin up the picture is used as it is')
        self.assertTrue(np.all(values[heights < 1.69, 3] == 1.0))
        # the see-through patch on the head did not spread its grey down into the body
        below = (heights > 1.4) & (heights < 1.69)
        self.assertLess(float(np.abs(values[below, 0] - linear(SKIN[0])).max()), 0.02)

    def test_sure_paint_is_left_alone(self):
        wall = painted_wall(unsure=1.0)
        self.assertEqual(paint_mend.mend(wall, chin=1.7), 0.0)
        self.assertNotIn('mended', wall.data.color_attributes)
        self.assertEqual(base_source(wall).type, 'TEX_IMAGE')


if __name__ == '__main__':
    unittest.main(argv=['paint_mend'])
