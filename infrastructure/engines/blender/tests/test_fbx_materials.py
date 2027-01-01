"""FBX receives unpacked material channels without mutating source nodes."""
import sys
import tempfile
import unittest
from pathlib import Path

import bpy
import numpy as np

sys.path[:0] = ['/engine', '/engine/tools']
from export.fbx_materials import direct_fbx_channels


class FbxMaterialTests(unittest.TestCase):
    def test_zero_metallic_factor_stays_zero_and_graph_restores(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.object
        material = bpy.data.materials.new('skin')
        material.use_nodes = True
        obj.data.materials.append(material)
        tree = material.node_tree
        shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
        source = tree.nodes.new('ShaderNodeTexImage')
        source.image = bpy.data.images.new('orm', width=2, height=2)
        split = tree.nodes.new('ShaderNodeSeparateColor')
        tree.links.new(source.outputs['Color'], split.inputs['Color'])
        multiply = tree.nodes.new('ShaderNodeMath')
        multiply.operation = 'MULTIPLY'
        multiply.inputs[1].default_value = 0
        tree.links.new(split.outputs['Blue'], multiply.inputs[0])
        tree.links.new(multiply.outputs[0], shader.inputs['Metallic'])
        with direct_fbx_channels([obj]):
            self.assertFalse(shader.inputs['Metallic'].is_linked)
            self.assertEqual(shader.inputs['Metallic'].default_value, 0)
        self.assertEqual(shader.inputs['Metallic'].links[0].from_node, multiply)

    def test_packed_roughness_and_metallic_survive_reimport(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_cube_add()
        obj = bpy.context.object
        material = bpy.data.materials.new('skin')
        material.use_nodes = True
        obj.data.materials.append(material)
        tree = material.node_tree
        shader = next(node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED')
        image = bpy.data.images.new('orm', width=4, height=4, alpha=True)
        image.colorspace_settings.name = 'Non-Color'
        pixels = np.ones((16, 4), dtype=np.float32)
        pixels[:8, 1], pixels[8:, 1] = .2, .8
        pixels[:8, 2], pixels[8:, 2] = .3, .7
        image.pixels.foreach_set(pixels.ravel())
        image.pack()
        source = tree.nodes.new('ShaderNodeTexImage')
        source.image = image
        split = tree.nodes.new('ShaderNodeSeparateColor')
        tree.links.new(source.outputs['Color'], split.inputs['Color'])
        tree.links.new(split.outputs['Green'], shader.inputs['Roughness'])
        multiply = tree.nodes.new('ShaderNodeMath')
        multiply.operation = 'MULTIPLY'
        multiply.inputs[1].default_value = .5
        tree.links.new(split.outputs['Blue'], multiply.inputs[0])
        tree.links.new(multiply.outputs[0], shader.inputs['Metallic'])
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / 'test.fbx')
            with direct_fbx_channels([obj]) as report:
                self.assertEqual({entry['input'] for entry in report['converted']}, {'Roughness', 'Metallic'})
                self.assertEqual(shader.inputs['Roughness'].links[0].from_node.type, 'TEX_IMAGE')
                self.assertEqual(shader.inputs['Metallic'].links[0].from_node.type, 'TEX_IMAGE')
                bpy.ops.export_scene.fbx(filepath=path, path_mode='COPY', embed_textures=True)
            self.assertEqual(shader.inputs['Roughness'].links[0].from_node, split)
            self.assertEqual(shader.inputs['Metallic'].links[0].from_node, multiply)
            self.assertEqual(source.image, image)
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.fbx(filepath=path)
            material = bpy.data.materials['skin']
            shader = next(node for node in material.node_tree.nodes if node.type == 'BSDF_PRINCIPLED')
            for name, expected in (('Roughness', (.2, .8)), ('Metallic', (.15, .35))):
                self.assertTrue(shader.inputs[name].is_linked, name)
                texture = shader.inputs[name].links[0].from_node
                self.assertEqual(texture.type, 'TEX_IMAGE')
                self.assertIsNotNone(texture.image.packed_file)
                values = np.asarray(texture.image.pixels[:], dtype=np.float64).reshape(-1, 4)[:, 0]
                self.assertAlmostEqual(float(values.min()), expected[0], delta=.01)
                self.assertAlmostEqual(float(values.max()), expected[1], delta=.01)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
