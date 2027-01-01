"""The pockets under what a figure wears are closed over, and what is open to the air stays open; runs inside CPU Blender."""
import os
import sys
import unittest

import bmesh
import bpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
sys.path.insert(0, '/engine/tools')
import pockets


def box(name, size, at):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    made = bpy.context.active_object
    made.name = name
    made.scale = size
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)
    return made


def joined(base, other, operation):
    modifier = base.modifiers.new(operation, 'BOOLEAN')
    modifier.operation, modifier.solver, modifier.object = operation, 'EXACT', other
    bpy.context.view_layer.objects.active = base
    bpy.ops.object.modifier_apply(modifier=operation)
    bpy.data.objects.remove(other, do_unlink=True)


def banded_trunk():
    """A trunk two units tall with a shallow wide groove down its front (a spine, a cleavage), and a band across its middle that bridges the groove: under the band the groove is a tunnel with a
    mouth above and one below, each a slot far wider than it is high."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    trunk = box('trunk', (1.0, 0.5, 2.0), (0, 0, 1.0))
    joined(trunk, box('groove', (0.3, 0.1, 2.2), (0, -0.25, 1.0)), 'DIFFERENCE')
    joined(trunk, box('band', (0.6, 0.02, 0.4), (0, -0.258, 1.0)), 'UNION')
    # fine enough for the volume to read it, as a refined figure is
    fine = bmesh.new()
    fine.from_mesh(trunk.data)
    bmesh.ops.triangulate(fine, faces=fine.faces[:])
    for _ in range(6):
        bmesh.ops.subdivide_edges(fine, edges=[edge for edge in fine.edges if edge.calc_length() > 0.02], cuts=1)
        bmesh.ops.triangulate(fine, faces=[face for face in fine.faces if len(face.verts) > 3])
    fine.to_mesh(trunk.data)
    fine.free()
    return trunk


def shape_of(data):
    """Its open edges, and its Euler number: 2 for a closed surface without a tunnel, 0 with one."""
    seen = bmesh.new()
    seen.from_mesh(data)
    found = sum(1 for edge in seen.edges if not edge.is_manifold), len(seen.verts) - len(seen.edges) + len(seen.faces)
    seen.free()
    return found


class PocketTests(unittest.TestCase):
    def test_a_tunnel_under_a_band_is_closed_and_the_open_groove_stays(self):
        trunk = banded_trunk()
        self.assertEqual(shape_of(trunk.data), (0, 0))
        removed, caps = pockets.seal(trunk, 0.2, 1.8, 0.0, 0.6, 0.008, 0.04)
        self.assertGreater(removed, 0)
        # (a mouth above and one below; the sharp creases where the band meets the trunk are rounded off by caps of their own)
        self.assertGreaterEqual(caps, 2)
        self.assertEqual(shape_of(trunk.data), (0, 2))
        # the groove above and below the band is open to the air: its floor is where it was
        floor = [vertex.co for vertex in trunk.data.vertices if abs(vertex.co.x) < 0.1 and abs(vertex.co.y + 0.20) < 0.002]
        self.assertTrue(any(point.z > 1.5 for point in floor))
        self.assertTrue(any(point.z < 0.5 for point in floor))
        # and under the band nothing of it is left
        self.assertFalse(any(0.9 < point.z < 1.1 for point in floor))

    def test_nothing_is_touched_outside_the_trunk(self):
        trunk = banded_trunk()
        before = len(trunk.data.polygons)
        self.assertEqual(pockets.seal(trunk, 2.5, 3.0, 0.0, 0.6, 0.008, 0.04), (0, 0))
        self.assertEqual(len(trunk.data.polygons), before)
        self.assertEqual(shape_of(trunk.data), (0, 0))


def spiky_trunk():
    """A trunk two units tall with a ridge round its middle (a hem: long, thin, meant) and a needle standing on its chest (a horn: thin, short, not meant)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    trunk = box('trunk', (1.0, 0.5, 2.0), (0, 0, 1.0))
    joined(trunk, box('hem', (1.04, 0.54, 0.02), (0, 0, 0.8)), 'UNION')
    bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.05, radius2=0.0, depth=0.16, location=(0.2, -0.33, 1.4), rotation=(1.5708, 0, 0))
    needle = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    joined(trunk, needle, 'UNION')
    fine = bmesh.new()
    fine.from_mesh(trunk.data)
    bmesh.ops.triangulate(fine, faces=fine.faces[:])
    for _ in range(6):
        bmesh.ops.subdivide_edges(fine, edges=[edge for edge in fine.edges if edge.calc_length() > 0.02], cuts=1)
        bmesh.ops.triangulate(fine, faces=[face for face in fine.faces if len(face.verts) > 3])
    fine.to_mesh(trunk.data)
    fine.free()
    return trunk


class SpikeTests(unittest.TestCase):
    def test_a_needle_is_taken_off_and_a_long_hem_stays(self):
        trunk = spiky_trunk()
        front = lambda: min(vertex.co.y for vertex in trunk.data.vertices if abs(vertex.co.x - 0.2) < 0.06 and abs(vertex.co.z - 1.4) < 0.06)
        self.assertLess(front(), -0.4)
        found, removed, left = pockets.shave(trunk, 0.2, 1.8, 0.0, 0.6, 0.008, 0.03, 0.05, 0.3)
        self.assertEqual(len(found), 1)
        self.assertGreater(removed, 0)
        self.assertEqual(left, [])
        # the skin there is level with the skin round it again, and the hem still stands out of the trunk
        self.assertGreater(front(), -0.3)
        hem = [vertex.co.y for vertex in trunk.data.vertices if abs(vertex.co.z - 0.8) < 0.011 and abs(vertex.co.x) < 0.1]
        self.assertLess(min(hem), -0.265)

    def test_a_smooth_body_has_no_spikes(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        trunk = box('trunk', (1.0, 0.5, 2.0), (0, 0, 1.0))
        found, removed, left = pockets.shave(trunk, 0.2, 1.8, 0.0, 0.6, 0.008, 0.03, 0.05, 0.3)
        self.assertEqual((found, removed, left), ([], 0, []))


if __name__ == '__main__':
    unittest.main(argv=['pockets'])
