"""Sample toe-web openings and adjacent toe surfaces in the source frame."""
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _tree(obj):
    bpy.context.view_layer.update()
    return BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())


def web_probes(obj, plans, floor, height):
    tree = _tree(obj)
    outcomes = []
    for plan in plans:
        for cut in plan['cuts']:
            for fraction in (.30, .45, .60):
                front = cut['frontStart'] + fraction * (cut['frontEnd'] - cut['frontStart'])
                origin = Vector((cut['x'], -front, floor + height * .055))
                hit = tree.ray_cast(origin, Vector((0, 0, -1)), height * .07)[0]
                outcomes.append({'side': plan['side'], 'x': cut['x'], 'fraction': fraction, 'front': front,
                                 'open': hit is None, 'hitZ': None if hit is None else float(hit.z)})
    return outcomes


def surface_probes(obj, plans, floor, height):
    tree = _tree(obj)
    outcomes = []
    for plan in plans:
        limits = [plan['xmin']] + sorted(cut['x'] for cut in plan['cuts']) + [plan['xmax']]
        for index, (left, right) in enumerate(zip(limits, limits[1:])):
            x = (left + right) / 2
            for offset in (.025, .012):
                front = plan['frontMax'] - height * offset
                upper = Vector((x, -front, floor + height * .055))
                lower = Vector((x, -front, floor - height * .01))
                top_hit = tree.ray_cast(upper, Vector((0, 0, -1)), height * .07)[0]
                sole_hit = tree.ray_cast(lower, Vector((0, 0, 1)), height * .07)[0]
                outcomes.append({'side': plan['side'], 'toe': index + 1, 'x': x, 'front': front,
                                 'topZ': None if top_hit is None else float(top_hit.z),
                                 'soleZ': None if sole_hit is None else float(sole_hit.z)})
    return outcomes
