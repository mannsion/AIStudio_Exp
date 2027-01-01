"""Build a continuous fitted bandeau from body cross-section rays."""
import math

import bpy
import numpy as np
from mathutils import Vector

from anatomy.garment_surface import barycentric, garment_uv_metrics
from anatomy.hem_reference import capture


def make_bandeau(human, rig, height, low, surface, positions, triangles, weights, material, hem_extension=.0015):
    count, rows = 96, 8
    bounds = [human.matrix_world @ vertex.co for vertex in human.data.vertices
              if any(human.vertex_groups[group.group].name == 'body' and group.weight > 0 for group in vertex.groups)]
    center = Vector(((min(p.x for p in bounds) + max(p.x for p in bounds)) / 2,
                     (min(p.y for p in bounds) + max(p.y for p in bounds)) / 2, 0))
    inverse = human.matrix_world.inverted()
    rings = []
    influences = []
    for row in range(rows + 1):
        fraction = row / rows
        for col in range(count):
            angle = 2 * math.pi * col / count
            direction = Vector((math.cos(angle), math.sin(angle), 0))
            across = max(0., (abs(direction.x) - .45) / .55)
            across = across * across * (3 - 2 * across)
            bottom = .675 + .008 * across
            # Extend the actual upper hem by 0.15% of body height. Retained
            # posed skin triangles reached within 0.067% of the old edge,
            # inside the mask's 0.2% safety margin.
            top = .745 + hem_extension - (.0165 - .0085 * direction.y) * across
            start = inverse @ Vector((center.x, center.y, low + height * (bottom * (1 - fraction) + top * fraction)))
            local_direction = (human.matrix_world.to_3x3().inverted() @ direction).normalized()
            hit, normal, face, _ = surface.ray_cast(start, local_direction, height * .4)
            if hit is None or normal.dot(local_direction) < .1:
                raise ValueError(f'Bandeau body ray missed at row {row}, angle {col}')
            indices = triangles[face]
            shares = barycentric(np.asarray(hit), positions[indices])
            if shares is None or shares.sum() <= 1e-12:
                raise ValueError('Bandeau body interpolation is degenerate')
            shares /= shares.sum()
            merged = {}
            for index, share in zip(indices, shares):
                for bone, weight in weights[index].items():
                    merged[bone] = merged.get(bone, 0.) + float(share) * weight
            chosen = sorted(merged.items(), key=lambda item: -item[1])[:4]
            total = sum(weight for _, weight in chosen)
            if total <= 1e-8:
                raise ValueError('Bandeau body sample has no deform weights')
            rings.append((hit.copy(), normal.copy()))
            influences.append([(bone, weight / total) for bone, weight in chosen])
    n = len(rings)
    vertices = [tuple(hit + normal * height * offset) for offset in (.001, .002) for hit, normal in rings]
    faces, coordinates = [], []
    def add(face, uv):
        faces.append(face)
        coordinates.append(uv)
    for side in (0, 1):
        for row in range(rows):
            for col in range(count):
                nxt = (col + 1) % count
                a, b = side * n + row * count + col, side * n + row * count + nxt
                c, d = side * n + (row + 1) * count + nxt, side * n + (row + 1) * count + col
                u0, u1 = col / count, (col + 1) / count
                base = .05 if side == 0 else .55
                v0, v1 = base + .38 * row / rows, base + .38 * (row + 1) / rows
                add((a, b, c, d) if side else (d, c, b, a), ((u0, v0), (u1, v0), (u1, v1), (u0, v1)) if side else ((u0, v1), (u1, v1), (u1, v0), (u0, v0)))
    for row, base in ((0, .46), (rows, .49)):
        for col in range(count):
            nxt = (col + 1) % count
            a, b = row * count + col, row * count + nxt
            u0, u1 = col / count, (col + 1) / count
            add((a, a + n, b + n, b) if row == 0 else (b, b + n, a + n, a),
                ((u0, base), (u0, base + .02), (u1, base + .02), (u1, base)) if row == 0 else
                ((u1, base), (u1, base + .02), (u0, base + .02), (u0, base)))
    mesh = bpy.data.meshes.new('BandeauPanels')
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    obj = bpy.data.objects.new('AIStudioBandeau', mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = rig
    obj.matrix_world = human.matrix_world.copy()
    layer = mesh.uv_layers.new(name='Bandeau')
    for polygon, uv in zip(mesh.polygons, coordinates):
        for loop, value in zip(polygon.loop_indices, uv):
            layer.data[loop].uv = value
    for index, pairs in enumerate(influences):
        for bone, weight in pairs:
            group = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
            group.add([index, index + n], weight, 'REPLACE')
    modifier = obj.modifiers.new('Armature', 'ARMATURE')
    modifier.object = rig
    mesh.materials.append(material)
    mesh.shade_smooth()
    obj['asset_name'] = 'mpfb_body_fitted_bandeau'
    obj['asset_license'] = 'CC0'
    obj['asset_source'] = 'https://github.com/makehumancommunity/mpfb2'
    obj['asset_modification'] = 'continuous band fitted to authored body'
    hem_edges = [(n + row * count + col, n + row * count + (col + 1) % count)
                 for row in (0, rows) for col in range(count)]
    hem_count = capture(obj, hem_edges, set(range(rows * count, 2 * rows * count)))
    uv = garment_uv_metrics(obj)
    if any(uv[key] for key in ('nonfinite', 'outside', 'degenerate', 'overlapPixels')):
        raise ValueError(f'Bandeau atlas is invalid: {uv}')
    return obj, {'vertices': len(vertices), 'unprojected': 0, 'thicknessHeight': .001, 'uv': uv, 'circumferenceSamples': count, 'heightRows': rows, 'authoredHemEdges': hem_count}
